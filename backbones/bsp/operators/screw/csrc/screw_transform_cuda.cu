// CUDA-native fused smooth-screw bilinear operator (forward + backward).
//
// Evaluates the screw exponential and channel mixing:
//
//   g(theta) = exp(xi_hat * theta),  xi = (omega, v) in R^6
//   right (r in 0..R-1):  out += alpha_R[r] . F . g_R[r]
//   left  (r in R..2R-1): out += alpha_L[r] . g_L[r] . F
//
// F:[B,dof,lc,4,4], omega/v:[dof,2R,3], theta:[B,dof], alpha:[dof,2R,lc,lc],
// out:[B,dof,lc,4,4]. Kernels specialized to lc = 4 and R in {1, 6, 12} come
// first; every other size uses the tiled kernels at the end of this file.
//
// Design: one thread per (b, d).  Forward builds each g in registers and
// accumulates the 64-scalar output.  Backward also recomputes g, propagates
// dg -> domega/dv/dtheta via the closed-form chain, writes dF/dtheta directly
// (per-thread-owned), and reduces the batch-summed parameter grads
// (dalpha/domega/dv) with a DETERMINISTIC two-pass reduction: each warp
// warp-reduces its 32-batch tile then WRITES (no atomicAdd) the partial into a
// per-warp scratch row [n_warps, dof, 2R, *]; a second kernel sums the scratch
// over the warp axis in fixed order. This is bit-deterministic run-to-run
// because each partial gradient is summed in a fixed order.
//
// In the specialized kernels lc is fixed to 4 (LC) and RANK (=R) is a template
// parameter for full unrolling.

#include <math.h>
#include <cstdint>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>   // C10_CUDA_KERNEL_LAUNCH_CHECK
#include <ATen/cuda/CUDAContext.h>   // at::cuda::getCurrentCUDAStream (CUDA-graph capture safety)
#include <cuda_runtime.h>

#define LC 4   // link channels (input == output)

namespace screw_transform {

// ---------------------------------------------------------------------------
// SE(3) exp coefficients (smooth, Taylor near 0). Matches smooth_se3_exp.
// Returns c1,c2,c3 and (for bwd) the derivatives dc*/dx.
// ---------------------------------------------------------------------------
struct Coeffs { float c1, c2, c3, dc1, dc2, dc3; };

__device__ __forceinline__ Coeffs se3_coeffs(float x, float eps, bool need_d) {
  Coeffs r;
  bool small = x < eps;
  float x_safe = small ? eps : x;
  float sqrt_x = sqrtf(x_safe);
  float sin_sx = sinf(sqrt_x);
  float cos_sx = cosf(sqrt_x);
  float c1_exact = sin_sx / sqrt_x;
  float c2_exact = (1.0f - cos_sx) / x_safe;
  float c3_exact = (sqrt_x - sin_sx) / (x_safe * sqrt_x);
  float c1_taylor = 1.0f - x / 6.0f + x * x / 120.0f;
  float c2_taylor = 0.5f - x / 24.0f + x * x / 720.0f;
  float c3_taylor = (1.0f / 6.0f) - x / 120.0f + x * x / 5040.0f;
  r.c1 = small ? c1_taylor : c1_exact;
  r.c2 = small ? c2_taylor : c2_exact;
  r.c3 = small ? c3_taylor : c3_exact;
  if (need_d) {
    float dc1_exact = (cos_sx - c1_exact) / (2.0f * x_safe);
    float dc2_exact = (c1_exact - 2.0f * c2_exact) / (2.0f * x_safe);
    float dc3_exact = (c2_exact - 3.0f * c3_exact) / (2.0f * x_safe);
    float dc1_taylor = -1.0f / 6.0f + x / 60.0f;
    float dc2_taylor = -1.0f / 24.0f + x / 360.0f;
    float dc3_taylor = -1.0f / 120.0f + x / 2520.0f;
    r.dc1 = small ? dc1_taylor : dc1_exact;
    r.dc2 = small ? dc2_taylor : dc2_exact;
    r.dc3 = small ? dc3_taylor : dc3_exact;
  }
  return r;
}

// g state: R (3x3 rotation, row-major 9 floats) + t (3 floats) + the
// intermediates the backward needs (K, K2, V, KV, K2V, coeffs).
struct GState {
  float R00,R01,R02,R10,R11,R12,R20,R21,R22;
  float t0,t1,t2;
  // intermediates (for bwd)
  float K01,K02,K10,K12,K20,K21;             // K (skew); diag 0
  float K2_00,K2_01,K2_02,K2_10,K2_11,K2_12,K2_20,K2_21,K2_22;
  float V0,V1,V2;
  float KV0,KV1,KV2;
  float K2V0,K2V1,K2V2;
  float O0,O1,O2;
  float c1,c2,c3,dc1dx,dc2dx,dc3dx;
};

// Build forward g. `need_int` keeps backward intermediates.
__device__ __forceinline__ void build_g(
    float o0, float o1, float o2, float vv0, float vv1, float vv2,
    float theta, float eps, GState& g, bool need_int) {
  float O0 = o0 * theta, O1 = o1 * theta, O2 = o2 * theta;
  float V0 = vv0 * theta, V1 = vv1 * theta, V2 = vv2 * theta;
  float x = O0 * O0 + O1 * O1 + O2 * O2;
  Coeffs c = se3_coeffs(x, eps, need_int);
  // K (skew of O); diagonal zero.
  float K01 = -O2, K02 = O1, K10 = O2, K12 = -O0, K20 = -O1, K21 = O0;
  // K2 = K@K (diag(K)=0 simplified form)
  float K2_00 = K01 * K10 + K02 * K20;
  float K2_01 = K02 * K21;
  float K2_02 = K01 * K12;
  float K2_10 = K12 * K20;
  float K2_11 = K10 * K01 + K12 * K21;
  float K2_12 = K10 * K02;
  float K2_20 = K21 * K10;
  float K2_21 = K20 * K01;
  float K2_22 = K20 * K02 + K21 * K12;
  // R = I + c1 K + c2 K2
  g.R00 = 1.0f + c.c2 * K2_00;
  g.R01 = c.c1 * K01 + c.c2 * K2_01;
  g.R02 = c.c1 * K02 + c.c2 * K2_02;
  g.R10 = c.c1 * K10 + c.c2 * K2_10;
  g.R11 = 1.0f + c.c2 * K2_11;
  g.R12 = c.c1 * K12 + c.c2 * K2_12;
  g.R20 = c.c1 * K20 + c.c2 * K2_20;
  g.R21 = c.c1 * K21 + c.c2 * K2_21;
  g.R22 = 1.0f + c.c2 * K2_22;
  // KV, K2V
  float KV0 = K01 * V1 + K02 * V2;
  float KV1 = K10 * V0 + K12 * V2;
  float KV2 = K20 * V0 + K21 * V1;
  float K2V0 = K2_00 * V0 + K2_01 * V1 + K2_02 * V2;
  float K2V1 = K2_10 * V0 + K2_11 * V1 + K2_12 * V2;
  float K2V2 = K2_20 * V0 + K2_21 * V1 + K2_22 * V2;
  g.t0 = V0 + c.c2 * KV0 + c.c3 * K2V0;
  g.t1 = V1 + c.c2 * KV1 + c.c3 * K2V1;
  g.t2 = V2 + c.c2 * KV2 + c.c3 * K2V2;
  if (need_int) {
    g.K01=K01; g.K02=K02; g.K10=K10; g.K12=K12; g.K20=K20; g.K21=K21;
    g.K2_00=K2_00; g.K2_01=K2_01; g.K2_02=K2_02;
    g.K2_10=K2_10; g.K2_11=K2_11; g.K2_12=K2_12;
    g.K2_20=K2_20; g.K2_21=K2_21; g.K2_22=K2_22;
    g.V0=V0; g.V1=V1; g.V2=V2;
    g.KV0=KV0; g.KV1=KV1; g.KV2=KV2;
    g.K2V0=K2V0; g.K2V1=K2V1; g.K2V2=K2V2;
    g.O0=O0; g.O1=O1; g.O2=O2;
    g.c1=c.c1; g.c2=c.c2; g.c3=c.c3;
    g.dc1dx=c.dc1; g.dc2dx=c.dc2; g.dc3dx=c.dc3;
  }
}

// =====================================================================
// FORWARD
// =====================================================================
template <int RANK>
__global__ void screw_fwd_kernel(
    const float* __restrict__ F,       // [B,dof,4,4,4]
    const float* __restrict__ omega,   // [dof,2R,3]
    const float* __restrict__ v,       // [dof,2R,3]
    const float* __restrict__ theta,   // [B,dof]
    const float* __restrict__ alpha,   // [dof,2R,4,4]
    float* __restrict__ out,           // [B,dof,4,4,4]
    int B, int dof, float eps) {
  const int R2 = 2 * RANK;
  long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long total = (long)B * dof;
  if (tid >= total) return;
  int d = tid % dof;
  int b = tid / dof;

  const float th = theta[(long)b * dof + d];
  // Load F[b,d] : 4x4x4 = 64 floats
  float Fm[LC][4][4];
  const float* Fbase = F + ((long)b * dof + d) * (LC * 16);
  #pragma unroll
  for (int c = 0; c < LC; c++)
    #pragma unroll
    for (int p = 0; p < 4; p++)
      #pragma unroll
      for (int q = 0; q < 4; q++)
        Fm[c][p][q] = Fbase[c * 16 + p * 4 + q];

  float O[LC][4][4];
  #pragma unroll
  for (int c = 0; c < LC; c++)
    #pragma unroll
    for (int p = 0; p < 4; p++)
      #pragma unroll
      for (int q = 0; q < 4; q++) O[c][p][q] = 0.0f;

  const float* om_d = omega + (long)d * R2 * 3;
  const float* v_d  = v     + (long)d * R2 * 3;
  const float* al_d = alpha + (long)d * R2 * 16;

  // ---------- right side: out += alpha_R . (F @ g) ----------
  #pragma unroll 1
  for (int r = 0; r < RANK; r++) {
    GState g;
    build_g(om_d[r*3+0], om_d[r*3+1], om_d[r*3+2],
            v_d[r*3+0],  v_d[r*3+1],  v_d[r*3+2], th, eps, g, false);
    const float* alr = al_d + r * 16;
    #pragma unroll
    for (int ci = 0; ci < LC; ci++) {
      // Fg[p][s] = (F[ci] @ g)[p][s]
      float Fg[4][4];
      #pragma unroll
      for (int p = 0; p < 4; p++) {
        Fg[p][0] = Fm[ci][p][0]*g.R00 + Fm[ci][p][1]*g.R10 + Fm[ci][p][2]*g.R20;
        Fg[p][1] = Fm[ci][p][0]*g.R01 + Fm[ci][p][1]*g.R11 + Fm[ci][p][2]*g.R21;
        Fg[p][2] = Fm[ci][p][0]*g.R02 + Fm[ci][p][1]*g.R12 + Fm[ci][p][2]*g.R22;
        Fg[p][3] = Fm[ci][p][0]*g.t0 + Fm[ci][p][1]*g.t1 + Fm[ci][p][2]*g.t2 + Fm[ci][p][3];
      }
      #pragma unroll
      for (int co = 0; co < LC; co++) {
        float a = alr[ci * 4 + co];
        #pragma unroll
        for (int p = 0; p < 4; p++)
          #pragma unroll
          for (int s = 0; s < 4; s++)
            O[co][p][s] += a * Fg[p][s];
      }
    }
  }
  // ---------- left side: out += alpha_L . (g @ F) ----------
  #pragma unroll 1
  for (int r = 0; r < RANK; r++) {
    GState g;
    build_g(om_d[(r+RANK)*3+0], om_d[(r+RANK)*3+1], om_d[(r+RANK)*3+2],
            v_d[(r+RANK)*3+0],  v_d[(r+RANK)*3+1],  v_d[(r+RANK)*3+2], th, eps, g, false);
    const float* alr = al_d + (r + RANK) * 16;
    #pragma unroll
    for (int ci = 0; ci < LC; ci++) {
      float gF[4][4];
      #pragma unroll
      for (int q = 0; q < 4; q++) {
        gF[0][q] = g.R00*Fm[ci][0][q] + g.R01*Fm[ci][1][q] + g.R02*Fm[ci][2][q] + g.t0*Fm[ci][3][q];
        gF[1][q] = g.R10*Fm[ci][0][q] + g.R11*Fm[ci][1][q] + g.R12*Fm[ci][2][q] + g.t1*Fm[ci][3][q];
        gF[2][q] = g.R20*Fm[ci][0][q] + g.R21*Fm[ci][1][q] + g.R22*Fm[ci][2][q] + g.t2*Fm[ci][3][q];
        gF[3][q] = Fm[ci][3][q];
      }
      #pragma unroll
      for (int co = 0; co < LC; co++) {
        float a = alr[ci * 4 + co];
        #pragma unroll
        for (int p = 0; p < 4; p++)
          #pragma unroll
          for (int s = 0; s < 4; s++)
            O[co][p][s] += a * gF[p][s];
      }
    }
  }
  // store
  float* Obase = out + ((long)b * dof + d) * (LC * 16);
  #pragma unroll
  for (int c = 0; c < LC; c++)
    #pragma unroll
    for (int p = 0; p < 4; p++)
      #pragma unroll
      for (int q = 0; q < 4; q++)
        Obase[c * 16 + p * 4 + q] = O[c][p][q];
}

void screw_fwd_impl(at::Tensor F, at::Tensor omega, at::Tensor v,
                    at::Tensor theta, at::Tensor alpha, at::Tensor out,
                    double eps) {
  int B = F.size(0), dof = F.size(1);
  int R2 = omega.size(1);
  int R = R2 / 2;
  const at::cuda::OptionalCUDAGuard guard(at::device_of(F));
  long total = (long)B * dof;
  // 32 threads/block: same register-pressure rationale as the backward.
  int threads = 32;
  const char* env = getenv("SCREW_FWD_THREADS");
  if (env) { int t = atoi(env); if (t >= 32 && t <= 512) threads = t; }
  int blocks = (total + threads - 1) / threads;
  const float* Fp = F.data_ptr<float>();
  const float* op = omega.data_ptr<float>();
  const float* vp = v.data_ptr<float>();
  const float* tp = theta.data_ptr<float>();
  const float* ap = alpha.data_ptr<float>();
  float* outp = out.data_ptr<float>();
  float epsf = (float)eps;
  #define DISP_FWD(RK) screw_fwd_kernel<RK><<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(Fp, op, vp, tp, ap, outp, B, dof, epsf)
  switch (R) {
    case 1:  DISP_FWD(1);  break;
    case 6:  DISP_FWD(6);  break;
    case 12: DISP_FWD(12); break;
    default: AT_ERROR("screw_fwd: unsupported rank ", R);
  }
  #undef DISP_FWD
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// =====================================================================
// FUSED FORWARD  (gather-parent + screw + scatter-to-child + masked residual)
// =====================================================================
// One thread per (b, link).  For non-base links it computes the screw of the
// driving joint d = link_to_joint[link] reading the parent link
// F[b, joint_parent[d]], then writes  out = input[b,link] + screw  (residual
// folded in).  For base links (mask 0) it just copies input.  Bit-identical to
//   gathered = transformed.index_select(1, link_to_joint); out = gathered*mask + input.
template <int RANK>
__global__ void screw_fused_fwd_kernel(
    const float* __restrict__ Lin,     // [B, n_links, 4,4,4]  full link feature
    const float* __restrict__ omega,   // [dof, 2R, 3]
    const float* __restrict__ v,       // [dof, 2R, 3]
    const float* __restrict__ theta,   // [B, dof]
    const float* __restrict__ alpha,   // [dof, 2R, 4,4]
    const long*  __restrict__ link_to_joint, // [n_links]  link -> driving joint
    const long*  __restrict__ joint_parent,  // [dof]      joint -> parent link
    const float* __restrict__ link_mask,     // [n_links]  1 non-base, 0 base
    float* __restrict__ out,           // [B, n_links, 4,4,4]
    int B, int n_links, int dof, float eps) {
  long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long total = (long)B * n_links;
  if (tid >= total) return;
  int link = tid % n_links;
  long b = tid / n_links;
  const long out_off = ((long)b * n_links + link) * (LC * 16);
  const float* Lself = Lin + out_off;     // input[b, link]  (residual)
  float* Obase = out + out_off;
  float m = link_mask[link];
  if (m == 0.0f) {
    // base link: pure residual copy
    #pragma unroll
    for (int i = 0; i < LC * 16; i++) Obase[i] = Lself[i];
    return;
  }
  int d = (int)link_to_joint[link];
  long pl = joint_parent[d];               // parent link index
  const float th = theta[(long)b * dof + d];
  // Load parent F[b, pl]
  float Fm[LC][4][4];
  const float* Fbase = Lin + ((long)b * n_links + pl) * (LC * 16);
  #pragma unroll
  for (int c = 0; c < LC; c++)
    #pragma unroll
    for (int p = 0; p < 4; p++)
      #pragma unroll
      for (int q = 0; q < 4; q++)
        Fm[c][p][q] = Fbase[c * 16 + p * 4 + q];

  float O[LC][4][4];
  #pragma unroll
  for (int c = 0; c < LC; c++)
    #pragma unroll
    for (int p = 0; p < 4; p++)
      #pragma unroll
      for (int q = 0; q < 4; q++) O[c][p][q] = 0.0f;

  const int R2 = 2 * RANK;
  const float* om_d = omega + (long)d * R2 * 3;
  const float* v_d  = v     + (long)d * R2 * 3;
  const float* al_d = alpha + (long)d * R2 * 16;

  // right: out += alpha_R . (F @ g)
  #pragma unroll 1
  for (int r = 0; r < RANK; r++) {
    GState g;
    build_g(om_d[r*3+0], om_d[r*3+1], om_d[r*3+2],
            v_d[r*3+0],  v_d[r*3+1],  v_d[r*3+2], th, eps, g, false);
    const float* alr = al_d + r * 16;
    #pragma unroll
    for (int ci = 0; ci < LC; ci++) {
      float Fg[4][4];
      #pragma unroll
      for (int p = 0; p < 4; p++) {
        Fg[p][0] = Fm[ci][p][0]*g.R00 + Fm[ci][p][1]*g.R10 + Fm[ci][p][2]*g.R20;
        Fg[p][1] = Fm[ci][p][0]*g.R01 + Fm[ci][p][1]*g.R11 + Fm[ci][p][2]*g.R21;
        Fg[p][2] = Fm[ci][p][0]*g.R02 + Fm[ci][p][1]*g.R12 + Fm[ci][p][2]*g.R22;
        Fg[p][3] = Fm[ci][p][0]*g.t0 + Fm[ci][p][1]*g.t1 + Fm[ci][p][2]*g.t2 + Fm[ci][p][3];
      }
      #pragma unroll
      for (int co = 0; co < LC; co++) {
        float a = alr[ci * 4 + co];
        #pragma unroll
        for (int p = 0; p < 4; p++)
          #pragma unroll
          for (int s = 0; s < 4; s++)
            O[co][p][s] += a * Fg[p][s];
      }
    }
  }
  // left: out += alpha_L . (g @ F)
  #pragma unroll 1
  for (int r = 0; r < RANK; r++) {
    GState g;
    build_g(om_d[(r+RANK)*3+0], om_d[(r+RANK)*3+1], om_d[(r+RANK)*3+2],
            v_d[(r+RANK)*3+0],  v_d[(r+RANK)*3+1],  v_d[(r+RANK)*3+2], th, eps, g, false);
    const float* alr = al_d + (r + RANK) * 16;
    #pragma unroll
    for (int ci = 0; ci < LC; ci++) {
      float gF[4][4];
      #pragma unroll
      for (int q = 0; q < 4; q++) {
        gF[0][q] = g.R00*Fm[ci][0][q] + g.R01*Fm[ci][1][q] + g.R02*Fm[ci][2][q] + g.t0*Fm[ci][3][q];
        gF[1][q] = g.R10*Fm[ci][0][q] + g.R11*Fm[ci][1][q] + g.R12*Fm[ci][2][q] + g.t1*Fm[ci][3][q];
        gF[2][q] = g.R20*Fm[ci][0][q] + g.R21*Fm[ci][1][q] + g.R22*Fm[ci][2][q] + g.t2*Fm[ci][3][q];
        gF[3][q] = Fm[ci][3][q];
      }
      #pragma unroll
      for (int co = 0; co < LC; co++) {
        float a = alr[ci * 4 + co];
        #pragma unroll
        for (int p = 0; p < 4; p++)
          #pragma unroll
          for (int s = 0; s < 4; s++)
            O[co][p][s] += a * gF[p][s];
      }
    }
  }
  // residual: out = input[b,link] + screw   (m==1 here)
  #pragma unroll
  for (int c = 0; c < LC; c++)
    #pragma unroll
    for (int p = 0; p < 4; p++)
      #pragma unroll
      for (int q = 0; q < 4; q++)
        Obase[c * 16 + p * 4 + q] = Lself[c * 16 + p * 4 + q] + O[c][p][q];
}

void screw_fused_fwd_impl(at::Tensor Lin, at::Tensor omega, at::Tensor v,
                          at::Tensor theta, at::Tensor alpha,
                          at::Tensor link_to_joint, at::Tensor joint_parent,
                          at::Tensor link_mask, at::Tensor out, double eps) {
  int B = Lin.size(0), n_links = Lin.size(1);
  int dof = theta.size(1);
  int R = omega.size(1) / 2;
  const at::cuda::OptionalCUDAGuard guard(at::device_of(Lin));
  long total = (long)B * n_links;
  int threads = 32;
  const char* env = getenv("SCREW_FWD_THREADS");
  if (env) { int t = atoi(env); if (t >= 32 && t <= 512) threads = t; }
  int blocks = (total + threads - 1) / threads;
  const float* Lp = Lin.data_ptr<float>();
  const float* op = omega.data_ptr<float>();
  const float* vp = v.data_ptr<float>();
  const float* tp = theta.data_ptr<float>();
  const float* ap = alpha.data_ptr<float>();
  const long* l2j = link_to_joint.data_ptr<long>();
  const long* jp  = joint_parent.data_ptr<long>();
  const float* mp = link_mask.data_ptr<float>();
  float* outp = out.data_ptr<float>();
  float epsf = (float)eps;
  #define DISP_FF(RK) screw_fused_fwd_kernel<RK><<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(Lp, op, vp, tp, ap, l2j, jp, mp, outp, B, n_links, dof, epsf)
  switch (R) {
    case 1:  DISP_FF(1);  break;
    case 6:  DISP_FF(6);  break;
    case 12: DISP_FF(12); break;
    default: AT_ERROR("screw_fused_fwd: unsupported rank ", R);
  }
  #undef DISP_FF
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// =====================================================================
// BACKWARD
// =====================================================================
// Layout: block.x = batch tile, block.y = dof. Threads in a warp share d
// (same block.y) and span 32 consecutive b -> warp-reduce gives a partial
// sum over b for each (d, rank, elem). That partial is written (NOT
// atomicAdd'd) into the warp's own scratch row [warp_id, d, ...]; the
// reduce_warp_partials_kernel then sums over warp_id in fixed order. This makes
// the param-grad reduction bit-deterministic. dF / dtheta are
// per-(b,d)-owned -> direct write.
//
// One thread per (b, d). blockDim.x threads handle a tile of batch.

__device__ __forceinline__ float warp_reduce_sum(float val) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    val += __shfl_down_sync(0xffffffff, val, off);
  return val;
}

// Backward propagation chain: dg (top 3 rows) -> dR,dt -> dc,dK,dV -> dK2
// -> dK -> dO -> domega/dv/dtheta.
// domega/dv are batch-summed params: warp-reduce (dO*theta, dV*theta) then the
// lane-0 partial is WRITTEN (not atomicAdd'd) into a per-warp scratch slot
// (deterministic two-pass reduction). A
// second kernel sums the scratch over the warp axis in fixed order. dtheta is
// per-(b,d): accumulate into dtheta_acc.
__device__ __forceinline__ void propagate(
    const GState& g,
    float dg00, float dg01, float dg02, float dg03,
    float dg10, float dg11, float dg12, float dg13,
    float dg20, float dg21, float dg22, float dg23,
    float o0, float o1, float o2, float vv0, float vv1, float vv2,
    float theta, int lane, float* dom_slot, float* dv_slot, float& dtheta_acc) {
  // dR, dt
  float dR00=dg00,dR01=dg01,dR02=dg02;
  float dR10=dg10,dR11=dg11,dR12=dg12;
  float dR20=dg20,dR21=dg21,dR22=dg22;
  float dt0=dg03,dt1=dg13,dt2=dg23;

  float K00=0.0f,K11=0.0f,K22=0.0f;  // diag zero
  float K01=g.K01,K02=g.K02,K10=g.K10,K12=g.K12,K20=g.K20,K21=g.K21;
  float K2_00=g.K2_00,K2_01=g.K2_01,K2_02=g.K2_02;
  float K2_10=g.K2_10,K2_11=g.K2_11,K2_12=g.K2_12;
  float K2_20=g.K2_20,K2_21=g.K2_21,K2_22=g.K2_22;
  float V0=g.V0,V1=g.V1,V2=g.V2;
  float c1=g.c1,c2=g.c2,c3=g.c3;

  // dL/dc1 = sum_ij K[i,j]*dR[i,j]
  float dLdc1 = K00*dR00 + K01*dR01 + K02*dR02
              + K10*dR10 + K11*dR11 + K12*dR12
              + K20*dR20 + K21*dR21 + K22*dR22;
  // dL/dc2 from R + from t
  float dLdc2_R = K2_00*dR00 + K2_01*dR01 + K2_02*dR02
                + K2_10*dR10 + K2_11*dR11 + K2_12*dR12
                + K2_20*dR20 + K2_21*dR21 + K2_22*dR22;
  float dLdc2_t = g.KV0*dt0 + g.KV1*dt1 + g.KV2*dt2;
  float dLdc2 = dLdc2_R + dLdc2_t;
  float dLdc3 = g.K2V0*dt0 + g.K2V1*dt1 + g.K2V2*dt2;

  // dV
  float dV0 = dt0 + c2*(K00*dt0 + K10*dt1 + K20*dt2) + c3*(K2_00*dt0 + K2_10*dt1 + K2_20*dt2);
  float dV1 = dt1 + c2*(K01*dt0 + K11*dt1 + K21*dt2) + c3*(K2_01*dt0 + K2_11*dt1 + K2_21*dt2);
  float dV2 = dt2 + c2*(K02*dt0 + K12*dt1 + K22*dt2) + c3*(K2_02*dt0 + K2_12*dt1 + K2_22*dt2);

  // dK from t (c2*K@V): dK[i,j] += c2*dt[i]*V[j]
  float dK_t_00=c2*dt0*V0,dK_t_01=c2*dt0*V1,dK_t_02=c2*dt0*V2;
  float dK_t_10=c2*dt1*V0,dK_t_11=c2*dt1*V1,dK_t_12=c2*dt1*V2;
  float dK_t_20=c2*dt2*V0,dK_t_21=c2*dt2*V1,dK_t_22=c2*dt2*V2;
  // dK2 from t (c3*K2@V): dK2[i,j] += c3*dt[i]*V[j]
  float dK2_t_00=c3*dt0*V0,dK2_t_01=c3*dt0*V1,dK2_t_02=c3*dt0*V2;
  float dK2_t_10=c3*dt1*V0,dK2_t_11=c3*dt1*V1,dK2_t_12=c3*dt1*V2;
  float dK2_t_20=c3*dt2*V0,dK2_t_21=c3*dt2*V1,dK2_t_22=c3*dt2*V2;
  // total dK2 = c2*dR + dK2_t
  float dK2_00=c2*dR00+dK2_t_00, dK2_01=c2*dR01+dK2_t_01, dK2_02=c2*dR02+dK2_t_02;
  float dK2_10=c2*dR10+dK2_t_10, dK2_11=c2*dR11+dK2_t_11, dK2_12=c2*dR12+dK2_t_12;
  float dK2_20=c2*dR20+dK2_t_20, dK2_21=c2*dR21+dK2_t_21, dK2_22=c2*dR22+dK2_t_22;
  // dK2 -> dK via K2 = K@K: dK += dK2@K^T + K^T@dK2
  float dK_K2_00=(dK2_00*K00+dK2_01*K01+dK2_02*K02 + K00*dK2_00+K10*dK2_10+K20*dK2_20);
  float dK_K2_01=(dK2_00*K10+dK2_01*K11+dK2_02*K12 + K00*dK2_01+K10*dK2_11+K20*dK2_21);
  float dK_K2_02=(dK2_00*K20+dK2_01*K21+dK2_02*K22 + K00*dK2_02+K10*dK2_12+K20*dK2_22);
  float dK_K2_10=(dK2_10*K00+dK2_11*K01+dK2_12*K02 + K01*dK2_00+K11*dK2_10+K21*dK2_20);
  float dK_K2_11=(dK2_10*K10+dK2_11*K11+dK2_12*K12 + K01*dK2_01+K11*dK2_11+K21*dK2_21);
  float dK_K2_12=(dK2_10*K20+dK2_11*K21+dK2_12*K22 + K01*dK2_02+K11*dK2_12+K21*dK2_22);
  float dK_K2_20=(dK2_20*K00+dK2_21*K01+dK2_22*K02 + K02*dK2_00+K12*dK2_10+K22*dK2_20);
  float dK_K2_21=(dK2_20*K10+dK2_21*K11+dK2_22*K12 + K02*dK2_01+K12*dK2_11+K22*dK2_21);
  float dK_K2_22=(dK2_20*K20+dK2_21*K21+dK2_22*K22 + K02*dK2_02+K12*dK2_12+K22*dK2_22);
  // total dK = c1*dR + dK_t + dK_K2
  float dK00=c1*dR00+dK_t_00+dK_K2_00, dK01=c1*dR01+dK_t_01+dK_K2_01, dK02=c1*dR02+dK_t_02+dK_K2_02;
  float dK10=c1*dR10+dK_t_10+dK_K2_10, dK11=c1*dR11+dK_t_11+dK_K2_11, dK12=c1*dR12+dK_t_12+dK_K2_12;
  float dK20=c1*dR20+dK_t_20+dK_K2_20, dK21=c1*dR21+dK_t_21+dK_K2_21, dK22=c1*dR22+dK_t_22+dK_K2_22;
  // dO from K (axial of antisym part)
  float dO0_from_K = dK21 - dK12;
  float dO1_from_K = dK02 - dK20;
  float dO2_from_K = dK10 - dK01;
  // dL/dx
  float dx = dLdc1*g.dc1dx + dLdc2*g.dc2dx + dLdc3*g.dc3dx;
  float dO0 = dO0_from_K + 2.0f*g.O0*dx;
  float dO1 = dO1_from_K + 2.0f*g.O1*dx;
  float dO2 = dO2_from_K + 2.0f*g.O2*dx;

  // domega = dO*theta, dv = dV*theta (batch-summed). Warp-reduce the 32-lane
  // batch tile (deterministic tree reduction) then lane 0 WRITES the partial
  // into this warp's own scratch slot -- no atomicAdd, so it is bit-exact and
  // order-independent. The per-warp partials are summed in fixed order by the
  // reduce kernel. dom_slot/dv_slot point at THIS warp's scratch row.
  float do0 = warp_reduce_sum(dO0 * theta);
  float do1 = warp_reduce_sum(dO1 * theta);
  float do2 = warp_reduce_sum(dO2 * theta);
  float dvr0 = warp_reduce_sum(dV0 * theta);
  float dvr1 = warp_reduce_sum(dV1 * theta);
  float dvr2 = warp_reduce_sum(dV2 * theta);
  if (lane == 0) {
    dom_slot[0] = do0;
    dom_slot[1] = do1;
    dom_slot[2] = do2;
    dv_slot[0] = dvr0;
    dv_slot[1] = dvr1;
    dv_slot[2] = dvr2;
  }
  // dtheta (per b,d): += dO.o + dV.v
  dtheta_acc += dO0*o0 + dO1*o1 + dO2*o2 + dV0*vv0 + dV1*vv1 + dV2*vv2;
}

template <int RANK>
__global__ void screw_bwd_kernel(
    const float* __restrict__ F,       // [B,dof,4,4,4]
    const float* __restrict__ omega,   // [dof,2R,3]
    const float* __restrict__ v,       // [dof,2R,3]
    const float* __restrict__ theta,   // [B,dof]
    const float* __restrict__ alpha,   // [dof,2R,4,4]
    const float* __restrict__ dout,    // [B,dof,4,4,4]
    float* __restrict__ dF,            // [B,dof,4,4,4]
    float* __restrict__ domega_sc,     // [W,dof,2R,3]   per-warp scratch
    float* __restrict__ dv_sc,         // [W,dof,2R,3]   per-warp scratch
    float* __restrict__ dtheta,        // [B,dof]
    float* __restrict__ dalpha_sc,     // [W,dof,2R,4,4] per-warp scratch
    int B, int dof, int n_warps, float eps) {
  const int R2 = 2 * RANK;
  const int d = blockIdx.y;
  const int lane = threadIdx.x & 31;
  // Global warp id: each warp owns a distinct scratch row (no cross-warp
  // atomics). With 1 warp/block this is just blockIdx.x.
  const int warps_per_block = blockDim.x >> 5;
  const long warp_id = (long)blockIdx.x * warps_per_block + (threadIdx.x >> 5);
  long b = (long)blockIdx.x * blockDim.x + threadIdx.x;
  bool active = b < B;

  const float th = active ? theta[(long)b * dof + d] : 0.0f;

  // Load F[b,d] and dout[b,d]
  float Fm[LC][4][4], dO[LC][4][4];
  if (active) {
    const float* Fbase = F + ((long)b * dof + d) * (LC * 16);
    const float* dbase = dout + ((long)b * dof + d) * (LC * 16);
    #pragma unroll
    for (int c = 0; c < LC; c++)
      #pragma unroll
      for (int p = 0; p < 4; p++)
        #pragma unroll
        for (int q = 0; q < 4; q++) {
          Fm[c][p][q] = Fbase[c * 16 + p * 4 + q];
          dO[c][p][q] = dbase[c * 16 + p * 4 + q];
        }
  } else {
    #pragma unroll
    for (int c = 0; c < LC; c++)
      #pragma unroll
      for (int p = 0; p < 4; p++)
        #pragma unroll
        for (int q = 0; q < 4; q++) { Fm[c][p][q] = 0.0f; dO[c][p][q] = 0.0f; }
  }

  float dFm[LC][4][4];
  #pragma unroll
  for (int c = 0; c < LC; c++)
    #pragma unroll
    for (int p = 0; p < 4; p++)
      #pragma unroll
      for (int q = 0; q < 4; q++) dFm[c][p][q] = 0.0f;

  float dtheta_acc = 0.0f;

  const float* om_d = omega + (long)d * R2 * 3;
  const float* v_d  = v     + (long)d * R2 * 3;
  const float* al_d = alpha + (long)d * R2 * 16;
  // Per-warp gradient scratch rows: [warp_id, d, :, :]. Each warp writes its
  // own slot exactly once (deterministic); the reduce kernel sums over warp_id.
  float* dom_d = domega_sc + (warp_id * dof + d) * R2 * 3;
  float* dv_d  = dv_sc     + (warp_id * dof + d) * R2 * 3;
  float* dal_d = dalpha_sc + (warp_id * dof + d) * R2 * 16;

  // ============ RIGHT side ============
  #pragma unroll 1
  for (int r = 0; r < RANK; r++) {
    GState g;
    build_g(om_d[r*3+0], om_d[r*3+1], om_d[r*3+2],
            v_d[r*3+0],  v_d[r*3+1],  v_d[r*3+2], th, eps, g, true);
    const float* alr = al_d + r * 16;
    // dg accumulators (top 3 rows x 4 cols)
    float dg00=0,dg01=0,dg02=0,dg03=0,dg10=0,dg11=0,dg12=0,dg13=0,dg20=0,dg21=0,dg22=0,dg23=0;
    #pragma unroll
    for (int ci = 0; ci < LC; ci++) {
      // Fg[p][s] = (F[ci] @ g)[p][s]
      float Fg[4][4];
      #pragma unroll
      for (int p = 0; p < 4; p++) {
        Fg[p][0] = Fm[ci][p][0]*g.R00 + Fm[ci][p][1]*g.R10 + Fm[ci][p][2]*g.R20;
        Fg[p][1] = Fm[ci][p][0]*g.R01 + Fm[ci][p][1]*g.R11 + Fm[ci][p][2]*g.R21;
        Fg[p][2] = Fm[ci][p][0]*g.R02 + Fm[ci][p][1]*g.R12 + Fm[ci][p][2]*g.R22;
        Fg[p][3] = Fm[ci][p][0]*g.t0 + Fm[ci][p][1]*g.t1 + Fm[ci][p][2]*g.t2 + Fm[ci][p][3];
      }
      #pragma unroll
      for (int co = 0; co < LC; co++) {
        float a = alr[ci * 4 + co];
        // dalpha[d,r,ci,co] += sum_b <Fg, dout[co]>
        float dalpha_b = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; p++)
          #pragma unroll
          for (int q = 0; q < 4; q++)
            dalpha_b += Fg[p][q] * dO[co][p][q];
        float dalpha_sum = warp_reduce_sum(dalpha_b);
        if (lane == 0) dal_d[r * 16 + ci * 4 + co] = dalpha_sum;
        // dF[ci,pp,q] += a * (dout[co] @ g.T)[pp,q]
        #pragma unroll
        for (int pp = 0; pp < 4; pp++) {
          dFm[ci][pp][0] += a * (dO[co][pp][0]*g.R00 + dO[co][pp][1]*g.R01 + dO[co][pp][2]*g.R02 + dO[co][pp][3]*g.t0);
          dFm[ci][pp][1] += a * (dO[co][pp][0]*g.R10 + dO[co][pp][1]*g.R11 + dO[co][pp][2]*g.R12 + dO[co][pp][3]*g.t1);
          dFm[ci][pp][2] += a * (dO[co][pp][0]*g.R20 + dO[co][pp][1]*g.R21 + dO[co][pp][2]*g.R22 + dO[co][pp][3]*g.t2);
          dFm[ci][pp][3] += a * dO[co][pp][3];
        }
        // dg[q,s] += a * (F[ci].T @ dout[co])[q,s]   (rows 0..2)
        #pragma unroll
        for (int s = 0; s < 4; s++) {
          float fq0 = Fm[ci][0][0]*dO[co][0][s] + Fm[ci][1][0]*dO[co][1][s] + Fm[ci][2][0]*dO[co][2][s] + Fm[ci][3][0]*dO[co][3][s];
          float fq1 = Fm[ci][0][1]*dO[co][0][s] + Fm[ci][1][1]*dO[co][1][s] + Fm[ci][2][1]*dO[co][2][s] + Fm[ci][3][1]*dO[co][3][s];
          float fq2 = Fm[ci][0][2]*dO[co][0][s] + Fm[ci][1][2]*dO[co][1][s] + Fm[ci][2][2]*dO[co][2][s] + Fm[ci][3][2]*dO[co][3][s];
          if (s==0){dg00+=a*fq0;dg10+=a*fq1;dg20+=a*fq2;}
          else if (s==1){dg01+=a*fq0;dg11+=a*fq1;dg21+=a*fq2;}
          else if (s==2){dg02+=a*fq0;dg12+=a*fq1;dg22+=a*fq2;}
          else {dg03+=a*fq0;dg13+=a*fq1;dg23+=a*fq2;}
        }
      }
    }
    // ---- propagation chain (right): dg -> domega/dv/dtheta ----
    propagate(g, dg00,dg01,dg02,dg03,dg10,dg11,dg12,dg13,dg20,dg21,dg22,dg23,
              om_d[r*3+0],om_d[r*3+1],om_d[r*3+2],
              v_d[r*3+0],v_d[r*3+1],v_d[r*3+2], th, lane,
              &dom_d[r*3], &dv_d[r*3], dtheta_acc);
  }

  // ============ LEFT side ============
  #pragma unroll 1
  for (int r = 0; r < RANK; r++) {
    int rr = r + RANK;
    GState g;
    build_g(om_d[rr*3+0], om_d[rr*3+1], om_d[rr*3+2],
            v_d[rr*3+0],  v_d[rr*3+1],  v_d[rr*3+2], th, eps, g, true);
    const float* alr = al_d + rr * 16;
    float dg00=0,dg01=0,dg02=0,dg03=0,dg10=0,dg11=0,dg12=0,dg13=0,dg20=0,dg21=0,dg22=0,dg23=0;
    #pragma unroll
    for (int ci = 0; ci < LC; ci++) {
      // gF[p][q] = (g @ F[ci])[p][q]
      float gF[4][4];
      #pragma unroll
      for (int q = 0; q < 4; q++) {
        gF[0][q] = g.R00*Fm[ci][0][q] + g.R01*Fm[ci][1][q] + g.R02*Fm[ci][2][q] + g.t0*Fm[ci][3][q];
        gF[1][q] = g.R10*Fm[ci][0][q] + g.R11*Fm[ci][1][q] + g.R12*Fm[ci][2][q] + g.t1*Fm[ci][3][q];
        gF[2][q] = g.R20*Fm[ci][0][q] + g.R21*Fm[ci][1][q] + g.R22*Fm[ci][2][q] + g.t2*Fm[ci][3][q];
        gF[3][q] = Fm[ci][3][q];
      }
      #pragma unroll
      for (int co = 0; co < LC; co++) {
        float a = alr[ci * 4 + co];
        float dalpha_b = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; p++)
          #pragma unroll
          for (int q = 0; q < 4; q++)
            dalpha_b += gF[p][q] * dO[co][p][q];
        float dalpha_sum = warp_reduce_sum(dalpha_b);
        if (lane == 0) dal_d[rr * 16 + ci * 4 + co] = dalpha_sum;
        // dF[ci,q,s] += a * (g.T @ dout[co])[q,s]
        #pragma unroll
        for (int s = 0; s < 4; s++) {
          dFm[ci][0][s] += a * (g.R00*dO[co][0][s] + g.R10*dO[co][1][s] + g.R20*dO[co][2][s]);
          dFm[ci][1][s] += a * (g.R01*dO[co][0][s] + g.R11*dO[co][1][s] + g.R21*dO[co][2][s]);
          dFm[ci][2][s] += a * (g.R02*dO[co][0][s] + g.R12*dO[co][1][s] + g.R22*dO[co][2][s]);
          dFm[ci][3][s] += a * (g.t0*dO[co][0][s] + g.t1*dO[co][1][s] + g.t2*dO[co][2][s] + dO[co][3][s]);
        }
        // dg[p,q] += a * (dout[co] @ F[ci].T)[p,q]  (rows 0..2)
        #pragma unroll
        for (int q = 0; q < 4; q++) {
          float d0 = dO[co][0][0]*Fm[ci][q][0] + dO[co][0][1]*Fm[ci][q][1] + dO[co][0][2]*Fm[ci][q][2] + dO[co][0][3]*Fm[ci][q][3];
          float d1 = dO[co][1][0]*Fm[ci][q][0] + dO[co][1][1]*Fm[ci][q][1] + dO[co][1][2]*Fm[ci][q][2] + dO[co][1][3]*Fm[ci][q][3];
          float d2 = dO[co][2][0]*Fm[ci][q][0] + dO[co][2][1]*Fm[ci][q][1] + dO[co][2][2]*Fm[ci][q][2] + dO[co][2][3]*Fm[ci][q][3];
          if (q==0){dg00+=a*d0;dg10+=a*d1;dg20+=a*d2;}
          else if (q==1){dg01+=a*d0;dg11+=a*d1;dg21+=a*d2;}
          else if (q==2){dg02+=a*d0;dg12+=a*d1;dg22+=a*d2;}
          else {dg03+=a*d0;dg13+=a*d1;dg23+=a*d2;}
        }
      }
    }
    propagate(g, dg00,dg01,dg02,dg03,dg10,dg11,dg12,dg13,dg20,dg21,dg22,dg23,
              om_d[rr*3+0],om_d[rr*3+1],om_d[rr*3+2],
              v_d[rr*3+0],v_d[rr*3+1],v_d[rr*3+2], th, lane,
              &dom_d[rr*3], &dv_d[rr*3], dtheta_acc);
  }

  // store dF, dtheta (per-(b,d)-owned)
  if (active) {
    float* dFbase = dF + ((long)b * dof + d) * (LC * 16);
    #pragma unroll
    for (int c = 0; c < LC; c++)
      #pragma unroll
      for (int p = 0; p < 4; p++)
        #pragma unroll
        for (int q = 0; q < 4; q++)
          dFbase[c * 16 + p * 4 + q] = dFm[c][p][q];
    dtheta[(long)b * dof + d] = dtheta_acc;
  }
}

// =====================================================================
// FUSED BACKWARD
// =====================================================================
// grad_out:[B,n_links,4,4,4] is the grad wrt the layer output (post-residual).
//   dinput[b,link]  = grad_out[b,link]                       (residual term)
//                   + sum over joints d with joint_parent[d]==link of dF_screw[d]
// The residual term is seeded by copying grad_out -> dinput (a separate cheap
// kernel).  This kernel: thread (b,d) reads dout = grad_out[b, child_link[d]],
// runs the screw backward, and atomicAdds dFm into dinput[b, joint_parent[d]].
// dtheta / domega / dv / dalpha are computed exactly as the unfused kernel.
template <int RANK>
__global__ void screw_fused_bwd_kernel(
    const float* __restrict__ Lin,     // [B, n_links, 4,4,4]
    const float* __restrict__ omega,   // [dof, 2R, 3]
    const float* __restrict__ v,       // [dof, 2R, 3]
    const float* __restrict__ theta,   // [B, dof]
    const float* __restrict__ alpha,   // [dof, 2R, 4,4]
    const float* __restrict__ gout,    // [B, n_links, 4,4,4]  grad wrt output
    const long*  __restrict__ child_link,   // [dof]  joint -> driven link
    const long*  __restrict__ joint_parent, // [dof]  joint -> parent link
    const int8_t* __restrict__ parent_shared,// [dof]  1 if joint's parent link is driven by >1 joint
    float* __restrict__ dLin,          // [B, n_links, 4,4,4]  grad wrt input (seeded with grad_out)
    float* __restrict__ domega_sc,     // [W, dof, 2R, 3]    per-warp scratch
    float* __restrict__ dv_sc,         // [W, dof, 2R, 3]    per-warp scratch
    float* __restrict__ dtheta,        // [B, dof]
    float* __restrict__ dalpha_sc,     // [W, dof, 2R, 4,4]  per-warp scratch
    int B, int n_links, int dof, int n_warps, float eps) {
  const int R2 = 2 * RANK;
  const int d = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int warps_per_block = blockDim.x >> 5;
  const long warp_id = (long)blockIdx.x * warps_per_block + (threadIdx.x >> 5);
  long b = (long)blockIdx.x * blockDim.x + threadIdx.x;
  bool active = b < B;

  const int cl = (int)child_link[d];       // link driven by joint d
  const long pl = joint_parent[d];          // parent link of joint d
  const float th = active ? theta[(long)b * dof + d] : 0.0f;

  // Load parent F[b, pl] and dout = grad_out[b, cl]
  float Fm[LC][4][4], dO[LC][4][4];
  if (active) {
    const float* Fbase = Lin + ((long)b * n_links + pl) * (LC * 16);
    const float* dbase = gout + ((long)b * n_links + cl) * (LC * 16);
    #pragma unroll
    for (int c = 0; c < LC; c++)
      #pragma unroll
      for (int p = 0; p < 4; p++)
        #pragma unroll
        for (int q = 0; q < 4; q++) {
          Fm[c][p][q] = Fbase[c * 16 + p * 4 + q];
          dO[c][p][q] = dbase[c * 16 + p * 4 + q];
        }
  } else {
    #pragma unroll
    for (int c = 0; c < LC; c++)
      #pragma unroll
      for (int p = 0; p < 4; p++)
        #pragma unroll
        for (int q = 0; q < 4; q++) { Fm[c][p][q] = 0.0f; dO[c][p][q] = 0.0f; }
  }

  float dFm[LC][4][4];
  #pragma unroll
  for (int c = 0; c < LC; c++)
    #pragma unroll
    for (int p = 0; p < 4; p++)
      #pragma unroll
      for (int q = 0; q < 4; q++) dFm[c][p][q] = 0.0f;

  float dtheta_acc = 0.0f;

  const float* om_d = omega + (long)d * R2 * 3;
  const float* v_d  = v     + (long)d * R2 * 3;
  const float* al_d = alpha + (long)d * R2 * 16;
  // Per-warp gradient scratch rows (deterministic, no cross-warp atomics).
  float* dom_d = domega_sc + (warp_id * dof + d) * R2 * 3;
  float* dv_d  = dv_sc     + (warp_id * dof + d) * R2 * 3;
  float* dal_d = dalpha_sc + (warp_id * dof + d) * R2 * 16;

  // ============ RIGHT side ============
  #pragma unroll 1
  for (int r = 0; r < RANK; r++) {
    GState g;
    build_g(om_d[r*3+0], om_d[r*3+1], om_d[r*3+2],
            v_d[r*3+0],  v_d[r*3+1],  v_d[r*3+2], th, eps, g, true);
    const float* alr = al_d + r * 16;
    float dg00=0,dg01=0,dg02=0,dg03=0,dg10=0,dg11=0,dg12=0,dg13=0,dg20=0,dg21=0,dg22=0,dg23=0;
    #pragma unroll
    for (int ci = 0; ci < LC; ci++) {
      float Fg[4][4];
      #pragma unroll
      for (int p = 0; p < 4; p++) {
        Fg[p][0] = Fm[ci][p][0]*g.R00 + Fm[ci][p][1]*g.R10 + Fm[ci][p][2]*g.R20;
        Fg[p][1] = Fm[ci][p][0]*g.R01 + Fm[ci][p][1]*g.R11 + Fm[ci][p][2]*g.R21;
        Fg[p][2] = Fm[ci][p][0]*g.R02 + Fm[ci][p][1]*g.R12 + Fm[ci][p][2]*g.R22;
        Fg[p][3] = Fm[ci][p][0]*g.t0 + Fm[ci][p][1]*g.t1 + Fm[ci][p][2]*g.t2 + Fm[ci][p][3];
      }
      #pragma unroll
      for (int co = 0; co < LC; co++) {
        float a = alr[ci * 4 + co];
        float dalpha_b = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; p++)
          #pragma unroll
          for (int q = 0; q < 4; q++)
            dalpha_b += Fg[p][q] * dO[co][p][q];
        float dalpha_sum = warp_reduce_sum(dalpha_b);
        if (lane == 0) dal_d[r * 16 + ci * 4 + co] = dalpha_sum;
        #pragma unroll
        for (int pp = 0; pp < 4; pp++) {
          dFm[ci][pp][0] += a * (dO[co][pp][0]*g.R00 + dO[co][pp][1]*g.R01 + dO[co][pp][2]*g.R02 + dO[co][pp][3]*g.t0);
          dFm[ci][pp][1] += a * (dO[co][pp][0]*g.R10 + dO[co][pp][1]*g.R11 + dO[co][pp][2]*g.R12 + dO[co][pp][3]*g.t1);
          dFm[ci][pp][2] += a * (dO[co][pp][0]*g.R20 + dO[co][pp][1]*g.R21 + dO[co][pp][2]*g.R22 + dO[co][pp][3]*g.t2);
          dFm[ci][pp][3] += a * dO[co][pp][3];
        }
        #pragma unroll
        for (int s = 0; s < 4; s++) {
          float fq0 = Fm[ci][0][0]*dO[co][0][s] + Fm[ci][1][0]*dO[co][1][s] + Fm[ci][2][0]*dO[co][2][s] + Fm[ci][3][0]*dO[co][3][s];
          float fq1 = Fm[ci][0][1]*dO[co][0][s] + Fm[ci][1][1]*dO[co][1][s] + Fm[ci][2][1]*dO[co][2][s] + Fm[ci][3][1]*dO[co][3][s];
          float fq2 = Fm[ci][0][2]*dO[co][0][s] + Fm[ci][1][2]*dO[co][1][s] + Fm[ci][2][2]*dO[co][2][s] + Fm[ci][3][2]*dO[co][3][s];
          if (s==0){dg00+=a*fq0;dg10+=a*fq1;dg20+=a*fq2;}
          else if (s==1){dg01+=a*fq0;dg11+=a*fq1;dg21+=a*fq2;}
          else if (s==2){dg02+=a*fq0;dg12+=a*fq1;dg22+=a*fq2;}
          else {dg03+=a*fq0;dg13+=a*fq1;dg23+=a*fq2;}
        }
      }
    }
    propagate(g, dg00,dg01,dg02,dg03,dg10,dg11,dg12,dg13,dg20,dg21,dg22,dg23,
              om_d[r*3+0],om_d[r*3+1],om_d[r*3+2],
              v_d[r*3+0],v_d[r*3+1],v_d[r*3+2], th, lane,
              &dom_d[r*3], &dv_d[r*3], dtheta_acc);
  }

  // ============ LEFT side ============
  #pragma unroll 1
  for (int r = 0; r < RANK; r++) {
    int rr = r + RANK;
    GState g;
    build_g(om_d[rr*3+0], om_d[rr*3+1], om_d[rr*3+2],
            v_d[rr*3+0],  v_d[rr*3+1],  v_d[rr*3+2], th, eps, g, true);
    const float* alr = al_d + rr * 16;
    float dg00=0,dg01=0,dg02=0,dg03=0,dg10=0,dg11=0,dg12=0,dg13=0,dg20=0,dg21=0,dg22=0,dg23=0;
    #pragma unroll
    for (int ci = 0; ci < LC; ci++) {
      float gF[4][4];
      #pragma unroll
      for (int q = 0; q < 4; q++) {
        gF[0][q] = g.R00*Fm[ci][0][q] + g.R01*Fm[ci][1][q] + g.R02*Fm[ci][2][q] + g.t0*Fm[ci][3][q];
        gF[1][q] = g.R10*Fm[ci][0][q] + g.R11*Fm[ci][1][q] + g.R12*Fm[ci][2][q] + g.t1*Fm[ci][3][q];
        gF[2][q] = g.R20*Fm[ci][0][q] + g.R21*Fm[ci][1][q] + g.R22*Fm[ci][2][q] + g.t2*Fm[ci][3][q];
        gF[3][q] = Fm[ci][3][q];
      }
      #pragma unroll
      for (int co = 0; co < LC; co++) {
        float a = alr[ci * 4 + co];
        float dalpha_b = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; p++)
          #pragma unroll
          for (int q = 0; q < 4; q++)
            dalpha_b += gF[p][q] * dO[co][p][q];
        float dalpha_sum = warp_reduce_sum(dalpha_b);
        if (lane == 0) dal_d[rr * 16 + ci * 4 + co] = dalpha_sum;
        #pragma unroll
        for (int s = 0; s < 4; s++) {
          dFm[ci][0][s] += a * (g.R00*dO[co][0][s] + g.R10*dO[co][1][s] + g.R20*dO[co][2][s]);
          dFm[ci][1][s] += a * (g.R01*dO[co][0][s] + g.R11*dO[co][1][s] + g.R21*dO[co][2][s]);
          dFm[ci][2][s] += a * (g.R02*dO[co][0][s] + g.R12*dO[co][1][s] + g.R22*dO[co][2][s]);
          dFm[ci][3][s] += a * (g.t0*dO[co][0][s] + g.t1*dO[co][1][s] + g.t2*dO[co][2][s] + dO[co][3][s]);
        }
        #pragma unroll
        for (int q = 0; q < 4; q++) {
          float d0 = dO[co][0][0]*Fm[ci][q][0] + dO[co][0][1]*Fm[ci][q][1] + dO[co][0][2]*Fm[ci][q][2] + dO[co][0][3]*Fm[ci][q][3];
          float d1 = dO[co][1][0]*Fm[ci][q][0] + dO[co][1][1]*Fm[ci][q][1] + dO[co][1][2]*Fm[ci][q][2] + dO[co][1][3]*Fm[ci][q][3];
          float d2 = dO[co][2][0]*Fm[ci][q][0] + dO[co][2][1]*Fm[ci][q][1] + dO[co][2][2]*Fm[ci][q][2] + dO[co][2][3]*Fm[ci][q][3];
          if (q==0){dg00+=a*d0;dg10+=a*d1;dg20+=a*d2;}
          else if (q==1){dg01+=a*d0;dg11+=a*d1;dg21+=a*d2;}
          else if (q==2){dg02+=a*d0;dg12+=a*d1;dg22+=a*d2;}
          else {dg03+=a*d0;dg13+=a*d1;dg23+=a*d2;}
        }
      }
    }
    propagate(g, dg00,dg01,dg02,dg03,dg10,dg11,dg12,dg13,dg20,dg21,dg22,dg23,
              om_d[rr*3+0],om_d[rr*3+1],om_d[rr*3+2],
              v_d[rr*3+0],v_d[rr*3+1],v_d[rr*3+2], th, lane,
              &dom_d[rr*3], &dv_d[rr*3], dtheta_acc);
  }

  // scatter dFm into dLin[b, pl]. Each thread owns a distinct (b, d); the only
  // write collision is when two joints share a parent link (parent_shared==1),
  // which needs atomics. For the overwhelmingly-common 1:1 case the dLin slot
  // was seeded with grad_out (residual) by a prior thread set, so we ADD via a
  // single read-modify-write that is race-free for that (b, link) since exactly
  // one joint writes it AND the residual seed kernel already finished (separate
  // launch). Determinism: non-shared parents are bit-deterministic; only the
  // rare shared link uses atomicAdd (same numerical class as the eager
  // index_put backward).
  if (active) {
    float* dFbase = dLin + ((long)b * n_links + pl) * (LC * 16);
    bool shared = parent_shared[d] != 0;
    if (shared) {
      #pragma unroll
      for (int c = 0; c < LC; c++)
        #pragma unroll
        for (int p = 0; p < 4; p++)
          #pragma unroll
          for (int q = 0; q < 4; q++)
            atomicAdd(&dFbase[c * 16 + p * 4 + q], dFm[c][p][q]);
    } else {
      #pragma unroll
      for (int c = 0; c < LC; c++)
        #pragma unroll
        for (int p = 0; p < 4; p++)
          #pragma unroll
          for (int q = 0; q < 4; q++)
            dFbase[c * 16 + p * 4 + q] += dFm[c][p][q];
    }
    dtheta[(long)b * dof + d] = dtheta_acc;
  }
}

// Seed dLin with the residual grad: dLin[b,link] = grad_out[b,link].
__global__ void copy_resid_kernel(const float* __restrict__ gout,
                                  float* __restrict__ dLin, long n) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dLin[i] = gout[i];
}

// Deterministic second pass of the two-pass param-grad reduction. The backward
// kernel wrote one partial per warp into scratch [n_warps, P] (P = elements of
// the param-grad tensor, e.g. dof*2R*3 or dof*2R*16). Here each thread owns one
// param element p and sums the n_warps partials in FIXED warp order, so the
// result is bit-deterministic and independent of thread scheduling. out is [P].
__global__ void reduce_warp_partials_kernel(const float* __restrict__ scratch,
                                            float* __restrict__ out,
                                            int n_warps, long P) {
  long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= P) return;
  float acc = 0.0f;
  // Fixed ascending warp order -> deterministic rounding.
  for (int w = 0; w < n_warps; w++) acc += scratch[(long)w * P + p];
  out[p] = acc;
}

void screw_fused_bwd_impl(at::Tensor Lin, at::Tensor omega, at::Tensor v,
                          at::Tensor theta, at::Tensor alpha, at::Tensor gout,
                          at::Tensor child_link, at::Tensor joint_parent,
                          at::Tensor parent_shared,
                          at::Tensor dLin, at::Tensor domega, at::Tensor dv,
                          at::Tensor dtheta, at::Tensor dalpha, double eps) {
  int B = Lin.size(0), n_links = Lin.size(1);
  int dof = theta.size(1);
  int R = omega.size(1) / 2;
  const at::cuda::OptionalCUDAGuard guard(at::device_of(Lin));
  // Seed dLin with residual grad (grad_out copied through; bit-exact +grad_out).
  long nelem = (long)B * n_links * (LC * 16);
  {
    int t = 256; long bl = (nelem + t - 1) / t;
    copy_resid_kernel<<<bl, t, 0, at::cuda::getCurrentCUDAStream()>>>(gout.data_ptr<float>(), dLin.data_ptr<float>(), nelem);
  }
  int threads = 32;
  const char* env = getenv("SCREW_BWD_THREADS");
  if (env) { int t = atoi(env); if (t == 32 || t == 64 || t == 96 || t == 128 || t == 256) threads = t; }
  dim3 blocks((B + threads - 1) / threads, dof);
  const float* Lp = Lin.data_ptr<float>();
  const float* op = omega.data_ptr<float>();
  const float* vp = v.data_ptr<float>();
  const float* tp = theta.data_ptr<float>();
  const float* ap = alpha.data_ptr<float>();
  const float* gp = gout.data_ptr<float>();
  const long* clp = child_link.data_ptr<long>();
  const long* jpp = joint_parent.data_ptr<long>();
  const int8_t* psp = parent_shared.data_ptr<int8_t>();
  float* dLp = dLin.data_ptr<float>();
  float* dtp = dtheta.data_ptr<float>();
  float epsf = (float)eps;
  // Two-pass deterministic reduction: the kernel writes one
  // partial per warp into [n_warps, dof, 2R, *] scratch (no cross-warp atomics),
  // then reduce_warp_partials_kernel sums over the warp axis in fixed order.
  int warps_per_block = threads / 32;
  int n_warps = blocks.x * warps_per_block;  // blocks.x = cdiv(B, threads)
  auto opt = omega.options();
  at::Tensor dom_sc = at::empty({(long)n_warps, dof, 2 * R, 3}, opt);
  at::Tensor dv_sc  = at::empty({(long)n_warps, dof, 2 * R, 3}, opt);
  at::Tensor dal_sc = at::empty({(long)n_warps, dof, 2 * R, LC, LC}, opt);
  float* domp = dom_sc.data_ptr<float>();
  float* dvp  = dv_sc.data_ptr<float>();
  float* dalp = dal_sc.data_ptr<float>();
  #define DISP_FB(RK) screw_fused_bwd_kernel<RK><<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(Lp, op, vp, tp, ap, gp, clp, jpp, psp, dLp, domp, dvp, dtp, dalp, B, n_links, dof, n_warps, epsf)
  switch (R) {
    case 1:  DISP_FB(1);  break;
    case 6:  DISP_FB(6);  break;
    case 12: DISP_FB(12); break;
    default: AT_ERROR("screw_fused_bwd: unsupported rank ", R);
  }
  #undef DISP_FB
  // Reduce per-warp partials -> the real param grads (fixed-order, deterministic).
  {
    long Pom = (long)dof * 2 * R * 3;
    long Pal = (long)dof * 2 * R * LC * LC;
    int rt = 256;
    reduce_warp_partials_kernel<<<(Pom + rt - 1) / rt, rt, 0, at::cuda::getCurrentCUDAStream()>>>(domp, domega.data_ptr<float>(), n_warps, Pom);
    reduce_warp_partials_kernel<<<(Pom + rt - 1) / rt, rt, 0, at::cuda::getCurrentCUDAStream()>>>(dvp,  dv.data_ptr<float>(),     n_warps, Pom);
    reduce_warp_partials_kernel<<<(Pal + rt - 1) / rt, rt, 0, at::cuda::getCurrentCUDAStream()>>>(dalp, dalpha.data_ptr<float>(), n_warps, Pal);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void screw_bwd_impl(at::Tensor F, at::Tensor omega, at::Tensor v,
                    at::Tensor theta, at::Tensor alpha, at::Tensor dout,
                    at::Tensor dF, at::Tensor domega, at::Tensor dv,
                    at::Tensor dtheta, at::Tensor dalpha, double eps) {
  int B = F.size(0), dof = F.size(1);
  int R = omega.size(1) / 2;
  const at::cuda::OptionalCUDAGuard guard(at::device_of(F));
  // 32 threads/block (1 warp) is fastest: the per-thread propagation chain is
  // heavy + register-hungry (255 regs), so fewer threads/block lets many more
  // blocks reside per SM and hide that latency. Larger blocks regress.
  int threads = 32;
  const char* env = getenv("SCREW_BWD_THREADS");
  if (env) { int t = atoi(env); if (t == 32 || t == 64 || t == 96 || t == 128 || t == 256) threads = t; }
  dim3 blocks((B + threads - 1) / threads, dof);
  const float* Fp = F.data_ptr<float>();
  const float* op = omega.data_ptr<float>();
  const float* vp = v.data_ptr<float>();
  const float* tp = theta.data_ptr<float>();
  const float* ap = alpha.data_ptr<float>();
  const float* dop = dout.data_ptr<float>();
  float* dFp = dF.data_ptr<float>();
  float* dtp = dtheta.data_ptr<float>();
  float epsf = (float)eps;
  // Two-pass deterministic reduction: one partial per warp
  // into [n_warps, dof, 2R, *] scratch (no cross-warp atomics), then a
  // fixed-order sum over the warp axis.
  int warps_per_block = threads / 32;
  int n_warps = blocks.x * warps_per_block;  // blocks.x = cdiv(B, threads)
  auto opt = omega.options();
  at::Tensor dom_sc = at::empty({(long)n_warps, dof, 2 * R, 3}, opt);
  at::Tensor dv_sc  = at::empty({(long)n_warps, dof, 2 * R, 3}, opt);
  at::Tensor dal_sc = at::empty({(long)n_warps, dof, 2 * R, LC, LC}, opt);
  float* domp = dom_sc.data_ptr<float>();
  float* dvp  = dv_sc.data_ptr<float>();
  float* dalp = dal_sc.data_ptr<float>();
  #define DISP_BWD(RK) screw_bwd_kernel<RK><<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(Fp, op, vp, tp, ap, dop, dFp, domp, dvp, dtp, dalp, B, dof, n_warps, epsf)
  switch (R) {
    case 1:  DISP_BWD(1);  break;
    case 6:  DISP_BWD(6);  break;
    case 12: DISP_BWD(12); break;
    default: AT_ERROR("screw_bwd: unsupported rank ", R);
  }
  #undef DISP_BWD
  {
    long Pom = (long)dof * 2 * R * 3;
    long Pal = (long)dof * 2 * R * LC * LC;
    int rt = 256;
    reduce_warp_partials_kernel<<<(Pom + rt - 1) / rt, rt, 0, at::cuda::getCurrentCUDAStream()>>>(domp, domega.data_ptr<float>(), n_warps, Pom);
    reduce_warp_partials_kernel<<<(Pom + rt - 1) / rt, rt, 0, at::cuda::getCurrentCUDAStream()>>>(dvp,  dv.data_ptr<float>(),     n_warps, Pom);
    reduce_warp_partials_kernel<<<(Pal + rt - 1) / rt, rt, 0, at::cuda::getCurrentCUDAStream()>>>(dalp, dalpha.data_ptr<float>(), n_warps, Pal);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// =====================================================================
// TILED HIGH-LC KERNELS (runtime nlc, runtime RANK, dynamic shared memory)
// =====================================================================
// The nlc=4 kernels above hold F/out/dF per-THREAD in registers — that design
// hits the register file at nlc>=8 and cannot scale. These kernels instead
// give each BLOCK one (batch-tile BB, joint d) and keep every nlc-sized
// object in SHARED memory, with the lc x lc channel mix done as a tiled
// shared-memory GEMM (channel tile TS_TC). Nothing scales with nlc in the
// per-thread register file, so one kernel handles any nlc (verified 8..128)
// and any rank, with no per-nlc template bake.
//
// Determinism: identical policy to the nlc=4 kernels. dF/dtheta are
// block-owned direct writes; dalpha/domega/dv are per-BLOCK partials written
// (never atomicAdd'd) into scratch rows and summed in fixed order by a
// reduce kernel. At large nlc the dalpha scratch ([n_blocks, dof, 2R, nlc^2])
// would reach GBs, so the host launches the backward in fixed-order batch
// SLABS, reducing each slab's scratch into the grads with a fixed-order
// accumulate — still bit-deterministic run-to-run.

#define TS_TC 32        // channel tile (ci/co tile width)
#define TS_THREADS 256  // threads per block (small-lc default)
// At large nlc each block is a 99KB-smem heavyweight (1 block/SM); 512
// threads hides the sync-heavy pipeline's latency better there.
static int tiled_pick_threads(int nlc) {
  const char* e = getenv("SCREW_TILED_THREADS");
  if (e) { int t = atoi(e); if (t==128||t==256||t==512) return t; }
  return (nlc >= 64) ? 512 : TS_THREADS;
}

// Propagation chain dg -> (dO, dV) + dtheta term, no reductions. Math is the
// existing `propagate` verbatim with the warp-reduce tail removed.
__device__ __forceinline__ void propagate_core(
    const GState& g,
    const float* dg,   // [12]: rows 0..2 x cols 0..3 of dg (col 3 = dt)
    float o0, float o1, float o2, float vv0, float vv1, float vv2,
    float& dO0, float& dO1, float& dO2,
    float& dV0_o, float& dV1_o, float& dV2_o) {
  float dR00=dg[0],dR01=dg[1],dR02=dg[2],dt0=dg[3];
  float dR10=dg[4],dR11=dg[5],dR12=dg[6],dt1=dg[7];
  float dR20=dg[8],dR21=dg[9],dR22=dg[10],dt2=dg[11];

  float K00=0.0f,K11=0.0f,K22=0.0f;
  float K01=g.K01,K02=g.K02,K10=g.K10,K12=g.K12,K20=g.K20,K21=g.K21;
  float K2_00=g.K2_00,K2_01=g.K2_01,K2_02=g.K2_02;
  float K2_10=g.K2_10,K2_11=g.K2_11,K2_12=g.K2_12;
  float K2_20=g.K2_20,K2_21=g.K2_21,K2_22=g.K2_22;
  float V0=g.V0,V1=g.V1,V2=g.V2;
  float c1=g.c1,c2=g.c2,c3=g.c3;

  float dLdc1 = K00*dR00 + K01*dR01 + K02*dR02
              + K10*dR10 + K11*dR11 + K12*dR12
              + K20*dR20 + K21*dR21 + K22*dR22;
  float dLdc2_R = K2_00*dR00 + K2_01*dR01 + K2_02*dR02
                + K2_10*dR10 + K2_11*dR11 + K2_12*dR12
                + K2_20*dR20 + K2_21*dR21 + K2_22*dR22;
  float dLdc2_t = g.KV0*dt0 + g.KV1*dt1 + g.KV2*dt2;
  float dLdc2 = dLdc2_R + dLdc2_t;
  float dLdc3 = g.K2V0*dt0 + g.K2V1*dt1 + g.K2V2*dt2;

  float dV0 = dt0 + c2*(K00*dt0 + K10*dt1 + K20*dt2) + c3*(K2_00*dt0 + K2_10*dt1 + K2_20*dt2);
  float dV1 = dt1 + c2*(K01*dt0 + K11*dt1 + K21*dt2) + c3*(K2_01*dt0 + K2_11*dt1 + K2_21*dt2);
  float dV2 = dt2 + c2*(K02*dt0 + K12*dt1 + K22*dt2) + c3*(K2_02*dt0 + K2_12*dt1 + K2_22*dt2);

  float dK_t_00=c2*dt0*V0,dK_t_01=c2*dt0*V1,dK_t_02=c2*dt0*V2;
  float dK_t_10=c2*dt1*V0,dK_t_11=c2*dt1*V1,dK_t_12=c2*dt1*V2;
  float dK_t_20=c2*dt2*V0,dK_t_21=c2*dt2*V1,dK_t_22=c2*dt2*V2;
  float dK2_t_00=c3*dt0*V0,dK2_t_01=c3*dt0*V1,dK2_t_02=c3*dt0*V2;
  float dK2_t_10=c3*dt1*V0,dK2_t_11=c3*dt1*V1,dK2_t_12=c3*dt1*V2;
  float dK2_t_20=c3*dt2*V0,dK2_t_21=c3*dt2*V1,dK2_t_22=c3*dt2*V2;
  float dK2_00=c2*dR00+dK2_t_00, dK2_01=c2*dR01+dK2_t_01, dK2_02=c2*dR02+dK2_t_02;
  float dK2_10=c2*dR10+dK2_t_10, dK2_11=c2*dR11+dK2_t_11, dK2_12=c2*dR12+dK2_t_12;
  float dK2_20=c2*dR20+dK2_t_20, dK2_21=c2*dR21+dK2_t_21, dK2_22=c2*dR22+dK2_t_22;
  float dK_K2_00=(dK2_00*K00+dK2_01*K01+dK2_02*K02 + K00*dK2_00+K10*dK2_10+K20*dK2_20);
  float dK_K2_01=(dK2_00*K10+dK2_01*K11+dK2_02*K12 + K00*dK2_01+K10*dK2_11+K20*dK2_21);
  float dK_K2_02=(dK2_00*K20+dK2_01*K21+dK2_02*K22 + K00*dK2_02+K10*dK2_12+K20*dK2_22);
  float dK_K2_10=(dK2_10*K00+dK2_11*K01+dK2_12*K02 + K01*dK2_00+K11*dK2_10+K21*dK2_20);
  float dK_K2_12=(dK2_10*K20+dK2_11*K21+dK2_12*K22 + K01*dK2_02+K11*dK2_12+K21*dK2_22);
  float dK_K2_20=(dK2_20*K00+dK2_21*K01+dK2_22*K02 + K02*dK2_00+K12*dK2_10+K22*dK2_20);
  float dK_K2_21=(dK2_20*K10+dK2_21*K11+dK2_22*K12 + K02*dK2_01+K12*dK2_11+K22*dK2_21);
  float dK01=c1*dR01+dK_t_01+dK_K2_01, dK02=c1*dR02+dK_t_02+dK_K2_02;
  float dK10=c1*dR10+dK_t_10+dK_K2_10, dK12=c1*dR12+dK_t_12+dK_K2_12;
  float dK20=c1*dR20+dK_t_20+dK_K2_20, dK21=c1*dR21+dK_t_21+dK_K2_21;
  float dO0_from_K = dK21 - dK12;
  float dO1_from_K = dK02 - dK20;
  float dO2_from_K = dK10 - dK01;
  float dx = dLdc1*g.dc1dx + dLdc2*g.dc2dx + dLdc3*g.dc3dx;
  dO0 = dO0_from_K + 2.0f*g.O0*dx;
  dO1 = dO1_from_K + 2.0f*g.O1*dx;
  dO2 = dO2_from_K + 2.0f*g.O2*dx;
  dV0_o = dV0; dV1_o = dV1; dV2_o = dV2;
  (void)dK_K2_00; (void)dK_K2_12; (void)dK_K2_20;
}

// Shared-memory layout helpers — used by BOTH the kernels and the host
// launch code so the byte count can never drift.
__host__ __device__ static inline long tiled_fwd_smem_floats(int nlc, int BB) {
  long BB16 = (long)BB * 16;
  // sF [nlc,BB16] + sAcc [nlc,BB16] + sFg [TC,BB16] + sAl [TC,nlc] + sG [BB,16]
  return 2 * (long)nlc * BB16 + (long)TS_TC * BB16 + (long)TS_TC * nlc + (long)BB * 16;
}
__host__ __device__ static inline long tiled_bwd_smem_floats(int nlc, int BB) {
  long BB16 = (long)BB * 16;
  long gstate_fl = (sizeof(GState) + sizeof(float) - 1) / sizeof(float);
  // sF + sDout + sDFacc + sP(=Fg, reused as dFg)  each [nlc,BB16]
  // + sAlT [nlc,TC] + sG [BB,16] + sGS [BB,GState] + sDg [BB,12] + sRed [BB,8]
  return 4 * (long)nlc * BB16 + (long)nlc * TS_TC
       + (long)BB * 16 + (long)BB * gstate_fl + (long)BB * 12 + (long)BB * 8;
}

// ---------------------------------------------------------------------------
// FORWARD: grid (cdiv(B,BB), dof), TS_THREADS threads, dynamic smem.
// ---------------------------------------------------------------------------
__global__ void screw_tiled_fwd_kernel(
    const float* __restrict__ F,       // [B,dof,nlc,4,4]
    const float* __restrict__ omega,   // [dof,2R,3]
    const float* __restrict__ v,       // [dof,2R,3]
    const float* __restrict__ theta,   // [B,dof]
    const float* __restrict__ alpha,   // [dof,2R,nlc,nlc]
    float* __restrict__ out,           // [B,dof,nlc,4,4]
    int B, int dof, int nlc, int R2, float eps, int BB) {
  extern __shared__ float sm[];
  const int d = blockIdx.y;
  const long b0 = (long)blockIdx.x * BB;
  const int T = blockDim.x, tid = threadIdx.x;
  const int BB16 = BB * 16;
  float* sF   = sm;                          // [nlc][BB16]
  float* sAcc = sF + (long)nlc * BB16;        // [nlc][BB16]
  float* sFg  = sAcc + (long)nlc * BB16;      // [TS_TC][BB16]
  float* sAl  = sFg + (long)TS_TC * BB16;    // [TS_TC][nlc]
  float* sG   = sAl + (long)TS_TC * nlc;      // [BB][16]

  for (int idx = tid; idx < nlc * BB16; idx += T) {
    int ci = idx / BB16, m = idx % BB16, bb = m >> 4, e = m & 15;
    long b = b0 + bb;
    sF[idx] = (b < B) ? F[(((long)b * dof + d) * nlc + ci) * 16 + e] : 0.0f;
    sAcc[idx] = 0.0f;
  }
  __syncthreads();

  const float* om_d = omega + (long)d * R2 * 3;
  const float* v_d  = v     + (long)d * R2 * 3;
  const float* al_d = alpha + (long)d * R2 * nlc * nlc;
  const int RANK = R2 / 2;

  for (int r = 0; r < R2; r++) {
    const bool right = r < RANK;
    if (tid < BB) {
      long b = b0 + tid;
      float th = (b < B) ? theta[b * dof + d] : 0.0f;
      GState g;
      build_g(om_d[r*3+0], om_d[r*3+1], om_d[r*3+2],
              v_d[r*3+0],  v_d[r*3+1],  v_d[r*3+2], th, eps, g, false);
      float* gg = sG + tid * 16;
      gg[0]=g.R00; gg[1]=g.R01; gg[2]=g.R02; gg[3]=g.t0;
      gg[4]=g.R10; gg[5]=g.R11; gg[6]=g.R12; gg[7]=g.t1;
      gg[8]=g.R20; gg[9]=g.R21; gg[10]=g.R22; gg[11]=g.t2;
      gg[12]=0.0f; gg[13]=0.0f; gg[14]=0.0f; gg[15]=1.0f;
    }
    __syncthreads();

    for (int ci0 = 0; ci0 < nlc; ci0 += TS_TC) {
      const int tc = (nlc - ci0 < TS_TC) ? (nlc - ci0) : TS_TC;
      // Fg[cc][b][p][q] = (F@g) (right) or (g@F) (left), g as full 4x4.
      for (int idx = tid; idx < tc * BB16; idx += T) {
        int cc = idx / BB16, m = idx % BB16, bb = m >> 4, e = m & 15;
        int p = e >> 2, q = e & 3;
        const float* Fr = sF + ((long)(ci0 + cc) * BB16) + bb * 16;
        const float* gg = sG + bb * 16;
        float val;
        if (right)
          val = Fr[p*4+0]*gg[0*4+q] + Fr[p*4+1]*gg[1*4+q]
              + Fr[p*4+2]*gg[2*4+q] + Fr[p*4+3]*gg[3*4+q];
        else
          val = gg[p*4+0]*Fr[0*4+q] + gg[p*4+1]*Fr[1*4+q]
              + gg[p*4+2]*Fr[2*4+q] + gg[p*4+3]*Fr[3*4+q];
        sFg[idx] = val;
      }
      // alpha tile [tc][nlc] (in-channel rows ci0..ci0+tc, all out-channels)
      for (int idx = tid; idx < tc * nlc; idx += T)
        sAl[idx] = al_d[(long)r * nlc * nlc + (long)(ci0 + idx / nlc) * nlc + (idx % nlc)];
      __syncthreads();
      // mix: acc[co][m] += sum_cc alpha[cc][co] * Fg[cc][m]
      // Register-tiled 4(co) x 4(m): per cc, 4 alpha reads + one float4 Fg
      // read feed 16 FMAs (the naive form pays 2 smem reads per FMA, which
      // is what made the v1 mix smem-bandwidth-bound at large nlc). BB16 is
      // always a multiple of 16 so float4 on the m axis is always aligned.
      {
        const int mt = BB16 >> 2;
        const int cot = (nlc + 3) >> 2;
        for (int t4 = tid; t4 < cot * mt; t4 += T) {
          const int tco = (t4 / mt) * 4;
          const int tm4 = t4 % mt;
          const int cw = (nlc - tco < 4) ? (nlc - tco) : 4;
          float accv[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
          for (int cc = 0; cc < tc; cc++) {
            const float4 f = reinterpret_cast<const float4*>(sFg + (long)cc * BB16)[tm4];
            const float* arow = sAl + (long)cc * nlc + tco;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
              if (i < cw) {
                const float a = arow[i];
                accv[i][0] += a * f.x; accv[i][1] += a * f.y;
                accv[i][2] += a * f.z; accv[i][3] += a * f.w;
              }
            }
          }
          #pragma unroll
          for (int i = 0; i < 4; i++) {
            if (i < cw) {
              float4* dst = reinterpret_cast<float4*>(sAcc + (long)(tco + i) * BB16);
              float4 cur = dst[tm4];
              cur.x += accv[i][0]; cur.y += accv[i][1];
              cur.z += accv[i][2]; cur.w += accv[i][3];
              dst[tm4] = cur;
            }
          }
        }
      }
      __syncthreads();
    }
  }

  for (int idx = tid; idx < nlc * BB16; idx += T) {
    int co = idx / BB16, m = idx % BB16, bb = m >> 4, e = m & 15;
    long b = b0 + bb;
    if (b < B) out[(((long)b * dof + d) * nlc + co) * 16 + e] = sAcc[idx];
  }
}

// ---------------------------------------------------------------------------
// BACKWARD: grid (blocks_in_slab, dof). Block (b-tile, d). Per-r pipeline:
//   1) g (+chain intermediates) for the BB batches
//   2) sP = Fg (right) / gF (left), all nlc channels
//   3) dalpha[ci][co] = sum_m sP[ci][m]*dout[co][m]  -> per-block scratch row
//   4) sP <- dFg[ci][m] = sum_co alpha[ci][co]*dout[co][m]   (buffer reuse)
//   5) dF acc += dFg @ g^T (right) / g^T @ dFg (left)
//   6) dg[b] = sum_ci F^T@dFg (right) / dFg@F^T (left)
//   7) chain -> dtheta (register acc), dO*theta / dV*theta -> block partial
// ---------------------------------------------------------------------------
__global__ void screw_tiled_bwd_kernel(
    const float* __restrict__ F, const float* __restrict__ omega,
    const float* __restrict__ v, const float* __restrict__ theta,
    const float* __restrict__ alpha, const float* __restrict__ dout,
    float* __restrict__ dF,
    float* __restrict__ dom_sc,   // [n_sc,dof,2R,3]
    float* __restrict__ dv_sc,    // [n_sc,dof,2R,3]
    float* __restrict__ dtheta,   // [B,dof]
    float* __restrict__ dal_sc,   // [n_sc,dof,2R,nlc,nlc]
    int B, int dof, int nlc, int R2, float eps, int BB, long blk0) {
  extern __shared__ float sm[];
  const int d = blockIdx.y;
  const long b0 = (blk0 + blockIdx.x) * BB;
  const int T = blockDim.x, tid = threadIdx.x;
  const int BB16 = BB * 16;
  const long gstate_fl = (sizeof(GState) + sizeof(float) - 1) / sizeof(float);
  float* sF     = sm;                            // [nlc][BB16]
  float* sDout  = sF + (long)nlc * BB16;          // [nlc][BB16]
  float* sDFacc = sDout + (long)nlc * BB16;       // [nlc][BB16]
  float* sP     = sDFacc + (long)nlc * BB16;      // [nlc][BB16]  Fg / dFg
  float* sAlT   = sP + (long)nlc * BB16;          // [nlc][TS_TC]
  float* sG     = sAlT + (long)nlc * TS_TC;       // [BB][16]
  float* sGSf   = sG + (long)BB * 16;            // [BB][GState]
  float* sDg    = sGSf + (long)BB * gstate_fl;   // [BB][12]
  float* sRed   = sDg + (long)BB * 12;           // [BB][8]
  GState* sGS = reinterpret_cast<GState*>(sGSf);

  for (int idx = tid; idx < nlc * BB16; idx += T) {
    int ci = idx / BB16, m = idx % BB16, bb = m >> 4, e = m & 15;
    long b = b0 + bb;
    long off = (((long)b * dof + d) * nlc + ci) * 16 + e;
    sF[idx]     = (b < B) ? F[off]    : 0.0f;
    sDout[idx]  = (b < B) ? dout[off] : 0.0f;
    sDFacc[idx] = 0.0f;
  }
  __syncthreads();

  const float* om_d = omega + (long)d * R2 * 3;
  const float* v_d  = v     + (long)d * R2 * 3;
  const float* al_d = alpha + (long)d * R2 * nlc * nlc;
  const int RANK = R2 / 2;
  float th_b = 0.0f, dtheta_acc = 0.0f;
  if (tid < BB) {
    long b = b0 + tid;
    th_b = (b < B) ? theta[b * dof + d] : 0.0f;
  }

  for (int r = 0; r < R2; r++) {
    const bool right = r < RANK;
    // 1) g + chain intermediates
    if (tid < BB) {
      GState g;
      build_g(om_d[r*3+0], om_d[r*3+1], om_d[r*3+2],
              v_d[r*3+0],  v_d[r*3+1],  v_d[r*3+2], th_b, eps, g, true);
      sGS[tid] = g;
      float* gg = sG + tid * 16;
      gg[0]=g.R00; gg[1]=g.R01; gg[2]=g.R02; gg[3]=g.t0;
      gg[4]=g.R10; gg[5]=g.R11; gg[6]=g.R12; gg[7]=g.t1;
      gg[8]=g.R20; gg[9]=g.R21; gg[10]=g.R22; gg[11]=g.t2;
      gg[12]=0.0f; gg[13]=0.0f; gg[14]=0.0f; gg[15]=1.0f;
    }
    __syncthreads();
    // 2) sP = Fg / gF
    for (int idx = tid; idx < nlc * BB16; idx += T) {
      int ci = idx / BB16, m = idx % BB16, bb = m >> 4, e = m & 15;
      int p = e >> 2, q = e & 3;
      const float* Fr = sF + (long)ci * BB16 + bb * 16;
      const float* gg = sG + bb * 16;
      float val;
      if (right)
        val = Fr[p*4+0]*gg[0*4+q] + Fr[p*4+1]*gg[1*4+q]
            + Fr[p*4+2]*gg[2*4+q] + Fr[p*4+3]*gg[3*4+q];
      else
        val = gg[p*4+0]*Fr[0*4+q] + gg[p*4+1]*Fr[1*4+q]
            + gg[p*4+2]*Fr[2*4+q] + gg[p*4+3]*Fr[3*4+q];
      sP[idx] = val;
    }
    __syncthreads();
    // 3) dalpha partial: [ci][co] = sum_m sP[ci][m]*sDout[co][m]
    {
      float* dal_row = dal_sc + (((long)blockIdx.x * dof + d) * R2 + r) * nlc * nlc;
      // Register-tiled 4(ci) x 4(co), float4 along the K (=BB16) axis:
      // per m4, 8 float4 reads feed 64 FMAs.
      const int cit = (nlc + 3) >> 2;
      const int m4n = BB16 >> 2;
      for (int t4 = tid; t4 < cit * cit; t4 += T) {
        const int tci = (t4 / cit) * 4;
        const int tco = (t4 % cit) * 4;
        const int iw = (nlc - tci < 4) ? (nlc - tci) : 4;
        const int jw = (nlc - tco < 4) ? (nlc - tco) : 4;
        float acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        for (int m4 = 0; m4 < m4n; m4++) {
          float4 pv[4], qv[4];
          #pragma unroll
          for (int i = 0; i < 4; i++)
            pv[i] = (i < iw) ? reinterpret_cast<const float4*>(sP + (long)(tci + i) * BB16)[m4]
                             : make_float4(0,0,0,0);
          #pragma unroll
          for (int j = 0; j < 4; j++)
            qv[j] = (j < jw) ? reinterpret_cast<const float4*>(sDout + (long)(tco + j) * BB16)[m4]
                             : make_float4(0,0,0,0);
          #pragma unroll
          for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++)
              acc[i][j] += pv[i].x*qv[j].x + pv[i].y*qv[j].y
                         + pv[i].z*qv[j].z + pv[i].w*qv[j].w;
        }
        for (int i = 0; i < iw; i++)
          for (int j = 0; j < jw; j++)
            dal_row[(long)(tci + i) * nlc + (tco + j)] = acc[i][j];
      }
    }
    __syncthreads();   // step-3 readers done before sP is overwritten
    // 4) sP <- dFg = sum_co alpha[ci][co] * dout[co]
    for (int idx = tid; idx < nlc * BB16; idx += T) sP[idx] = 0.0f;
    __syncthreads();
    for (int co0 = 0; co0 < nlc; co0 += TS_TC) {
      const int tc = (nlc - co0 < TS_TC) ? (nlc - co0) : TS_TC;
      for (int idx = tid; idx < nlc * tc; idx += T) {
        int ci = idx / tc, cc = idx % tc;
        sAlT[ci * TS_TC + cc] = al_d[(long)r * nlc * nlc + (long)ci * nlc + (co0 + cc)];
      }
      __syncthreads();
      // Register-tiled 4(ci) x 4(m), float4 on m (same shape as the fwd mix).
      {
        const int mt = BB16 >> 2;
        const int cit = (nlc + 3) >> 2;
        for (int t4 = tid; t4 < cit * mt; t4 += T) {
          const int tci = (t4 / mt) * 4;
          const int tm4 = t4 % mt;
          const int iw = (nlc - tci < 4) ? (nlc - tci) : 4;
          float accv[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
          for (int cc = 0; cc < tc; cc++) {
            const float4 dv4 = reinterpret_cast<const float4*>(
                sDout + (long)(co0 + cc) * BB16)[tm4];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
              if (i < iw) {
                const float a = sAlT[(tci + i) * TS_TC + cc];
                accv[i][0] += a * dv4.x; accv[i][1] += a * dv4.y;
                accv[i][2] += a * dv4.z; accv[i][3] += a * dv4.w;
              }
            }
          }
          #pragma unroll
          for (int i = 0; i < 4; i++) {
            if (i < iw) {
              float4* dst = reinterpret_cast<float4*>(sP + (long)(tci + i) * BB16);
              float4 cur = dst[tm4];
              cur.x += accv[i][0]; cur.y += accv[i][1];
              cur.z += accv[i][2]; cur.w += accv[i][3];
              dst[tm4] = cur;
            }
          }
        }
      }
      __syncthreads();
    }
    // 5) dF acc:  right: dF[ci] += dFg[ci] @ g^T ;  left: dF[ci] += g^T @ dFg[ci]
    for (int idx = tid; idx < nlc * BB16; idx += T) {
      int ci = idx / BB16, m = idx % BB16, bb = m >> 4, e = m & 15;
      int p = e >> 2, q = e & 3;
      const float* Pg = sP + (long)ci * BB16 + bb * 16;   // dFg[ci][b]
      const float* gg = sG + bb * 16;
      float val;
      if (right)   // (dFg @ g^T)[p][q] = sum_s dFg[p][s] * g[q][s]
        val = Pg[p*4+0]*gg[q*4+0] + Pg[p*4+1]*gg[q*4+1]
            + Pg[p*4+2]*gg[q*4+2] + Pg[p*4+3]*gg[q*4+3];
      else         // (g^T @ dFg)[p][q] = sum_s g[s][p] * dFg[s][q]
        val = gg[0*4+p]*Pg[0*4+q] + gg[1*4+p]*Pg[1*4+q]
            + gg[2*4+p]*Pg[2*4+q] + gg[3*4+p]*Pg[3*4+q];
      sDFacc[idx] += val;
    }
    // 6) dg[b]: right: dg[k][s] = sum_ci sum_p F[ci][p][k]*dFg[ci][p][s]
    //           left:  dg[p][k] = sum_ci sum_q dFg[ci][p][q]*F[ci][k][q]
    // (no sync needed between 5 and 6: both only read sP/sF/sG and write
    //  disjoint regions; sDg consumers sync below)
    for (int idx = tid; idx < BB * 12; idx += T) {
      int bb = idx / 12, e = idx % 12;
      int row = e >> 2, col = e & 3;   // dg[row][col], row 0..2, col 0..3
      float s = 0.0f;
      for (int ci = 0; ci < nlc; ci++) {
        const float* Fr = sF + (long)ci * BB16 + bb * 16;
        const float* Pg = sP + (long)ci * BB16 + bb * 16;
        if (right) {
          // dg[row][col] += sum_p F[p][row] * dFg[p][col]
          s += Fr[0*4+row]*Pg[0*4+col] + Fr[1*4+row]*Pg[1*4+col]
             + Fr[2*4+row]*Pg[2*4+col] + Fr[3*4+row]*Pg[3*4+col];
        } else {
          // dg[row][col] += sum_q dFg[row][q] * F[col][q]
          s += Pg[row*4+0]*Fr[col*4+0] + Pg[row*4+1]*Fr[col*4+1]
             + Pg[row*4+2]*Fr[col*4+2] + Pg[row*4+3]*Fr[col*4+3];
        }
      }
      sDg[bb * 12 + e] = s;
    }
    __syncthreads();
    // 7) chain
    if (tid < BB) {
      long b = b0 + tid;
      float dO0, dO1, dO2, dV0, dV1, dV2;
      propagate_core(sGS[tid], sDg + tid * 12,
                     om_d[r*3+0], om_d[r*3+1], om_d[r*3+2],
                     v_d[r*3+0], v_d[r*3+1], v_d[r*3+2],
                     dO0, dO1, dO2, dV0, dV1, dV2);
      bool act = b < B;
      dtheta_acc += act ? (dO0*om_d[r*3+0] + dO1*om_d[r*3+1] + dO2*om_d[r*3+2]
                         + dV0*v_d[r*3+0] + dV1*v_d[r*3+1] + dV2*v_d[r*3+2]) : 0.0f;
      float* red = sRed + tid * 8;
      red[0] = act ? dO0 * th_b : 0.0f;
      red[1] = act ? dO1 * th_b : 0.0f;
      red[2] = act ? dO2 * th_b : 0.0f;
      red[3] = act ? dV0 * th_b : 0.0f;
      red[4] = act ? dV1 * th_b : 0.0f;
      red[5] = act ? dV2 * th_b : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {   // fixed-order sum over the BB batches -> block partial
      float a0=0,a1=0,a2=0,b0r=0,b1r=0,b2r=0;
      for (int bb = 0; bb < BB; bb++) {
        const float* red = sRed + bb * 8;
        a0 += red[0]; a1 += red[1]; a2 += red[2];
        b0r += red[3]; b1r += red[4]; b2r += red[5];
      }
      long row = (((long)blockIdx.x * dof + d) * R2 + r) * 3;
      dom_sc[row+0] = a0; dom_sc[row+1] = a1; dom_sc[row+2] = a2;
      dv_sc[row+0] = b0r; dv_sc[row+1] = b1r; dv_sc[row+2] = b2r;
    }
    __syncthreads();   // sG/sGS/sP rewritten next r
  }

  // store dF, dtheta (block-owned)
  for (int idx = tid; idx < nlc * BB16; idx += T) {
    int ci = idx / BB16, m = idx % BB16, bb = m >> 4, e = m & 15;
    long b = b0 + bb;
    if (b < B) dF[(((long)b * dof + d) * nlc + ci) * 16 + e] = sDFacc[idx];
  }
  if (tid < BB) {
    long b = b0 + tid;
    if (b < B) dtheta[b * dof + d] = dtheta_acc;
  }
}

// Fixed-order accumulate variant of the partial reduction (for batch slabs):
// out[p] += sum_w scratch[w*P + p].
__global__ void reduce_partials_accum_kernel(const float* __restrict__ scratch,
                                             float* __restrict__ out,
                                             int n_rows, long P) {
  long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= P) return;
  float acc = 0.0f;
  for (int w = 0; w < n_rows; w++) acc += scratch[(long)w * P + p];
  out[p] += acc;
}

static int tiled_env_bb(const char* name, int dflt) {
  const char* e = getenv(name);
  if (!e) return dflt;
  int t = atoi(e);
  return (t >= 1 && t <= 32) ? t : dflt;
}

static int tiled_pick_bb_fwd(int nlc) {
  int bb = (nlc <= 64) ? 8 : 4;
  return tiled_env_bb("SCREW_TILED_FWD_BB", bb);
}
static int tiled_pick_bb_bwd(int nlc) {
  int bb = (nlc <= 32) ? 8 : (nlc <= 64 ? 4 : 2);
  return tiled_env_bb("SCREW_TILED_BWD_BB", bb);
}

void screw_tiled_fwd_impl(at::Tensor F, at::Tensor omega, at::Tensor v,
                          at::Tensor theta, at::Tensor alpha, at::Tensor out,
                          double eps) {
  int B = F.size(0), dof = F.size(1), nlc = F.size(2);
  int R2 = omega.size(1);
  const at::cuda::OptionalCUDAGuard guard(at::device_of(F));
  int BB = tiled_pick_bb_fwd(nlc);
  long smem;
  for (;;) {  // halve BB if the smem request exceeds the device opt-in cap
    smem = tiled_fwd_smem_floats(nlc, BB) * sizeof(float);
    cudaError_t err = cudaFuncSetAttribute(
        screw_tiled_fwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (err == cudaSuccess) break;
    cudaGetLastError();
    TORCH_CHECK(BB > 1, "screw_tiled_fwd: smem ", smem, "B over cap even at BB=1");
    BB >>= 1;
  }
  dim3 blocks((B + BB - 1) / BB, dof);
  screw_tiled_fwd_kernel<<<blocks, tiled_pick_threads(nlc), smem, at::cuda::getCurrentCUDAStream()>>>(
      F.data_ptr<float>(), omega.data_ptr<float>(), v.data_ptr<float>(),
      theta.data_ptr<float>(), alpha.data_ptr<float>(), out.data_ptr<float>(),
      B, dof, nlc, R2, (float)eps, BB);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void screw_tiled_bwd_impl(at::Tensor F, at::Tensor omega, at::Tensor v,
                          at::Tensor theta, at::Tensor alpha, at::Tensor dout,
                          at::Tensor dF, at::Tensor domega, at::Tensor dv,
                          at::Tensor dtheta, at::Tensor dalpha, double eps) {
  int B = F.size(0), dof = F.size(1), nlc = F.size(2);
  int R2 = omega.size(1);
  const at::cuda::OptionalCUDAGuard guard(at::device_of(F));
  int BB = tiled_pick_bb_bwd(nlc);
  long smem;
  for (;;) {
    smem = tiled_bwd_smem_floats(nlc, BB) * sizeof(float);
    cudaError_t err = cudaFuncSetAttribute(
        screw_tiled_bwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (err == cudaSuccess) break;
    cudaGetLastError();
    TORCH_CHECK(BB > 1, "screw_tiled_bwd: smem ", smem, "B over cap even at BB=1");
    BB >>= 1;
  }
  long n_blocks_total = ((long)B + BB - 1) / BB;
  // Slab the batch axis so the dalpha scratch ([n_blocks, dof, 2R, nlc, nlc])
  // stays under a fixed budget at large nlc. Fixed slab order + fixed-order
  // accumulate keeps the reduction bit-deterministic.
  long per_block_fl = (long)dof * R2 * (nlc * (long)nlc + 6);
  long budget_fl = 512L * 1024 * 1024 / 4;   // 512 MB scratch budget
  const char* envb = getenv("SCREW_TILED_SCRATCH_MB");
  if (envb) { long mb = atol(envb); if (mb >= 16 && mb <= 8192) budget_fl = mb * 1024 * 1024 / 4; }
  long slab_blocks = budget_fl / per_block_fl;
  if (slab_blocks < 1) slab_blocks = 1;
  if (slab_blocks > n_blocks_total) slab_blocks = n_blocks_total;
  auto opt = omega.options();
  at::Tensor dom_sc = at::empty({slab_blocks, dof, R2, 3}, opt);
  at::Tensor dv_sc  = at::empty({slab_blocks, dof, R2, 3}, opt);
  at::Tensor dal_sc = at::empty({slab_blocks, dof, R2, nlc, nlc}, opt);
  // domega/dv/dalpha must start at zero (accumulated across slabs).
  domega.zero_(); dv.zero_(); dalpha.zero_();
  long Pom = (long)dof * R2 * 3;
  long Pal = (long)dof * R2 * nlc * nlc;
  int rt = 256;
  for (long blk0 = 0; blk0 < n_blocks_total; blk0 += slab_blocks) {
    int nb = (int)((n_blocks_total - blk0 < slab_blocks) ? (n_blocks_total - blk0)
                                                         : slab_blocks);
    dim3 blocks(nb, dof);
    screw_tiled_bwd_kernel<<<blocks, tiled_pick_threads(nlc), smem, at::cuda::getCurrentCUDAStream()>>>(
        F.data_ptr<float>(), omega.data_ptr<float>(), v.data_ptr<float>(),
        theta.data_ptr<float>(), alpha.data_ptr<float>(), dout.data_ptr<float>(),
        dF.data_ptr<float>(), dom_sc.data_ptr<float>(), dv_sc.data_ptr<float>(),
        dtheta.data_ptr<float>(), dal_sc.data_ptr<float>(),
        B, dof, nlc, R2, (float)eps, BB, blk0);
    reduce_partials_accum_kernel<<<(Pom + rt - 1) / rt, rt, 0, at::cuda::getCurrentCUDAStream()>>>(
        dom_sc.data_ptr<float>(), domega.data_ptr<float>(), nb, Pom);
    reduce_partials_accum_kernel<<<(Pom + rt - 1) / rt, rt, 0, at::cuda::getCurrentCUDAStream()>>>(
        dv_sc.data_ptr<float>(), dv.data_ptr<float>(), nb, Pom);
    reduce_partials_accum_kernel<<<(Pal + rt - 1) / rt, rt, 0, at::cuda::getCurrentCUDAStream()>>>(
        dal_sc.data_ptr<float>(), dalpha.data_ptr<float>(), nb, Pal);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace screw_transform
