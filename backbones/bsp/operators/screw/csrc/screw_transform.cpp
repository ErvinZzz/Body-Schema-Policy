#include <ATen/ATen.h>
#include <torch/extension.h>

namespace screw_transform {

void screw_fwd_impl(at::Tensor F, at::Tensor omega, at::Tensor v,
                    at::Tensor theta, at::Tensor alpha, at::Tensor out,
                    double eps);

void screw_bwd_impl(at::Tensor F, at::Tensor omega, at::Tensor v,
                    at::Tensor theta, at::Tensor alpha, at::Tensor dout,
                    at::Tensor dF, at::Tensor domega, at::Tensor dv,
                    at::Tensor dtheta, at::Tensor dalpha, double eps);

void screw_tiled_fwd_impl(at::Tensor F, at::Tensor omega, at::Tensor v,
                          at::Tensor theta, at::Tensor alpha, at::Tensor out,
                          double eps);

void screw_tiled_bwd_impl(at::Tensor F, at::Tensor omega, at::Tensor v,
                          at::Tensor theta, at::Tensor alpha, at::Tensor dout,
                          at::Tensor dF, at::Tensor domega, at::Tensor dv,
                          at::Tensor dtheta, at::Tensor dalpha, double eps);

void screw_fused_fwd_impl(at::Tensor Lin, at::Tensor omega, at::Tensor v,
                          at::Tensor theta, at::Tensor alpha,
                          at::Tensor link_to_joint, at::Tensor joint_parent,
                          at::Tensor link_mask, at::Tensor out, double eps);

// LC==4 with a baked rank uses the register-resident kernels;
// any other (LC, rank) uses the tiled shared-memory kernels (any LC/rank).
static bool use_baked_lc4(const at::Tensor& F, const at::Tensor& omega) {
  int LC = F.size(2);
  int R = omega.size(1) / 2;
  return LC == 4 && (R == 1 || R == 6 || R == 12);
}

// Native kernels require these float32 CUDA tensor layouts:
//   F: [B, dof, lc, 4, 4], omega/v: [dof, 2R, 3],
//   theta: [B, dof], alpha: [dof, 2R, lc, lc].
static void check_screw_inputs(const at::Tensor& F, const at::Tensor& omega,
                               const at::Tensor& v, const at::Tensor& theta,
                               const at::Tensor& alpha) {
  TORCH_CHECK(F.is_cuda() && omega.is_cuda() && v.is_cuda() &&
              theta.is_cuda() && alpha.is_cuda(),
              "all screw inputs (F, omega, v, theta, alpha) must be CUDA tensors");
  TORCH_CHECK(F.scalar_type() == at::kFloat && omega.scalar_type() == at::kFloat &&
              v.scalar_type() == at::kFloat && theta.scalar_type() == at::kFloat &&
              alpha.scalar_type() == at::kFloat,
              "all screw inputs must be float32");
  TORCH_CHECK(omega.device() == F.device() && v.device() == F.device() &&
              theta.device() == F.device() && alpha.device() == F.device(),
              "all screw inputs must be on the same CUDA device");
  TORCH_CHECK(F.dim() == 5 && F.size(3) == 4 && F.size(4) == 4,
              "F must be [B, dof, lc, 4, 4]");
  TORCH_CHECK(omega.dim() == 3 && omega.size(0) == F.size(1) && omega.size(2) == 3,
              "omega must be [dof, 2R, 3] with dof == F.size(1)");
  TORCH_CHECK(v.sizes() == omega.sizes(), "v must match omega shape [dof, 2R, 3]");
  TORCH_CHECK(omega.size(1) % 2 == 0, "omega.size(1) (=2R) must be even");
  TORCH_CHECK(theta.dim() == 2 && theta.size(0) == F.size(0) &&
              theta.size(1) == F.size(1), "theta must be [B, dof]");
  TORCH_CHECK(alpha.dim() == 4 && alpha.size(0) == F.size(1) &&
              alpha.size(1) == omega.size(1) &&
              alpha.size(2) == F.size(2) && alpha.size(3) == F.size(2),
              "alpha must be [dof, 2R, lc, lc] (multi-head alpha is not supported)");
}

void screw_fused_bwd_impl(at::Tensor Lin, at::Tensor omega, at::Tensor v,
                          at::Tensor theta, at::Tensor alpha, at::Tensor gout,
                          at::Tensor child_link, at::Tensor joint_parent,
                          at::Tensor parent_shared,
                          at::Tensor dLin, at::Tensor domega, at::Tensor dv,
                          at::Tensor dtheta, at::Tensor dalpha, double eps);

// The fused path uses lc=4 and rank in {1,6,12}. Index buffers are
// validated separately for forward and backward.
static void check_fused_core(const at::Tensor& Lin, const at::Tensor& omega,
                             const at::Tensor& v, const at::Tensor& theta,
                             const at::Tensor& alpha) {
  TORCH_CHECK(Lin.is_cuda() && omega.is_cuda() && v.is_cuda() && theta.is_cuda() &&
              alpha.is_cuda(), "fused Lin/omega/v/theta/alpha must be CUDA tensors");
  TORCH_CHECK(Lin.scalar_type() == at::kFloat && omega.scalar_type() == at::kFloat &&
              v.scalar_type() == at::kFloat && theta.scalar_type() == at::kFloat &&
              alpha.scalar_type() == at::kFloat,
              "fused Lin/omega/v/theta/alpha must be float32");
  TORCH_CHECK(omega.device() == Lin.device() && v.device() == Lin.device() &&
              theta.device() == Lin.device() && alpha.device() == Lin.device(),
              "all fused screw inputs must be on the same CUDA device");
  TORCH_CHECK(Lin.dim() == 5 && Lin.size(2) == 4 && Lin.size(3) == 4 && Lin.size(4) == 4,
              "fused Lin must be [B, n_links, lc=4, 4, 4] (lc is fixed to 4 on the fused path)");
  int dof = theta.size(1);
  int R = omega.size(1) / 2;
  TORCH_CHECK(omega.size(1) % 2 == 0, "omega.size(1) (=2R) must be even");
  TORCH_CHECK(R == 1 || R == 6 || R == 12,
              "fused path only bakes rank in {1,6,12}; got R=", R);
  TORCH_CHECK(omega.dim() == 3 && omega.size(0) == dof && omega.size(2) == 3,
              "omega must be [dof, 2R, 3] with dof == theta.size(1)");
  TORCH_CHECK(v.sizes() == omega.sizes(), "v must match omega shape [dof, 2R, 3]");
  TORCH_CHECK(theta.dim() == 2 && theta.size(0) == Lin.size(0),
              "theta must be [B, dof] with B == Lin.size(0)");
  TORCH_CHECK(alpha.dim() == 4 && alpha.size(0) == dof && alpha.size(1) == omega.size(1) &&
              alpha.size(2) == 4 && alpha.size(3) == 4, "alpha must be [dof, 2R, 4, 4]");
}

static void check_fused_inputs(const at::Tensor& Lin, const at::Tensor& omega,
                               const at::Tensor& v, const at::Tensor& theta,
                               const at::Tensor& alpha, const at::Tensor& link_to_joint,
                               const at::Tensor& joint_parent, const at::Tensor& link_mask) {
  check_fused_core(Lin, omega, v, theta, alpha);
  int n_links = Lin.size(1);
  int dof = theta.size(1);
  TORCH_CHECK(link_to_joint.is_cuda() && link_to_joint.scalar_type() == at::kLong &&
              link_to_joint.dim() == 1 && link_to_joint.size(0) == n_links,
              "link_to_joint must be a CUDA int64 [n_links] tensor");
  TORCH_CHECK(joint_parent.is_cuda() && joint_parent.scalar_type() == at::kLong &&
              joint_parent.dim() == 1 && joint_parent.size(0) == dof,
              "joint_parent must be a CUDA int64 [dof] tensor");
  TORCH_CHECK(link_mask.is_cuda() && link_mask.scalar_type() == at::kFloat &&
              link_mask.dim() == 1 && link_mask.size(0) == n_links,
              "link_mask must be a CUDA float32 [n_links] tensor");
  TORCH_CHECK(link_to_joint.device() == Lin.device() &&
              joint_parent.device() == Lin.device() && link_mask.device() == Lin.device(),
              "fused index and mask tensors must be on the input CUDA device");
}

at::Tensor screw_forward(at::Tensor F, at::Tensor omega, at::Tensor v,
                         at::Tensor theta, at::Tensor alpha, double eps) {
  check_screw_inputs(F, omega, v, theta, alpha);
  auto Fc = F.contiguous();
  auto out = at::empty_like(Fc);
  if (use_baked_lc4(Fc, omega))
    screw_fwd_impl(Fc, omega.contiguous(), v.contiguous(),
                   theta.contiguous(), alpha.contiguous(), out, eps);
  else
    screw_tiled_fwd_impl(Fc, omega.contiguous(), v.contiguous(),
                         theta.contiguous(), alpha.contiguous(), out, eps);
  return out;
}

std::vector<at::Tensor> screw_backward(at::Tensor F, at::Tensor omega,
                                       at::Tensor v, at::Tensor theta,
                                       at::Tensor alpha, at::Tensor dout,
                                       double eps) {
  check_screw_inputs(F, omega, v, theta, alpha);
  TORCH_CHECK(dout.is_cuda() && dout.scalar_type() == at::kFloat &&
              dout.sizes() == F.sizes(), "dout must be a float32 CUDA tensor matching F");
  TORCH_CHECK(dout.device() == F.device(), "dout must be on the input CUDA device");
  auto Fc = F.contiguous();
  auto dF = at::empty_like(Fc);
  auto dtheta = at::empty_like(theta);
  auto domega = at::zeros_like(omega);
  auto dv = at::zeros_like(v);
  auto dalpha = at::zeros_like(alpha);
  if (use_baked_lc4(Fc, omega))
    screw_bwd_impl(Fc, omega.contiguous(), v.contiguous(), theta.contiguous(),
                   alpha.contiguous(), dout.contiguous(),
                   dF, domega, dv, dtheta, dalpha, eps);
  else
    screw_tiled_bwd_impl(Fc, omega.contiguous(), v.contiguous(), theta.contiguous(),
                         alpha.contiguous(), dout.contiguous(),
                         dF, domega, dv, dtheta, dalpha, eps);
  return {dF, domega, dv, dtheta, dalpha};
}

at::Tensor screw_fused_forward(at::Tensor Lin, at::Tensor omega, at::Tensor v,
                               at::Tensor theta, at::Tensor alpha,
                               at::Tensor link_to_joint, at::Tensor joint_parent,
                               at::Tensor link_mask, double eps) {
  check_fused_inputs(Lin, omega, v, theta, alpha, link_to_joint, joint_parent, link_mask);
  auto Lc = Lin.contiguous();
  auto out = at::empty_like(Lc);
  screw_fused_fwd_impl(Lc, omega.contiguous(), v.contiguous(),
                       theta.contiguous(), alpha.contiguous(),
                       link_to_joint.contiguous(), joint_parent.contiguous(),
                       link_mask.contiguous(), out, eps);
  return out;
}

std::vector<at::Tensor> screw_fused_backward(
    at::Tensor Lin, at::Tensor omega, at::Tensor v, at::Tensor theta,
    at::Tensor alpha, at::Tensor gout, at::Tensor child_link,
    at::Tensor joint_parent, at::Tensor parent_shared, double eps) {
  check_fused_core(Lin, omega, v, theta, alpha);
  int dof = theta.size(1);
  TORCH_CHECK(gout.is_cuda() && gout.scalar_type() == at::kFloat && gout.sizes() == Lin.sizes(),
              "gout must be a float32 CUDA tensor matching Lin");
  TORCH_CHECK(child_link.is_cuda() && child_link.scalar_type() == at::kLong &&
              child_link.dim() == 1 && child_link.size(0) == dof,
              "child_link must be a CUDA int64 [dof] tensor");
  TORCH_CHECK(joint_parent.is_cuda() && joint_parent.scalar_type() == at::kLong &&
              joint_parent.dim() == 1 && joint_parent.size(0) == dof,
              "joint_parent must be a CUDA int64 [dof] tensor");
  TORCH_CHECK(parent_shared.is_cuda() && parent_shared.dim() == 1 &&
              parent_shared.size(0) == dof, "parent_shared must be a CUDA [dof] tensor");
  TORCH_CHECK(gout.device() == Lin.device() && child_link.device() == Lin.device() &&
              joint_parent.device() == Lin.device() && parent_shared.device() == Lin.device(),
              "fused gradients and index tensors must be on the input CUDA device");
  auto Lc = Lin.contiguous();
  auto dLin = at::empty_like(Lc);
  auto dtheta = at::empty_like(theta);
  auto domega = at::zeros_like(omega);
  auto dv = at::zeros_like(v);
  auto dalpha = at::zeros_like(alpha);
  screw_fused_bwd_impl(Lc, omega.contiguous(), v.contiguous(),
                       theta.contiguous(), alpha.contiguous(), gout.contiguous(),
                       child_link.contiguous(), joint_parent.contiguous(),
                       parent_shared.contiguous(),
                       dLin, domega, dv, dtheta, dalpha, eps);
  return {dLin, domega, dv, dtheta, dalpha};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &screw_forward, "screw forward");
  m.def("backward", &screw_backward, "screw backward");
  m.def("fused_forward", &screw_fused_forward, "fused screw forward");
  m.def("fused_backward", &screw_fused_backward, "fused screw backward");
}

} // namespace screw_transform
