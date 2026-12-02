"""Fused CUDA screw transport, compiled on first use unless prebuilt.

CPU tensors use the PyTorch reference in ``reference.py``.
"""
import os
import torch
from torch.utils.cpp_extension import load

from .reference import screw_transform_reference

_THIS = os.path.dirname(os.path.abspath(__file__))
_CSRC = os.path.join(_THIS, "csrc")

_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        # Load the prebuilt extension when available, then fall back to JIT.
        try:
            from . import _C  # type: ignore
            _ext = _C
            return _ext
        except Exception:
            pass
        # SCREW_FAST_MATH=0 selects the build without --use_fast_math.
        fast = os.environ.get("SCREW_FAST_MATH", "1") != "0"
        cuda_flags = ["-O3", "-lineinfo"]
        name = "screw_transform_C"
        if fast:
            cuda_flags.append("--use_fast_math")
            name = "screw_transform_C_fast"
        _ext = load(
            name=name,
            sources=[
                os.path.join(_CSRC, "screw_transform.cpp"),
                os.path.join(_CSRC, "screw_transform_cuda.cu"),
            ],
            extra_cflags=["-O3"],
            extra_cuda_cflags=cuda_flags,
            verbose=False,
        )
    return _ext


class _ScrewOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, F, omega, v, theta, alpha, eps):
        ext = _get_ext()
        F = F.contiguous(); omega = omega.contiguous(); v = v.contiguous()
        theta = theta.contiguous(); alpha = alpha.contiguous()
        out = ext.forward(F, omega, v, theta, alpha, float(eps))
        ctx.save_for_backward(F, omega, v, theta, alpha)
        ctx.eps = float(eps)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        ext = _get_ext()
        F, omega, v, theta, alpha = ctx.saved_tensors
        dF, domega, dv, dtheta, dalpha = ext.backward(
            F, omega, v, theta, alpha, grad_out.contiguous(), ctx.eps)
        return dF, domega, dv, dtheta, dalpha, None


def screw_op(F, omega, v, theta, alpha, eps=1e-4):
    """Screw transform of Eq. (3); see ``screw_transform_reference`` for shapes."""
    if not F.is_cuda:
        return screw_transform_reference(F, omega, v, theta, alpha, eps)
    return _ScrewOp.apply(F, omega, v, theta, alpha, eps)


class _ScrewFusedOp(torch.autograd.Function):
    """Block-fused screw layer: folds the parent-gather, the screw bilinear,
    the child-scatter and the masked residual into a single CUDA forward and a
    single CUDA backward (no per-op index_select / index_add / index_put / mul /
    add launches). Output is the POST-RESIDUAL, PRE-LayerNorm layer features
    [B, n_links, lc, 4, 4]. Computes the same composition as:

        F_parent = link[:, joint_parent]
        transformed = screw_op(F_parent, omega, v, theta, alpha)
        gathered = transformed.index_select(1, link_to_joint)
        out = gathered * link_mask + link
    """

    @staticmethod
    def forward(ctx, link, omega, v, theta, alpha,
                link_to_joint, joint_parent, link_mask, child_link,
                parent_shared, eps):
        ext = _get_ext()
        link = link.contiguous()
        omega = omega.contiguous(); v = v.contiguous()
        theta = theta.contiguous(); alpha = alpha.contiguous()
        out = ext.fused_forward(link, omega, v, theta, alpha,
                                link_to_joint, joint_parent, link_mask, float(eps))
        ctx.save_for_backward(link, omega, v, theta, alpha,
                              child_link, joint_parent, parent_shared)
        ctx.eps = float(eps)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        ext = _get_ext()
        (link, omega, v, theta, alpha,
         child_link, joint_parent, parent_shared) = ctx.saved_tensors
        dLin, domega, dv, dtheta, dalpha = ext.fused_backward(
            link, omega, v, theta, alpha, grad_out.contiguous(),
            child_link, joint_parent, parent_shared, ctx.eps)
        # grads only for (link, omega, v, theta, alpha); index buffers + eps -> None
        return (dLin, domega, dv, dtheta, dalpha,
                None, None, None, None, None, None)


def screw_fused_op(link, omega, v, theta, alpha,
                   link_to_joint, joint_parent, link_mask, child_link,
                   parent_shared, eps=1e-4):
    """Fused screw layer (gather+screw+scatter+residual). See _ScrewFusedOp.

    Args:
      link:           [B, n_links, lc, 4, 4]  full link feature (residual input)
      omega, v:       [dof, 2R, 3]
      theta:          [B, dof]
      alpha:          [dof, 2R, lc, lc]
      link_to_joint:  [n_links] long  link -> driving joint (base any; masked)
      joint_parent:   [dof] long       joint -> parent link
      link_mask:      [n_links] float  1.0 non-base, 0.0 base
      child_link:     [dof] long       joint -> driven link (for bwd scatter)
      parent_shared:  [dof] int8       1 if joint's parent link driven by >1 joint
    Returns: [B, n_links, lc, 4, 4]  post-residual, pre-LayerNorm.
    """
    return _ScrewFusedOp.apply(link, omega, v, theta, alpha,
                               link_to_joint, joint_parent, link_mask,
                               child_link, parent_shared, eps)
