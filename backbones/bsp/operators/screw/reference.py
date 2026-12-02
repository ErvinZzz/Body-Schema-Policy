"""PyTorch reference for the screw transform, used on CPU and in tests."""
import torch


def _twist_generators(omega, v):
    """4x4 twist matrices [[skew(omega), v], [0, 0]] with shape (..., 4, 4)."""
    zero = torch.zeros_like(omega[..., 0])
    wx, wy, wz = omega.unbind(-1)
    rows = [
        torch.stack([zero, -wz, wy, v[..., 0]], -1),
        torch.stack([wz, zero, -wx, v[..., 1]], -1),
        torch.stack([-wy, wx, zero, v[..., 2]], -1),
        torch.stack([zero, zero, zero, zero], -1),
    ]
    return torch.stack(rows, -2)


def screw_transform_reference(F, omega, v, theta, alpha, eps=1e-4):
    """Neural Screw Operator of Eq. (3) for every joint.

    Args:
      F: (B, D, C, 4, 4) parent-link features.
      omega, v: (D, 2R, 3) twists; the first R act from the right of F.
      theta: (B, D) latent joint coordinates.
      alpha: (D, 2R, C, C) channel mixtures, indexed [joint, transform, in, out].
      eps: small-angle threshold of the CUDA kernel's closed-form exponential.
        ``torch.matrix_exp`` needs none; the argument keeps the signatures equal.

    Returns (B, D, C, 4, 4) transformed features.
    """
    del eps
    rank = omega.shape[1] // 2
    motions = torch.matrix_exp(
        theta[:, :, None, None, None] * _twist_generators(omega, v)[None])   # (B, D, 2R, 4, 4)
    right = torch.einsum("bdcij,bdrjk->bdrcik", F, motions[:, :, :rank])
    left = torch.einsum("bdrij,bdcjk->bdrcik", motions[:, :, rank:], F)
    return (torch.einsum("bdrcik,drco->bdoik", right, alpha[:, :rank])
            + torch.einsum("bdrcik,drco->bdoik", left, alpha[:, rank:]))
