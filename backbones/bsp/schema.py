"""Latent body schema layers (Section 3.2).

The schema holds joint tokens J (B, D, C_J), link tokens L (B, D+1, C, 4, 4)
and a global token g (B, C_g) on the robot's body graph. Joint d connects its
parent link p(d) to its child link c(d); link 0 is the root.

A neural screw block applies three updates:

* ``ScrewTransport``: the Neural Screw Operator of Eq. (3). Each joint predicts
  a latent coordinate from its token and moves the parent-link features to its
  child link with learned screw motions, followed by L <- LN(L + L~).
* ``JointUpdate``: J_d <- J_d + W_d vec(L_c(d)) of Eq. (4).
* ``BodySelfAttention`` (periodic blocks only): self-attention over the link
  tokens and the global token. Joint tokens are left unchanged.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from backbones.bsp.operators.screw import screw_op

BSP_BACKBONE = "bsp"

# Run configurations written before the release name the screw operator
# "naive_screw"; "screw" is accepted as a short form.
_BACKBONE_ALIASES = {"naive_screw": BSP_BACKBONE, "screw": BSP_BACKBONE}


def canonical_backbone(name):
    """Return the release name of a backbone recorded in a run configuration."""
    return _BACKBONE_ALIASES.get(name, name)


def child_links(link_parent):
    """Child link c(d) of every joint, from the driving joint of every link."""
    link_parent = torch.as_tensor(link_parent, dtype=torch.long)
    n_joints = int((link_parent >= 0).sum())
    child = torch.full((n_joints,), -1, dtype=torch.long)
    for link, joint in enumerate(link_parent.tolist()):
        if joint >= 0:
            child[joint] = link
    if bool((child < 0).any()):
        raise ValueError("every joint must drive exactly one child link")
    return child


class ScrewTransport(nn.Module):
    """Parent-to-child screw transport with the residual LayerNorm of Eq. (4).

    Each joint carries ``2 * rank`` twists xi_r = (omega_r, v_r) and channel
    mixtures alpha_r: the first ``rank`` act from the right of the parent-link
    features and the rest from the left. The transform is evaluated by the
    fused CUDA operator in ``backbones.bsp.operators.screw``.
    """

    def __init__(self, parent_link, child_link, link_channels, joint_channels, rank, eps=1e-4):
        super().__init__()
        n_joints = len(parent_link)
        self.n_joints = n_joints
        self.eps = eps
        self.register_buffer("parent_link", torch.as_tensor(parent_link, dtype=torch.long).clone(),
                             persistent=False)
        self.register_buffer("child_link", torch.as_tensor(child_link, dtype=torch.long).clone(),
                             persistent=False)
        n_transforms = 2 * rank
        self.omega = nn.Parameter(0.01 * torch.randn(n_joints, n_transforms, 3))
        self.v = nn.Parameter(0.01 * torch.randn(n_joints, n_transforms, 3))
        alpha = 0.01 * torch.randn(n_joints, n_transforms, link_channels, link_channels)
        alpha[:, 0] = torch.eye(link_channels)
        self.alpha = nn.Parameter(alpha)
        self.coordinate = nn.Linear(joint_channels, 1)
        self.norm = nn.LayerNorm([n_joints + 1, link_channels, 4, 4])
        # Set by the serving fast path when child link d+1 belongs to joint d.
        self.in_place_update = False

    def forward(self, joints, links):
        theta = self.coordinate(joints).squeeze(-1)                       # (B, D)
        moved = screw_op(links[:, self.parent_link], self.omega, self.v, theta,
                         self.alpha, self.eps)                            # (B, D, C, 4, 4)
        if self.in_place_update:
            if self.training or torch.is_grad_enabled():
                raise RuntimeError("the in-place link update is for inference only")
            updated = links.clone()
            updated[:, 1:].add_(moved)
        else:
            transported = torch.zeros_like(links)
            transported[:, self.child_link] = moved
            updated = links + transported
        return self.norm(updated)


class JointUpdate(nn.Module):
    """Update every joint token from the features of the link it drives."""

    def __init__(self, child_link, link_channels, joint_channels):
        super().__init__()
        n_joints = len(child_link)
        self.register_buffer("child_link", torch.as_tensor(child_link, dtype=torch.long).clone(),
                             persistent=False)
        self.weight = nn.Parameter(torch.zeros(n_joints, 16 * link_channels, joint_channels))
        self.bias = nn.Parameter(torch.zeros(n_joints, joint_channels))
        nn.init.xavier_normal_(self.weight)

    def forward(self, joints, links):
        child = links[:, self.child_link].flatten(2)                      # (B, D, 16C)
        return joints + (torch.einsum("bni,nio->bno", child, self.weight) + self.bias)


class BodySelfAttention(nn.Module):
    """Multi-head self-attention over the link tokens and the global token."""

    def __init__(self, n_links, link_channels, global_dim, width, num_heads, dropout):
        super().__init__()
        if width % num_heads:
            raise ValueError(f"attention width {width} must be divisible by {num_heads} heads")
        self.num_heads = num_heads
        link_dim = 16 * link_channels
        self.link_k = nn.Linear(link_dim, width)
        self.link_q = nn.Linear(link_dim, width)
        self.link_v = nn.Linear(link_dim, width)
        self.global_k = nn.Linear(global_dim, width)
        self.global_q = nn.Linear(global_dim, width)
        self.global_v = nn.Linear(global_dim, width)
        self.link_out = nn.Linear(width, link_dim)
        self.global_out = nn.Linear(width, global_dim)
        self.dropout = nn.Dropout(dropout)
        self.link_norm = nn.LayerNorm([n_links, link_channels, 4, 4])
        self.global_norm = nn.LayerNorm(global_dim)

    def _heads(self, x):
        batch, n_tokens, width = x.shape
        return x.reshape(batch, n_tokens, self.num_heads, width // self.num_heads).transpose(1, 2)

    def forward(self, links, g):
        # Keys, queries and values are formed in this order, each from its own
        # view of the inputs; this fixes the order in which autograd sums their
        # gradients, so training reproduces the paper's runs bit for bit.
        batch, n_links = links.shape[:2]
        k = torch.cat([self.link_k(links.reshape(batch, n_links, -1)), self.global_k(g).unsqueeze(1)], dim=1)
        q = torch.cat([self.link_q(links.reshape(batch, n_links, -1)), self.global_q(g).unsqueeze(1)], dim=1)
        v = torch.cat([self.link_v(links.reshape(batch, n_links, -1)), self.global_v(g).unsqueeze(1)], dim=1)
        k, q, v = self._heads(k), self._heads(q), self._heads(v)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (k.shape[-1] ** 0.5)
        weights = self.dropout(F.softmax(scores, dim=-1))
        mixed = torch.matmul(weights, v).transpose(1, 2).reshape(batch, n_links + 1, -1)
        link_update = self.link_out(mixed[:, :n_links]).reshape_as(links)
        global_update = self.global_out(mixed[:, -1:]).squeeze(1)
        return self.link_norm(link_update + links), self.global_norm(global_update + g)


# Parameter names of checkpoints written before the release, relative to a block.
_PRE_RELEASE_KEYS = {
    "op.omega": "transport.omega",
    "op.v": "transport.v",
    "op.alpha": "transport.alpha",
    "op.theta_proj.weight": "transport.coordinate.weight",
    "op.theta_proj.bias": "transport.coordinate.bias",
    "op.layer_norm.weight": "transport.norm.weight",
    "op.layer_norm.bias": "transport.norm.bias",
    "joint.joint_linear_layers.weight_list.0": "joint_update.weight",
    "joint.joint_linear_layers.bias_list.0": "joint_update.bias",
}
for _old, _new in (("link_embedding_", "link_"), ("global_token_embedding_", "global_")):
    for _axis in "kqv":
        for _tensor in ("weight", "bias"):
            _PRE_RELEASE_KEYS[f"attn.{_old}{_axis}.{_tensor}"] = f"self_attention.{_new}{_axis}.{_tensor}"
for _old, _new in (("link_output", "link_out"), ("global_token_output", "global_out"),
                   ("link_layer_norm", "link_norm"), ("global_token_layer_norm", "global_norm")):
    for _tensor in ("weight", "bias"):
        _PRE_RELEASE_KEYS[f"attn.{_old}.{_tensor}"] = f"self_attention.{_new}.{_tensor}"
# Index tables that older checkpoints stored; the block rebuilds them from the graph.
_PRE_RELEASE_INDEX_KEYS = ("op.joint_parent", "op.not_base_link", "op.joint_index")


class NeuralScrewBlock(nn.Module):
    """Screw transport, joint update, and optional body self-attention."""

    def __init__(self, parent_link, child_link, link_channels, joint_channels, global_dim,
                 rank, attention_width, num_heads, dropout, self_attention):
        super().__init__()
        n_links = len(parent_link) + 1
        self.transport = ScrewTransport(parent_link, child_link, link_channels,
                                        joint_channels, rank)
        self.joint_update = JointUpdate(child_link, link_channels, joint_channels)
        self.self_attention = (BodySelfAttention(n_links, link_channels, global_dim,
                                                 attention_width, num_heads, dropout)
                               if self_attention else None)
        self._register_load_state_dict_pre_hook(self._rename_pre_release_keys)

    @staticmethod
    def _rename_pre_release_keys(state_dict, prefix, *_):
        for key in [k for k in state_dict if k.startswith(prefix)]:
            name = key[len(prefix):]
            if name in _PRE_RELEASE_INDEX_KEYS:
                del state_dict[key]
            elif name in _PRE_RELEASE_KEYS:
                state_dict[prefix + _PRE_RELEASE_KEYS[name]] = state_dict.pop(key)

    def forward(self, joints, links, g):
        links = self.transport(joints, links)
        joints = self.joint_update(joints, links)
        if self.self_attention is not None:
            links, g = self.self_attention(links, g)
        return joints, links, g
