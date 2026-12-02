"""Body Schema Policy denoiser (Section 3).

The noisy action chunk, the diffusion step and the observation condition
initialize a latent body schema on the robot tree: joint tokens J, link tokens
L and a global token g. Neural screw blocks (``backbones.bsp.schema``) update
the schema. After every block with body self-attention, the joint and global
tokens also read the image patch tokens through body-queried cross-attention
(Eq. 5). The readout conditions a shared temporal decoder on each action
coordinate's joint feature c_n = W_c [J_n; vec L_p(n)], or on the global token
for coordinates outside the tree.

The Rodrigues Network baseline reuses this denoiser with the upstream Rodrigues
blocks and readout (``operator='rodrigues'``, ``head='mlp'``).
"""
import math

import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from backbones.bsp.schema import BSP_BACKBONE, NeuralScrewBlock, canonical_backbone, child_links
from backbones.common.temporal_blocks import ConditionalResidualBlock1D, Conv1dBlock

VISUAL_CROSS_ATTENTION_SDPA_BACKEND = "math"


def deterministic_visual_cross_attention(attention, query, key_value):
    """Visual cross-attention evaluated with the math SDPA backend."""
    with sdpa_kernel(backends=[SDPBackend.MATH]):
        return attention(query, key_value, key_value, need_weights=False)[0]


# Unitree G1 upper body with Dex3-1 hands: waist (3), two arms (7 each) and
# three fingers per hand (thumb 3, middle 2, index 2), 31 joints in total.
# Joint d drives link d + 1 and hangs from link G1_JOINT_PARENT[d]; link 0 is
# the pelvis.
G1_JOINT_PARENT = [0, 1, 2,                      # waist yaw, roll, pitch
                   3, 4, 5, 6, 7, 8, 9,          # left arm, from the torso (link 3)
                   10, 11, 12,                   # left thumb, from the left wrist (link 10)
                   10, 14,                       # left middle finger
                   10, 16,                       # left index finger
                   3, 18, 19, 20, 21, 22, 23,    # right arm, from the torso
                   24, 25, 26,                   # right thumb, from the right wrist (link 24)
                   24, 28,                       # right middle finger
                   24, 30]                       # right index finger
G1_LINK_PARENT = [-1] + list(range(31))
# Action coordinate of each joint. SIMPLE orders the right hand as
# [thumb, index, middle], so the last four entries cross the tree order.
G1_JOINT_TO_ACTION = [30, 28, 29,
                      14, 15, 16, 17, 18, 19, 20,
                      0, 1, 2,
                      3, 4,
                      5, 6,
                      21, 22, 23, 24, 25, 26, 27,
                      7, 8, 9,
                      12, 13,
                      10, 11]
# Base height and the navigation command are not joints of the tree.
G1_DIRECT_DIMS = [31, 32, 33, 34, 35]

# name -> (joint_parent, link_parent, joint_to_action, direct_dims)
TREES = {
    'g1': (G1_JOINT_PARENT, G1_LINK_PARENT, G1_JOINT_TO_ACTION, G1_DIRECT_DIMS),
}
# Run configurations written before the release call the G1 tree "full".
_TREE_ALIASES = {'full': 'g1'}
HEADS = ('temporal', 'mlp')


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half = self.dim // 2
        e = math.log(10000) / (half - 1)
        e = torch.exp(torch.arange(half, device=x.device) * -e)
        e = x[:, None] * e[None, :]
        return torch.cat((e.sin(), e.cos()), dim=-1)


class BodySchemaDenoiser(nn.Module):
    """Predict the diffusion noise of an action chunk with a latent body schema.

    Args:
      act_dim, pred_horizon: action chunk shape (T, A).
      global_cond_dim: width of the observation condition.
      operator: 'bsp' (neural screw blocks) or 'rodrigues' (baseline blocks).
      num_layers, link_channels, joint_channels, global_token_dim, rank: schema size;
        C, C_J, C_g and R in the paper.
      attention_every: body self-attention (and the visual read) runs after every
        ``attention_every``-th block and after the last block.
      head: 'temporal' (BSP readout) or 'mlp' (Rodrigues readout).
      tree: robot tree in ``TREES``.
      dec_hidden, dec_blocks, dec_kernel, feat_dim, n_groups: temporal decoder size.
      vis_token_dim, vis_tokens_n: patch-token width and count; 0 disables the
        visual read (pooled image features then travel in the condition).
    """

    def __init__(self, act_dim=36, pred_horizon=16, global_cond_dim=36, operator=BSP_BACKBONE,
                 diffusion_step_embed_dim=128, num_layers=8, link_channels=8, joint_channels=64,
                 global_token_dim=256, attention_dim=256, num_heads=8, dropout=0.0, rank=6,
                 attention_every=4, head='temporal', tree='g1',
                 dec_hidden=128, dec_blocks=4, dec_kernel=5, feat_dim=128, n_groups=8,
                 vis_token_dim=0, vis_tokens_n=49):
        super().__init__()
        operator = canonical_backbone(operator)
        if operator not in (BSP_BACKBONE, 'rodrigues'):
            raise ValueError(f"operator must be {BSP_BACKBONE!r} or 'rodrigues', got {operator!r}")
        if head not in HEADS:
            raise ValueError(f"head must be one of {HEADS}, got {head!r}")
        tree = _TREE_ALIASES.get(tree, tree)
        joint_parent, link_parent, joint_to_action, direct_dims = TREES[tree]
        n_joints = len(joint_parent)
        self.operator = operator
        self.act_dim = act_dim
        self.pred_horizon = pred_horizon
        self.link_channels = link_channels
        self.joint_channels = joint_channels
        self.n_joints = n_joints
        self.head = head
        lp = torch.tensor(link_parent, dtype=torch.long)
        jp = torch.tensor(joint_parent, dtype=torch.long)
        self.register_buffer('joint_parent', jp)
        # Visual queries and the readout pair joint token J_d with its parent link L_p(d).
        self.register_buffer('attn_link_index', jp.clone(), persistent=False)
        self.register_buffer('j2a', torch.tensor(joint_to_action, dtype=torch.long))
        self.register_buffer('direct_dims', torch.tensor(direct_dims, dtype=torch.long))

        dsed = diffusion_step_embed_dim
        self.dsed = dsed
        self.time = nn.Sequential(SinusoidalPosEmb(dsed), nn.Linear(dsed, dsed * 4), nn.Mish(),
                                  nn.Linear(dsed * 4, dsed))
        # Every token is initialized from the full noisy chunk, the step and the condition.
        init_dim = pred_horizon * act_dim + dsed + global_cond_dim
        self.joint_embed = nn.Linear(init_dim, n_joints * joint_channels)
        self.link_embed = nn.Linear(init_dim, (n_joints + 1) * link_channels * 16)
        self.global_embed = nn.Linear(init_dim, global_token_dim)

        self._xattn_at = [(i + 1) % attention_every == 0 or i == num_layers - 1
                          for i in range(num_layers)]
        child = child_links(lp)
        blocks = []
        for i in range(num_layers):
            if operator == BSP_BACKBONE:
                blocks.append(NeuralScrewBlock(jp, child, link_channels, joint_channels,
                                               global_token_dim, rank, attention_dim, num_heads,
                                               dropout, self_attention=self._xattn_at[i]))
            else:
                from backbones.baselines.rodrigues.denoising import rodrigues_block
                blocks.append(rodrigues_block(lp, jp, link_channels, joint_channels,
                                              global_token_dim, attention_dim, num_heads,
                                              dropout, self_attention=self._xattn_at[i]))
        self.blocks = nn.ModuleList(blocks)

        joint_feat_dim = joint_channels + link_channels * 16
        self.vis_token_dim = int(vis_token_dim)
        self.visual_cross_attention_sdpa_backend = (
            VISUAL_CROSS_ATTENTION_SDPA_BACKEND if self.vis_token_dim > 0 else None)
        if self.vis_token_dim > 0:
            self.vis_pe = nn.Parameter(torch.randn(1, vis_tokens_n, self.vis_token_dim) * 0.02)
            self.vis_kv = nn.Linear(self.vis_token_dim, attention_dim)
            self.vis_q_joint = nn.Linear(joint_feat_dim, attention_dim)
            self.vis_q_global = nn.Linear(global_token_dim, attention_dim)
            self.vis_xattn = nn.ModuleList([
                nn.MultiheadAttention(attention_dim, num_heads, dropout=dropout, batch_first=True)
                for _ in range(sum(self._xattn_at))])
            self.vis_out_joint = nn.Linear(attention_dim, joint_channels)
            self.vis_out_global = nn.Linear(attention_dim, global_token_dim)
            self.vis_ln = nn.LayerNorm(attention_dim)

        n_direct = len(direct_dims)
        if head == 'mlp':
            from backbones.baselines.rodrigues.denoising import readout_heads
            self.joint_heads, self.direct_head = readout_heads(
                n_joints, joint_feat_dim, global_token_dim, n_direct, pred_horizon)
        else:
            # c_n for joint coordinates, the global token plus a learned
            # per-coordinate embedding for the direct coordinates.
            self.feat_dim = feat_dim
            self.kin_cond = nn.Linear(joint_feat_dim, feat_dim)
            self.dir_cond = nn.Linear(global_token_dim, feat_dim)
            self.dir_embed = nn.Parameter(torch.randn(n_direct, feat_dim) * 0.02)
            # Shared FiLM-conditioned Conv1D decoder over each coordinate's trajectory.
            cond_dim = feat_dim + dsed
            self.conv_in = nn.Conv1d(1, dec_hidden, dec_kernel, padding=dec_kernel // 2)
            self.dec = nn.ModuleList([
                ConditionalResidualBlock1D(dec_hidden, dec_hidden, cond_dim=cond_dim,
                                           kernel_size=dec_kernel, n_groups=n_groups)
                for _ in range(dec_blocks)])
            self.conv_out = nn.Sequential(Conv1dBlock(dec_hidden, dec_hidden, dec_kernel,
                                                      n_groups=n_groups),
                                          nn.Conv1d(dec_hidden, 1, 1))

    def _step_embedding(self, timestep, batch_size, device):
        ts = timestep
        if not torch.is_tensor(ts):
            ts = torch.tensor([ts], dtype=torch.float32, device=device)
        elif ts.ndim == 0:
            ts = ts[None].to(device)
        return self.time(ts.expand(batch_size).float())

    def _initial_schema(self, sample, te, global_cond):
        B = sample.shape[0]
        feat = torch.cat([sample.reshape(B, -1), te, global_cond], dim=-1)
        j = self.joint_embed(feat).reshape(B, self.n_joints, self.joint_channels)
        l = self.link_embed(feat).reshape(B, self.n_joints + 1, self.link_channels, 4, 4)
        g = self.global_embed(feat)
        return j, l, g

    def _joint_features(self, j, l):
        """[J_d; vec L_p(d)] for every joint, shape (B, D, C_J + 16 C)."""
        return torch.cat([j, l[:, self.attn_link_index].reshape(j.shape[0], self.n_joints, -1)],
                         dim=-1)

    def _visual_read(self, j, l, g, kv, attention, attend):
        """Body-queried cross-attention of Eq. (5): joints and g read the patch tokens."""
        q = torch.cat([self.vis_q_joint(self._joint_features(j, l)),
                       self.vis_q_global(g)[:, None, :]], dim=1)
        att = attend(attention, q, kv)
        j = j + self.vis_out_joint(att[:, :self.n_joints])
        g = g + self.vis_out_global(att[:, self.n_joints])
        return j, g

    def _features(self, sample, timestep, global_cond, vis_tokens=None, visual_cache=None):
        attend = (deterministic_visual_cross_attention if visual_cache is None
                  else visual_cache.attention)
        te = self._step_embedding(timestep, sample.shape[0], sample.device)
        j, l, g = self._initial_schema(sample, te, global_cond)
        kv = None
        if self.vis_token_dim > 0:
            if vis_tokens is None:
                raise ValueError("this denoiser reads visual tokens; pass vis_tokens")
            kv = (self.vis_ln(self.vis_kv(vis_tokens + self.vis_pe)) if visual_cache is None
                  else visual_cache.kv)
        site = 0
        for bi, blk in enumerate(self.blocks):
            j, l, g = blk(j, l, g)
            if kv is not None and self._xattn_at[bi]:
                j, g = self._visual_read(j, l, g, kv, self.vis_xattn[site], attend)
                site += 1
        return self._joint_features(j, l), g, te

    def forward(self, sample, timestep, global_cond, vis_tokens=None, visual_cache=None):
        joint_feat, g, te = self._features(sample, timestep, global_cond, vis_tokens=vis_tokens,
                                           visual_cache=visual_cache)
        if self.head == 'mlp':
            return self._mlp_readout(sample, joint_feat, g)
        return self._temporal_readout(sample, joint_feat, g, te)

    def _mlp_readout(self, sample, joint_feat, g):
        B, T, A = sample.shape
        joint_out = self.joint_heads(joint_feat).reshape(B, self.n_joints, T).transpose(1, 2)
        direct = self.direct_head(g).reshape(B, T, len(self.direct_dims))
        out = torch.zeros(B, T, A, device=sample.device, dtype=joint_out.dtype)
        out[..., self.j2a] = joint_out
        out[..., self.direct_dims] = direct
        return out

    def _temporal_readout(self, sample, joint_feat, g, te):
        B, T, A = sample.shape
        kin_feat = self.kin_cond(joint_feat)                                   # (B, D, F)
        dir_feat = self.dir_cond(g)[:, None, :] + self.dir_embed[None]         # (B, n_direct, F)
        dim_feat = torch.zeros(B, A, self.feat_dim, device=sample.device, dtype=kin_feat.dtype)
        dim_feat[:, self.j2a] = kin_feat
        dim_feat[:, self.direct_dims] = dir_feat
        cond = torch.cat([dim_feat, te[:, None, :].expand(B, A, self.dsed)], dim=-1)
        cond = cond.reshape(B * A, -1)
        x = sample.moveaxis(-1, -2).reshape(B * A, 1, T)                       # one trajectory per coordinate
        x = self.conv_in(x)
        for blk in self.dec:
            x = blk(x, cond)
        x = self.conv_out(x)
        return x.reshape(B, A, T).moveaxis(-1, -2)
