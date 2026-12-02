"""Patch Policy diffusion head for the SIMPLE comparison.

Ported from Zhou et al. (arXiv:2607.18236, gaoyuezhou/patch_policy, MIT).
The decoder uses causal attention over actions and cross-attends to the
diffusion timestep and image patches. SIMPLE concatenates proprioception
to the patch features. The size-matched configuration has eight layers,
four attention heads, and width 304.
"""
from __future__ import annotations

import math
from typing import Optional, Union

import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel

# Every visual cross-attention path uses math SDPA (as in
# ConditionalUnet1DXAttn and BodySchemaDenoiser): PyTorch's automatic CUDA
# backend can select a memory-efficient backward with nondeterministic
# reductions.  The same pin is applied to the whole decoder call here (its
# self-attention over 16 action tokens and its cross-attention over the 257
# memory tokens), which changes no parameter and no attention topology; the
# trainer records it as visual_cross_attention_sdpa_backend and serve verifies.
VISUAL_CROSS_ATTENTION_SDPA_BACKEND = "math"


class SinusoidalPosEmb(nn.Module):
    """diffusion_policy.py:16-:29, verbatim."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


def generate_mask_matrix(npatch, nwindow):
    """gpt.py:61-:70, verbatim: (1, 1, nwindow*npatch, nwindow*npatch) with ones
    where a patch of window i may attend a patch of window j <= i."""
    zeros = torch.zeros(npatch, npatch)
    ones = torch.ones(npatch, npatch)
    rows = []
    for i in range(nwindow):
        row = torch.cat([ones] * (i + 1) + [zeros] * (nwindow - i - 1), dim=1)
        rows.append(row)
    mask = torch.cat(rows, dim=0).unsqueeze(0).unsqueeze(0)
    return mask


class PatchPolicyTransformer(nn.Module):
    """TransformerForDiffusion (causal_attn, time_as_cond, obs_as_cond,
    n_cond_layers=0) with the G1 'stack' conditioning done in forward().

    forward(sample (B,T,act), timestep, global_cond (B, n_obs_steps*state_dim),
            vis_tokens (B, n_obs_steps*n_patches, token_dim)) -> (B,T,act)
    is the calling convention G1VisuomotorPolicy uses for every token trunk.
    """

    def __init__(self, input_dim: int, output_dim: int, horizon: int,
                 n_obs_steps: int, token_dim: int, state_dim: int,
                 n_patches: int, n_layer: int = 8, n_head: int = 4,
                 n_emb: int = 256, p_drop_emb: float = 0.0,
                 p_drop_attn: float = 0.1):
        super().__init__()
        if n_emb <= 0 or n_head <= 0 or n_emb % n_head:
            raise ValueError(
                f"n_emb must be a positive multiple of n_head, got {n_emb}, {n_head}")
        if n_emb < 4 or n_emb % 2:
            # SinusoidalPosEmb splits the width into sin/cos halves and divides
            # by (half_dim - 1): an odd width mis-sizes the time token and a
            # width below 4 divides by zero.
            raise ValueError(
                f"n_emb must be an even width >= 4 for the sinusoidal time "
                f"embedding, got {n_emb}")
        if n_layer < 1:
            raise ValueError(f"n_layer must be >= 1, got {n_layer}")
        if not (0.0 <= p_drop_emb < 1.0 and 0.0 <= p_drop_attn < 1.0):
            raise ValueError("dropouts must be in [0, 1)")
        if n_obs_steps < 1 or n_patches < 1:
            raise ValueError("n_obs_steps and n_patches must be >= 1")
        self.n_obs_steps = int(n_obs_steps)
        self.n_patches = int(n_patches)
        self.token_dim = int(token_dim)
        self.state_dim = int(state_dim)
        cond_dim = self.token_dim + self.state_dim     # 'stack': [state | patch]

        # ---- TransformerForDiffusion.__init__ (:150-:229), time_as_cond and
        # obs_as_cond both True, n_cond_layers == 0 ----
        T = horizon
        T_cond = 1 + self.n_obs_steps * self.n_patches

        # input embedding stem
        self.input_emb = nn.Linear(input_dim, n_emb)
        self.pos_emb = nn.Parameter(torch.zeros(1, T, n_emb))
        self.drop = nn.Dropout(p_drop_emb)

        # cond encoder
        self.time_emb = SinusoidalPosEmb(n_emb)
        self.cond_obs_emb = nn.Linear(cond_dim, n_emb)
        self.cond_pos_emb = nn.Parameter(torch.zeros(1, T_cond, n_emb))
        self.encoder = nn.Sequential(
            nn.Linear(n_emb, 4 * n_emb), nn.Mish(), nn.Linear(4 * n_emb, n_emb))
        # decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=n_emb, nhead=n_head, dim_feedforward=4 * n_emb,
            dropout=p_drop_attn, activation="gelu", batch_first=True,
            norm_first=True)   # important for stability
        self.decoder = nn.TransformerDecoder(
            decoder_layer=decoder_layer, num_layers=n_layer)

        # ---- attention masks (:232-:282), causal_attn == True ----
        sz = T
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = (mask.float()
                .masked_fill(mask == 0, float("-inf"))
                .masked_fill(mask == 1, float(0.0)))
        self.register_buffer("mask", mask)
        # patch-aware memory mask: S = 1 (time) + n_obs_steps * n_patches
        S_patches = self.n_obs_steps * self.n_patches
        S = 1 + S_patches
        patch_block = generate_mask_matrix(
            self.n_patches, self.n_obs_steps).squeeze(0).squeeze(0)
        assert patch_block.shape == (S_patches, S_patches), "patch_block shape mismatch"
        patch_block = patch_block.bool()
        mem_bool = torch.zeros((T, S), dtype=torch.bool)
        mem_bool[:, 0] = True   # every decoder position sees the time token
        for t_idx in range(T):
            obs_step = min(t_idx, self.n_obs_steps - 1)
            rows_to_use = (obs_step + 1) * self.n_patches
            rows = patch_block[:rows_to_use, :]
            allowed_cols = rows.any(dim=0)
            mem_bool[t_idx, 1:] = allowed_cols
        mem_mask = (mem_bool.float()
                    .masked_fill(~mem_bool, float("-inf"))
                    .masked_fill(mem_bool, float(0.0)))
        self.register_buffer("memory_mask", mem_mask)

        # decoder head
        self.ln_f = nn.LayerNorm(n_emb)
        self.head = nn.Linear(n_emb, output_dim)

        # constants
        self.visual_cross_attention_sdpa_backend = VISUAL_CROSS_ATTENTION_SDPA_BACKEND
        self.T = T
        self.T_cond = T_cond
        self.horizon = horizon
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)
        self.n_emb = int(n_emb)

        # init (:297-:338)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        ignore_types = (
            nn.Dropout,
            SinusoidalPosEmb,
            nn.TransformerEncoderLayer,
            nn.TransformerDecoderLayer,
            nn.TransformerEncoder,
            nn.TransformerDecoder,
            nn.ModuleList,
            nn.Mish,
            nn.Sequential,
        )
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.MultiheadAttention):
            weight_names = [
                "in_proj_weight",
                "q_proj_weight",
                "k_proj_weight",
                "v_proj_weight",
            ]
            for name in weight_names:
                weight = getattr(module, name)
                if weight is not None:
                    torch.nn.init.normal_(weight, mean=0.0, std=0.02)

            bias_names = ["in_proj_bias", "bias_k", "bias_v"]
            for name in bias_names:
                bias = getattr(module, name)
                if bias is not None:
                    torch.nn.init.zeros_(bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
        elif isinstance(module, PatchPolicyTransformer):
            torch.nn.init.normal_(module.pos_emb, mean=0.0, std=0.02)
            torch.nn.init.normal_(module.cond_pos_emb, mean=0.0, std=0.02)
        elif isinstance(module, ignore_types):
            # no param
            pass
        else:
            raise RuntimeError("Unaccounted module {}".format(module))

    def stack_cond(self, global_cond: torch.Tensor,
                   vis_tokens: torch.Tensor) -> torch.Tensor:
        """DiffusionPolicy._update 'stack' (:804-:809): the vector input is
        concatenated to EVERY patch token along the feature dim, then the
        windows are flattened 'b t p d -> b (t p) d'."""
        B = vis_tokens.shape[0]
        To, P = self.n_obs_steps, self.n_patches
        if vis_tokens.shape[1] != To * P or vis_tokens.shape[2] != self.token_dim:
            raise ValueError(
                f"expected vis_tokens (B, {To * P}, {self.token_dim}), "
                f"got {tuple(vis_tokens.shape)}")
        if global_cond is None or global_cond.shape[-1] != To * self.state_dim:
            raise ValueError(
                f"expected global_cond (B, {To * self.state_dim}) = the state per "
                f"observation step, got "
                f"{None if global_cond is None else tuple(global_cond.shape)}")
        obs_seq = vis_tokens.reshape(B, To, P, self.token_dim)
        goal_seq = global_cond.reshape(B, To, 1, self.state_dim).expand(
            -1, -1, P, -1)
        cond = torch.cat([goal_seq, obs_seq], dim=-1)          # (B, To, P, D)
        return cond.reshape(B, To * P, self.token_dim + self.state_dim)

    def forward(self, sample: torch.Tensor,
                timestep: Union[torch.Tensor, float, int],
                global_cond: Optional[torch.Tensor] = None,
                vis_tokens: Optional[torch.Tensor] = None, **kwargs):
        """
        sample: (B,T,input_dim)
        timestep: (B,) or int, diffusion step
        global_cond: (B, n_obs_steps*state_dim)   the vector input (state)
        vis_tokens: (B, n_obs_steps*n_patches, token_dim)
        output: (B,T,output_dim)
        """
        if kwargs:
            raise TypeError(
                f"PatchPolicyTransformer takes no extra trunk kwargs, got {sorted(kwargs)}")
        cond = self.stack_cond(global_cond, vis_tokens)
        # ---- TransformerForDiffusion.forward (:420-:492) ----
        # 1. time
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor(
                [timesteps], dtype=torch.long, device=sample.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)
        timesteps = timesteps.expand(sample.shape[0])
        time_emb = self.time_emb(timesteps).unsqueeze(1)
        # (B,1,n_emb)

        # process input
        input_emb = self.input_emb(sample)

        # Preserve the reference's dtype promotion when concatenating the
        # float32 timestep token and observation tokens under autocast.
        cond_embeddings = time_emb
        cond_obs_emb = self.cond_obs_emb(cond)
        # (B,To,n_emb)
        cond_embeddings = torch.cat([cond_embeddings, cond_obs_emb], dim=1)
        tc = cond_embeddings.shape[1]
        position_embeddings = self.cond_pos_emb[:, :tc, :]
        x = self.drop(cond_embeddings + position_embeddings)
        x = self.encoder(x)
        memory = x
        # (B,T_cond,n_emb)

        # decoder
        token_embeddings = input_emb
        t = token_embeddings.shape[1]
        position_embeddings = self.pos_emb[:, :t, :]
        x = self.drop(token_embeddings + position_embeddings)
        # (B,T,n_emb)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            x = self.decoder(
                tgt=x, memory=memory, tgt_mask=self.mask[:t, :t],
                memory_mask=self.memory_mask[:t])
        # (B,T,n_emb)

        # head
        x = self.ln_f(x)
        x = self.head(x)
        # (B,T,n_out)
        return x
