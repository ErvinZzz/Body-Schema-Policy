"""FiLM-conditioned temporal U-Net and residual blocks.

Adapted from the Diffusion Policy notebook implementation. The U-Net serves
as a baseline, and BSP reuses its temporal residual blocks in the shared
per-coordinate decoder.
"""

from typing import Union

import torch
import torch.nn as nn
import math
from torch.nn.attention import SDPBackend, sdpa_kernel

from backbones.common.temporal_blocks import ConditionalResidualBlock1D, Conv1dBlock


VISUAL_CROSS_ATTENTION_SDPA_BACKEND = "math"

class SinusoidalPosEmb(nn.Module):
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


class Downsample1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)

class Upsample1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.ConvTranspose1d(dim, dim, 4, 2, 1)

    def forward(self, x):
        return self.conv(x)

class ConditionalUnet1D(nn.Module):
    def __init__(self,
        input_dim,
        global_cond_dim,
        diffusion_step_embed_dim=256,
        down_dims=[256,512,1024],
        kernel_size=5,
        n_groups=8
        ):
        """
        input_dim: Dim of actions.
        global_cond_dim: Dim of global conditioning applied with FiLM
          in addition to diffusion step embedding. This is usually obs_horizon * obs_dim
        diffusion_step_embed_dim: Size of positional encoding for diffusion iteration k
        down_dims: Channel size for each UNet level.
          The length of this array determines numebr of levels.
        kernel_size: Conv kernel size
        n_groups: Number of groups for GroupNorm
        """

        super().__init__()
        all_dims = [input_dim] + list(down_dims)
        start_dim = down_dims[0]

        dsed = diffusion_step_embed_dim
        diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed),
            nn.Linear(dsed, dsed * 4),
            nn.Mish(),
            nn.Linear(dsed * 4, dsed),
        )
        cond_dim = dsed + global_cond_dim

        in_out = list(zip(all_dims[:-1], all_dims[1:]))
        mid_dim = all_dims[-1]
        self.mid_modules = nn.ModuleList([
            ConditionalResidualBlock1D(
                mid_dim, mid_dim, cond_dim=cond_dim,
                kernel_size=kernel_size, n_groups=n_groups
            ),
            ConditionalResidualBlock1D(
                mid_dim, mid_dim, cond_dim=cond_dim,
                kernel_size=kernel_size, n_groups=n_groups
            ),
        ])

        down_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (len(in_out) - 1)
            down_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(
                    dim_in, dim_out, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups),
                ConditionalResidualBlock1D(
                    dim_out, dim_out, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups),
                Downsample1d(dim_out) if not is_last else nn.Identity()
            ]))

        up_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = ind >= (len(in_out) - 1)
            up_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(
                    dim_out*2, dim_in, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups),
                ConditionalResidualBlock1D(
                    dim_in, dim_in, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups),
                Upsample1d(dim_in) if not is_last else nn.Identity()
            ]))

        final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, kernel_size=kernel_size),
            nn.Conv1d(start_dim, input_dim, 1),
        )

        self.diffusion_step_encoder = diffusion_step_encoder
        self.up_modules = up_modules
        self.down_modules = down_modules
        self.final_conv = final_conv

        n_params = sum(p.numel() for p in self.parameters())
        print(f"number of parameters: {n_params / 1e6:.2f}M")

    def forward(self,
            sample: torch.Tensor,
            timestep: Union[torch.Tensor, float, int],
            global_cond=None):
        """
        x: (B,T,input_dim)
        timestep: (B,) or int, diffusion step
        global_cond: (B,global_cond_dim)
        output: (B,T,input_dim)
        """
        # (B,T,C)
        sample = sample.moveaxis(-1,-2)
        # (B,C,T)

        # 1. time
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps = timesteps.expand(sample.shape[0])

        global_feature = self.diffusion_step_encoder(timesteps)

        if global_cond is not None:
            global_feature = torch.cat([
                global_feature, global_cond
            ], axis=-1)

        x = sample
        h = []
        for idx, (resnet, resnet2, downsample) in enumerate(self.down_modules):
            x = resnet(x, global_feature)
            x = resnet2(x, global_feature)
            h.append(x)
            x = downsample(x)

        for mid_module in self.mid_modules:
            x = mid_module(x, global_feature)

        for idx, (resnet, resnet2, upsample) in enumerate(self.up_modules):
            x = torch.cat((x, h.pop()), dim=1)
            x = resnet(x, global_feature)
            x = resnet2(x, global_feature)
            x = upsample(x)

        x = self.final_conv(x)

        # (B,C,T)
        x = x.moveaxis(-1,-2)
        # (B,T,C)
        return x

class ConditionalUnet1DXAttn(ConditionalUnet1D):
    """ConditionalUnet1D with cross-attention from temporal positions to patch tokens.

    The U-Net baseline with BSP's visual-token interface. It uses the same
    learned token embedding, shared key/value projection with LayerNorm, and
    MultiheadAttention(256, 8) with a residual output projection as BSP. Only
    the queries differ: each temporal position of the convolutional trunk
    queries the visual tokens. The pooled image feature is not part of
    ``global_cond``, so vision enters only through attention.

    Attention runs after each down level, after the mid blocks and after each
    up level (6 sites for down_dims=[256, 512, 1024]).
    """
    def __init__(self, *args, vis_token_dim=512, vis_tokens_n=245,
                 attention_dim=256, num_heads=8, down_dims=[256, 512, 1024], **kwargs):
        super().__init__(*args, down_dims=down_dims, **kwargs)
        # Bind the visual attention path to math SDPA.  PyTorch's automatic CUDA
        # backend can select a memory-efficient backward with nondeterministic
        # reductions.
        self.visual_cross_attention_sdpa_backend = \
            VISUAL_CROSS_ATTENTION_SDPA_BACKEND
        self.vis_pe = nn.Parameter(torch.randn(1, vis_tokens_n, vis_token_dim) * 0.02)
        self.vis_kv = nn.Linear(vis_token_dim, attention_dim)
        self.vis_ln = nn.LayerNorm(attention_dim)
        site_dims = list(down_dims) + [down_dims[-1]] + list(reversed(down_dims[:-1]))
        self.vis_q = nn.ModuleList([nn.Linear(c, attention_dim) for c in site_dims])
        self.vis_out = nn.ModuleList([nn.Linear(attention_dim, c) for c in site_dims])
        self.vis_xattn = nn.ModuleList([
            nn.MultiheadAttention(attention_dim, num_heads, dropout=0.0, batch_first=True)
            for _ in site_dims])
        n_new = sum(p.numel() for m in [self.vis_kv, self.vis_q, self.vis_out, self.vis_xattn]
                    for p in m.parameters()) + self.vis_pe.numel()
        print(f"xattn adds {n_new / 1e6:.2f}M params at {len(site_dims)} sites")

    def _consult(self, x, kv, si):
        # x: (B,C,T) trunk features; queries = temporal positions
        q = self.vis_q[si](x.moveaxis(-1, -2))                  # (B,T,attn)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            att, _ = self.vis_xattn[si](q, kv, kv, need_weights=False)
        return x + self.vis_out[si](att).moveaxis(-1, -2)

    def forward(self, sample, timestep, global_cond=None, vis_tokens=None):
        assert vis_tokens is not None, "ConditionalUnet1DXAttn requires vis_tokens"
        sample = sample.moveaxis(-1, -2)
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)
        timesteps = timesteps.expand(sample.shape[0])
        global_feature = self.diffusion_step_encoder(timesteps)
        if global_cond is not None:
            global_feature = torch.cat([global_feature, global_cond], axis=-1)

        kv = self.vis_ln(self.vis_kv(vis_tokens + self.vis_pe))  # (B,N,attn)
        si = 0
        x = sample
        h = []
        for resnet, resnet2, downsample in self.down_modules:
            x = resnet(x, global_feature)
            x = resnet2(x, global_feature)
            x = self._consult(x, kv, si); si += 1
            h.append(x)
            x = downsample(x)
        for mid_module in self.mid_modules:
            x = mid_module(x, global_feature)
        x = self._consult(x, kv, si); si += 1
        for resnet, resnet2, upsample in self.up_modules:
            x = torch.cat((x, h.pop()), dim=1)
            x = resnet(x, global_feature)
            x = resnet2(x, global_feature)
            x = self._consult(x, kv, si); si += 1
            x = upsample(x)
        return self.final_conv(x).moveaxis(-1, -2)
