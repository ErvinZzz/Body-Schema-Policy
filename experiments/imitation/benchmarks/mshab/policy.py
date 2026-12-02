"""Fetch diffusion policies for Table 2.

Both heads use frozen DINOv2 features, proprioception, and a CLIP text
embedding. The kinematic head tags patch tokens with the camera links and
uses the state and language to modulate the joint and global tokens. The
U-Net baseline pools each view's tokens before conditioning its denoiser."""

import torch.nn as nn

from backbones.bsp.denoiser import TREES
from backbones.bsp.schema import BSP_BACKBONE, canonical_backbone

from .camera_policy import CameraConditionedDenoiser, CameraDiffusionPolicy


FETCH_JOINT_PARENT = [0, 1, 2,                    # base forward, base yaw, torso lift (serial)
                      3, 4,                       # head pan off the torso link (3), head tilt off the head-pan link (4)
                      3, 6, 7, 8, 9, 10, 11,      # arm: shoulder pan off the torso link (3) .. wrist roll
                      12]                         # gripper off the wrist-roll (gripper) link (12)
FETCH_LINK_PARENT = [-1] + list(range(13))
FETCH_JOINT_TO_ACTION = [11, 12, 10, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7]
TREES.setdefault('fetch', (FETCH_JOINT_PARENT, FETCH_LINK_PARENT, FETCH_JOINT_TO_ACTION, []))
assert TREES['fetch'][0] == FETCH_JOINT_PARENT
CAMS = ('fetch_head', 'fetch_hand')
HEAD_LINK, HAND_LINK = 5, 12
MOUNT_LINKS = (HEAD_LINK, HAND_LINK)
STATE_DIM, ACT_DIM = 24, 13


class FetchPolicy(CameraDiffusionPolicy):
    """BSP or Rodrigues denoising with two cameras on the Fetch tree."""

    def __init__(self, operator=BSP_BACKBONE, film=True, arch=None, act_dim=ACT_DIM,
                 state_dim=STATE_DIM, lang_dim=768, pred_horizon=16, act_horizon=12, num_diffusion_iters=100,
                 visual_feature_dim=512, diffusion_step_embed_dim=256, crop_scale=0.95, img_aug=True):
        super().__init__(act_dim, pred_horizon, act_horizon, num_diffusion_iters,
                         visual_feature_dim, crop_scale, img_aug)
        arch = dict(arch or {})
        # Run configurations written before the release name the Rodrigues
        # readout's linear direct head explicitly.
        if arch.pop('mlp_direct', 'linear') != 'linear':
            raise ValueError("the Rodrigues readout uses a linear direct head")
        self.vision = 'tokens'
        kd = dict(act_dim=act_dim, pred_horizon=pred_horizon, global_cond_dim=state_dim + lang_dim, operator=operator,
                  diffusion_step_embed_dim=diffusion_step_embed_dim, num_layers=8, link_channels=16, joint_channels=8,
                  rank=6, attention_every=4, head='temporal', tree='fetch', vis_token_dim=visual_feature_dim,
                  vis_tokens_n=256)
        kd.update(arch)
        assert kd['tree'] == 'fetch'
        self.noise_pred_net = CameraConditionedDenoiser(
            n_views=len(CAMS), mount_links=MOUNT_LINKS, film=film, **kd,
        )


class _UNetDenoiser(nn.Module):
    """ConditionalUnet1D behind the policy's denoiser call (vis_tokens unused: the pooled path has none)."""
    def __init__(self, **kw):
        super().__init__()
        from backbones.baselines.diffusion_policy.unet import ConditionalUnet1D
        self.net = ConditionalUnet1D(**kw)

    def forward(self, sample, timestep, global_cond, vis_tokens=None):
        assert vis_tokens is None
        return self.net(sample, timestep, global_cond=global_cond)


class FetchUNetPolicy(CameraDiffusionPolicy):
    def __init__(self, arch=None, act_dim=ACT_DIM, state_dim=STATE_DIM, lang_dim=768, pred_horizon=16, act_horizon=12,
                 num_diffusion_iters=100, visual_feature_dim=512, diffusion_step_embed_dim=256, crop_scale=0.95,
                 img_aug=True):
        super().__init__(act_dim, pred_horizon, act_horizon, num_diffusion_iters,
                         visual_feature_dim, crop_scale, img_aug)
        arch = dict(arch or {})
        self.vision = 'pooled'
        self.noise_pred_net = _UNetDenoiser(input_dim=act_dim,
                                            global_cond_dim=state_dim + lang_dim + len(CAMS) * visual_feature_dim,
                                            diffusion_step_embed_dim=diffusion_step_embed_dim,
                                            down_dims=list(arch.pop('down_dims', (112, 224, 448))), n_groups=8)
        assert not arch, arch


def build_from_cfg(cfg):
    if cfg['operator'] == 'unet':
        return FetchUNetPolicy(arch=cfg.get('arch'), pred_horizon=cfg['pred_horizon'], act_horizon=cfg['act_horizon'])
    operator = canonical_backbone(cfg['operator'])
    if cfg.get('mount', 'link') != 'link':
        raise ValueError(f"cameras are tagged by their mount link, got mount={cfg['mount']!r}")
    return FetchPolicy(
        operator=operator, film=cfg['film'], arch=cfg.get('arch'),
        pred_horizon=cfg['pred_horizon'], act_horizon=cfg['act_horizon'],
    )
