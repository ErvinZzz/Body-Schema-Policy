"""Visuomotor diffusion policy for SIMPLE's Unitree G1 tasks.

This module encodes the head-camera image, builds the observation condition,
and runs DDPM training and sampling. BSP uses DINOv2 patch tokens and a
latent body schema. The same wrapper supports the U-Net, Rodrigues Network,
and Patch Policy backbones.
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from experiments.imitation.policy.diffusion import make_ddpm

from backbones.baselines.diffusion_policy.unet import ConditionalUnet1D
from backbones.bsp.denoiser import BodySchemaDenoiser
from backbones.bsp.schema import BSP_BACKBONE, canonical_backbone
from backbones.common.vision import DinoV2TokenEncoder, ENCODER_TUNING_MODES

BACKBONES = ('unet', BSP_BACKBONE, 'rodrigues', 'patchpolicy')
VIS_TOKEN_SOURCES = {'layer4': 49, 'dinov2': 256}      # source -> tokens per image
# BSP denoiser used in the paper (Section 4): 8 blocks, C = 16, C_J = 8, R = 6,
# body self-attention and the visual read after every fourth block.
BSP_ARCHITECTURE = dict(num_layers=8, link_channels=16, joint_channels=8, rank=6,
                        attention_every=4, head='temporal')
# Size arguments that callers may override, for example to build small test models.
ARCHITECTURE_KEYS = ('num_layers', 'link_channels', 'joint_channels', 'global_token_dim',
                     'attention_dim', 'num_heads', 'rank', 'attention_every', 'dec_hidden',
                     'dec_blocks', 'dec_kernel', 'feat_dim', 'n_groups')


def _bn_to_gn(module: nn.Module, channels_per_group: int = 16) -> nn.Module:
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            c = child.num_features
            setattr(module, name, nn.GroupNorm(max(1, c // channels_per_group), c))
        else:
            _bn_to_gn(child, channels_per_group)
    return module


class ResNet18Encoder(nn.Module):
    """ResNet-18 with GroupNorm, as in the Psi0 Diffusion Policy baseline.

    ``forward`` returns the pooled feature (B, out_dim); ``forward_tokens``
    returns the 7x7 layer-4 grid as 49 tokens. The encoder is randomly
    initialized and trained end to end."""
    def __init__(self, out_dim: int = 512, pretrained: bool = False, groupnorm: bool = True):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        net.fc = nn.Identity()
        if groupnorm:
            net = _bn_to_gn(net)
        self.net = net
        self.out_dim = out_dim
        self.raw_token_dim = 512          # layer4 channels (pre-projection)
        self.proj = nn.Identity() if out_dim == 512 else nn.Linear(512, out_dim)

    def forward(self, img):
        return self.proj(self.net(img))

    def forward_tokens(self, img):
        n = self.net
        x = n.conv1(img); x = n.bn1(x); x = n.relu(x); x = n.maxpool(x)
        x = n.layer1(x); x = n.layer2(x); x = n.layer3(x); x = n.layer4(x)
        return self.proj(x.flatten(2).transpose(1, 2))                 # (B, 49, out_dim)


KIN_PRESET_OVERRIDE_KEYS = ('link_channels', 'joint_channels', 'global_token_dim',
                            'attention_dim', 'num_layers')


def validate_kin_preset_overrides(backbone, kin_preset, kin_preset_overrides):
    """Validate width overrides of the Rodrigues preset (the matched-width baselines).

    Only listed dimensions and positive integers are accepted. The returned
    dictionary has a stable key order for checkpoint metadata."""
    if not kin_preset_overrides:
        return None
    if backbone != 'rodrigues':
        raise ValueError("kin_preset_overrides require backbone='rodrigues'")
    if kin_preset != 'official_l6':
        raise ValueError("kin_preset_overrides require kin_preset='official_l6'")
    bad = sorted(set(kin_preset_overrides) - set(KIN_PRESET_OVERRIDE_KEYS))
    if bad:
        raise ValueError(
            f"kin_preset_overrides accept only {KIN_PRESET_OVERRIDE_KEYS}, got {bad}")
    for key, value in kin_preset_overrides.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(
                f"kin_preset_overrides[{key!r}] must be a positive int, got {value!r}")
    return {key: int(value) for key, value in sorted(kin_preset_overrides.items())}


class G1VisuomotorPolicy(nn.Module):
    """Image + proprioception diffusion policy for the 36-D G1 action.

    Args:
      backbone: 'bsp', 'rodrigues', 'unet' or 'patchpolicy'.
      vis_tokens: pass patch tokens to the denoiser (BSP's visual read, the U-Net's
        cross-attention, Patch Policy's decoder). Otherwise the pooled image
        feature is concatenated to the proprioceptive condition.
      vis_token_src: 'dinov2' (DINOv2-S/14, 256 tokens) or 'layer4' (ResNet-18, 49 tokens).
      encoder_tuning: 'none' keeps DINOv2 frozen; 'full' trains it.
      kin_preset: 'official_l6' builds the Rodrigues Network baseline;
        ``kin_preset_overrides`` changes its widths.
      kin_kwargs: optional overrides of the body-schema denoiser size (``ARCHITECTURE_KEYS``).
    """

    def __init__(self, backbone='unet', obs_horizon=1, pred_horizon=16, act_horizon=6,
                 act_dim=36, state_dim=36, visual_feature_dim=512, diffusion_step_embed_dim=256,
                 down_dims=(256, 512, 1024), n_groups=8, num_diffusion_iters=100,
                 img_aug=True, kin_kwargs: Optional[dict] = None, device=None,
                 encoder_pretrained: bool = False,
                 vis_tokens: bool = False, vis_token_src: str = 'layer4',
                 kin_preset: Optional[str] = None,
                 kin_preset_overrides: Optional[dict] = None,
                 dino_pretrained: bool = True,
                 dino_model: str = 'dinov2_vits14',
                 encoder_tuning: str = 'none',
                 patchpolicy_kwargs: Optional[dict] = None,
                 patchpolicy_raw_tokens: bool = False):
        super().__init__()
        backbone = canonical_backbone(backbone)
        if backbone not in BACKBONES:
            raise ValueError(f"backbone must be one of {BACKBONES}, got {backbone!r}")
        if vis_token_src not in VIS_TOKEN_SOURCES:
            raise ValueError(
                f"vis_token_src must be one of {tuple(VIS_TOKEN_SOURCES)}, got {vis_token_src!r}")
        if encoder_tuning not in ENCODER_TUNING_MODES:
            raise ValueError(
                f"encoder_tuning must be one of {ENCODER_TUNING_MODES}, got {encoder_tuning!r}")
        self.backbone = backbone
        self.kin_preset_overrides = validate_kin_preset_overrides(
            backbone, kin_preset, kin_preset_overrides)
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.act_horizon = act_horizon
        self.act_dim = act_dim
        self.state_dim = int(state_dim)
        self.num_diffusion_iters = num_diffusion_iters
        self.vis_token_src = vis_token_src
        self.vis_tokens = bool(vis_tokens)
        if self.vis_tokens and obs_horizon != 1:
            raise ValueError("the visual-token interface uses one observation frame")

        # Patch Policy's reference head reads the 384-D DINOv2 tokens directly.
        self.patchpolicy_raw_tokens = bool(patchpolicy_raw_tokens)
        if self.patchpolicy_raw_tokens and backbone != 'patchpolicy':
            raise ValueError(
                "patchpolicy_raw_tokens is only meaningful with backbone='patchpolicy'")
        if self.patchpolicy_raw_tokens and vis_token_src != 'dinov2':
            raise ValueError("patchpolicy_raw_tokens requires vis_token_src='dinov2'")
        if vis_token_src == 'dinov2':
            self.visual_encoder = DinoV2TokenEncoder(
                out_dim=(None if self.patchpolicy_raw_tokens else visual_feature_dim),
                pretrained=dino_pretrained, model_name=dino_model, tuning=encoder_tuning)
        else:
            if encoder_tuning != 'none':
                raise ValueError(
                    "encoder_tuning applies to DINOv2; the ResNet-18 encoder always trains")
            self.visual_encoder = ResNet18Encoder(out_dim=visual_feature_dim,
                                                  pretrained=encoder_pretrained)
        self.img_aug = bool(img_aug)
        from torchvision.transforms import v2 as T
        # Psi0 color jitter: brightness 0.2, contrast and saturation [0.8, 1.2], hue 0.05.
        self._jitter = T.ColorJitter(brightness=0.2, contrast=(0.8, 1.2), saturation=(0.8, 1.2), hue=0.05)
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        # With visual tokens the condition is proprioception only; otherwise it is
        # [pooled image | state] per observation step.
        global_cond_dim = obs_horizon * ((0 if self.vis_tokens else visual_feature_dim) + state_dim)
        n_tokens = VIS_TOKEN_SOURCES[vis_token_src]

        if backbone != 'patchpolicy' and patchpolicy_kwargs:
            raise ValueError("patchpolicy_kwargs is only meaningful with backbone='patchpolicy'")
        if backbone not in (BSP_BACKBONE, 'rodrigues') and (kin_preset or kin_kwargs):
            raise ValueError(f"backbone {backbone!r} takes no body-schema preset or size")
        if backbone == 'unet':
            if self.vis_tokens:
                # U-Net with cross-attention from temporal positions to the patch tokens.
                from backbones.baselines.diffusion_policy.unet import ConditionalUnet1DXAttn
                self.noise_pred_net = ConditionalUnet1DXAttn(
                    input_dim=act_dim, global_cond_dim=global_cond_dim,
                    diffusion_step_embed_dim=diffusion_step_embed_dim,
                    down_dims=list(down_dims), n_groups=n_groups,
                    vis_token_dim=visual_feature_dim, vis_tokens_n=n_tokens)
            else:
                self.noise_pred_net = ConditionalUnet1D(
                    input_dim=act_dim, global_cond_dim=global_cond_dim,
                    diffusion_step_embed_dim=diffusion_step_embed_dim,
                    down_dims=list(down_dims), n_groups=n_groups)
        elif backbone in (BSP_BACKBONE, 'rodrigues'):
            kw = dict(BSP_ARCHITECTURE, tree='g1',
                      vis_token_dim=(visual_feature_dim if self.vis_tokens else 0),
                      vis_tokens_n=n_tokens)
            bad = sorted(set(kin_kwargs or {}) - set(ARCHITECTURE_KEYS))
            if bad:
                raise ValueError(f"kin_kwargs accept only {ARCHITECTURE_KEYS}, got {bad}")
            kw.update(kin_kwargs or {})
            if kin_preset == 'official_l6':
                if backbone != 'rodrigues':
                    raise ValueError("kin_preset='official_l6' is the Rodrigues Network baseline")
                from backbones.baselines.rodrigues.denoising import RODRIGUES_PRESET
                preset = dict(RODRIGUES_PRESET)
                diffusion_step_embed_dim = preset.pop('diffusion_step_embed_dim')
                kw.update(preset)
            elif kin_preset:
                raise ValueError(f"unknown kin_preset {kin_preset!r}")
            if self.kin_preset_overrides:
                kw.update(self.kin_preset_overrides)
            self.noise_pred_net = BodySchemaDenoiser(
                act_dim=act_dim, pred_horizon=pred_horizon, global_cond_dim=global_cond_dim,
                operator=backbone, diffusion_step_embed_dim=diffusion_step_embed_dim, **kw)
        else:
            if not self.vis_tokens:
                raise ValueError("backbone 'patchpolicy' reads patch tokens: pass vis_tokens=True")
            from backbones.baselines.patch_policy.model import PatchPolicyTransformer
            self.patchpolicy_kwargs = dict(patchpolicy_kwargs or {})
            self.noise_pred_net = PatchPolicyTransformer(
                input_dim=act_dim, output_dim=act_dim, horizon=pred_horizon,
                n_obs_steps=obs_horizon,
                token_dim=(self.visual_encoder.raw_token_dim
                           if self.patchpolicy_raw_tokens else visual_feature_dim),
                state_dim=state_dim, n_patches=n_tokens, **self.patchpolicy_kwargs)

        self.noise_scheduler = make_ddpm(num_diffusion_iters)
        if device is not None:
            self.to(device)

    def _preprocess(self, img, generator=None, apply_augmentation=None):
        """Psi0 preprocessing: nearest resize to 256x480, center 224 crop, color jitter.

        Jitter parameters are drawn independently for every sample. With a
        ``generator``, every draw comes from it and the global RNG is untouched.
        """
        from torchvision.transforms.v2 import functional as TF
        if img.amax() > 1.5:
            img = img / 255.0
        img = F.interpolate(img, size=(256, 480), mode="nearest")
        img = TF.center_crop(img, [224, 224])
        if apply_augmentation is None:
            apply_augmentation = self.img_aug and self.training
        return self._jitter_and_normalize(img, generator, apply_augmentation)

    def _jitter_and_normalize(self, img, generator, apply_augmentation):
        if apply_augmentation:
            if generator is None:
                img = torch.stack([self._jitter(im) for im in img])
            else:
                # torchvision's ColorJitter samples from the global CPU generator.
                # Seed it per sample from the caller's generator inside fork_rng so
                # the global stream is left as it was.
                seeds = torch.randint(
                    0, (1 << 63) - 1, (len(img),), generator=generator,
                    device=generator.device).cpu().tolist()
                jittered = []
                for im, seed in zip(img, seeds):
                    with torch.random.fork_rng(devices=[]):
                        torch.random.default_generator.manual_seed(int(seed))
                        jittered.append(self._jitter(im))
                img = torch.stack(jittered)
        return (img - self.imagenet_mean) / self.imagenet_std

    def encode_obs(self, obs, generator=None, apply_augmentation=None):
        """Return (condition, visual tokens or None)."""
        image = obs["image"].float()                    # (B, oh, 3, H, W)
        state = obs["state"].float()                    # (B, oh, state_dim), normalized
        B, oh = image.shape[:2]
        pixels = self._preprocess(image.flatten(0, 1), generator=generator,
                                  apply_augmentation=apply_augmentation)
        if self.vis_tokens:
            return state.flatten(start_dim=1), self.visual_encoder.forward_tokens(pixels)
        img_feat = self.visual_encoder(pixels).reshape(B, oh, -1)
        return torch.cat([img_feat, state], dim=-1).flatten(start_dim=1), None

    def compute_loss(self, obs, action_seq, generator=None, *,
                     augmentation_generator=None, diffusion_generator=None,
                     apply_augmentation=None):
        """Epsilon-prediction loss.

        ``generator`` drives both image augmentation and the diffusion draws. The
        trainer passes separate generators instead, so enabling augmentation
        cannot change the sampled noise and timesteps of a minibatch.
        """
        if generator is not None and (
                augmentation_generator is not None or diffusion_generator is not None):
            raise ValueError(
                "pass either generator or separate augmentation/diffusion generators")
        aug_generator = augmentation_generator if augmentation_generator is not None \
            else generator
        diff_generator = diffusion_generator if diffusion_generator is not None \
            else generator
        B = action_seq.shape[0]
        cond, vtok = self.encode_obs(
            obs, generator=aug_generator, apply_augmentation=apply_augmentation)
        if diff_generator is None:
            noise = torch.randn_like(action_seq)
            t = torch.randint(
                0, self.num_diffusion_iters, (B,), device=action_seq.device).long()
        else:
            noise = torch.randn(
                action_seq.shape, dtype=action_seq.dtype, device=action_seq.device,
                generator=diff_generator)
            t = torch.randint(
                0, self.num_diffusion_iters, (B,), device=action_seq.device,
                generator=diff_generator).long()
        noisy = self.noise_scheduler.add_noise(action_seq, noise, t)
        kw = {} if vtok is None else {"vis_tokens": vtok}
        pred = self.noise_pred_net(noisy, t, global_cond=cond, **kw)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def get_action(self, obs, generator=None):
        """Sample a normalized action chunk and return its first ``act_horizon`` steps."""
        B = obs["state"].shape[0]; dev = obs["state"].device
        fast_path = getattr(self, "_serve_fast_path", None)
        if fast_path is not None:
            fast_path.validate_request(self, obs)
        cond, vtok = self.encode_obs(obs, generator=generator)
        denoiser = self.noise_pred_net
        if fast_path is not None:
            fast_path.prepare(vtok)
            denoiser = fast_path.forward
        kw = {} if vtok is None else {"vis_tokens": vtok}
        self.noise_scheduler.set_timesteps(self.num_diffusion_iters)
        if generator is None:
            x = torch.randn(B, self.pred_horizon, self.act_dim, device=dev)
        else:
            x = torch.randn(B, self.pred_horizon, self.act_dim, device=dev, generator=generator)
        for t in self.noise_scheduler.timesteps:
            out = denoiser(x, t.to(dev), global_cond=cond, **kw)
            if generator is None:
                x = self.noise_scheduler.step(out, t, x).prev_sample
            else:
                x = self.noise_scheduler.step(out, t, x, generator=generator).prev_sample
        # SIMPLE action chunks start at the current step.
        return x[:, :self.act_horizon]
