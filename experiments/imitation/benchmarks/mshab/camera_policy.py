"""Camera-link tags, language modulation, and diffusion for the Fetch adapter."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import v2 as transforms

from backbones.bsp.denoiser import BodySchemaDenoiser, deterministic_visual_cross_attention
from experiments.imitation.policy.diffusion import make_ddpm
from backbones.common.vision import DinoV2TokenEncoder


class CameraConditionedDenoiser(BodySchemaDenoiser):
    """Body-schema denoiser reading several cameras, each tagged with its mount link.

    ``lift_rank`` factorizes the link-token initialization. ``film`` modulates
    the joint and global tokens after every block from the state and language.
    """

    def __init__(self, n_views, mount_links, film=False, film_hidden=256,
                 lift_rank=0, **kw):
        super().__init__(**kw)
        self._gdim = self.global_embed.out_features
        if lift_rank:
            # Factorize the link lift without shifting subsequent initialization.
            gfd, n_out = self.link_embed.in_features, self.link_embed.out_features
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(4)
                self.link_embed = nn.Sequential(nn.Linear(gfd, lift_rank), nn.Linear(lift_rank, n_out))
        assert len(mount_links) == n_views
        self.n_views = int(n_views)
        self.register_buffer('mount_links', torch.tensor(mount_links, dtype=torch.long), persistent=False)
        assert self.vis_token_dim > 0, "camera tags require patch tokens"
        attn = self.vis_kv.out_features
        self.mount_proj = nn.ModuleList([nn.Linear(self.link_channels * 16, attn) for _ in range(n_views)])
        self.film = bool(film)
        if self.film:
            self._film_j = self.n_joints * self.joint_channels
            self._film_g = self._gdim
            n_out = len(self.blocks) * 2 * (self._film_j + self._film_g)
            self.film_net = nn.Sequential(
                nn.Linear(kw['global_cond_dim'], film_hidden),
                nn.Mish(),
                nn.Linear(film_hidden, n_out),
            )
            nn.init.zeros_(self.film_net[-1].weight)
            nn.init.zeros_(self.film_net[-1].bias)

    def _mount_tags(self, l):
        """(B, n_views, attn) tag per view from the current link features l (B, nL, C, 4, 4)."""
        lf = l[:, self.mount_links].flatten(2)
        return torch.stack([p(lf[:, v]) for v, p in enumerate(self.mount_proj)], dim=1)

    def _features(self, sample, timestep, global_cond, vis_tokens=None, visual_cache=None):
        if visual_cache is not None:
            raise ValueError("the camera-tagged denoiser has no cached visual path")
        B = sample.shape[0]
        te = self._step_embedding(timestep, B, sample.device)
        j, l, g = self._initial_schema(sample, te, global_cond)
        n = self.vis_pe.shape[1]
        if vis_tokens is None or vis_tokens.shape[1] != self.n_views * n:
            raise ValueError(f"expected {self.n_views} x {n} visual tokens per sample")
        kv = self.vis_ln(self.vis_kv(vis_tokens + self.vis_pe.repeat(1, self.n_views, 1)))   # (B, V*N, attn)
        if self.film:
            fp = self.film_net(global_cond[:, :self.film_net[0].in_features].float()).reshape(B, len(self.blocks), -1)
            nj = self._film_j
        site = 0
        for bi, blk in enumerate(self.blocks):
            j, l, g = blk(j, l, g)
            if self.film:
                gj, bj, gg, bg = torch.split(fp[:, bi], [nj, nj, self._film_g, self._film_g], dim=-1)
                j = j * (1 + gj.reshape(j.shape)) + bj.reshape(j.shape)
                g = g * (1 + gg) + bg
            if self._xattn_at[bi]:
                kv_site = kv + self._mount_tags(l).repeat_interleave(n, dim=1)
                j, g = self._visual_read(j, l, g, kv_site, self.vis_xattn[site],
                                         deterministic_visual_cross_attention)
                site += 1
        return self._joint_features(j, l), g, te


class CameraDiffusionPolicy(nn.Module):
    """Shared observation and diffusion code for the Fetch policy heads."""

    def __init__(self, act_dim, pred_horizon, act_horizon, num_diffusion_iters,
                 visual_feature_dim, crop_scale, img_aug):
        super().__init__()
        self.act_dim = act_dim
        self.pred_horizon = pred_horizon
        self.act_horizon = act_horizon
        self.num_diffusion_iters = num_diffusion_iters
        self.crop_scale = crop_scale
        self.img_aug = img_aug
        self.visual_encoder = DinoV2TokenEncoder(
            out_dim=visual_feature_dim, pretrained=True,
            model_name='dinov2_vits14', tuning='none',
        )
        self._jitter = transforms.ColorJitter(
            brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08,
        )
        self.register_buffer('imagenet_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('imagenet_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.noise_scheduler = make_ddpm(num_diffusion_iters)

    def _preprocess(self, img):
        """uint8 (M, H, W, 3) -> normalized (M, 3, 224, 224): GR00T VideoCrop(0.95) -> VideoResize(224, linear)
        -> VideoColorJitter (train only)."""
        img = img.permute(0, 3, 1, 2).float() / 255.0
        M, _, H, W = img.shape
        ch, cw = int(H * self.crop_scale), int(W * self.crop_scale)
        if self.training and self.img_aug:
            ys = torch.randint(0, H - ch + 1, (M,)).tolist()
            xs = torch.randint(0, W - cw + 1, (M,)).tolist()
            img = torch.stack([im[:, y:y + ch, x:x + cw] for im, y, x in zip(img, ys, xs)])
        else:
            y, x = int(round((H - ch) / 2.0)), int(round((W - cw) / 2.0))
            img = img[:, :, y:y + ch, x:x + cw]
        img = F.interpolate(img, size=(224, 224), mode='bilinear', align_corners=False, antialias=True)
        if self.training and self.img_aug:
            img = torch.stack([self._jitter(im) for im in img]).clamp(0, 1)
        return (img - self.imagenet_mean) / self.imagenet_std

    def encode_obs(self, obs):
        """obs: image uint8 (B, V, H, W, 3), state (B, 24) normalized, lang (B, 768)."""
        image = obs['image']
        B, V = image.shape[:2]
        cond = torch.cat([obs['state'].float(), obs['lang'].float()], dim=-1)
        if self.vision == 'pooled':     # one vector per camera (proj of the patch tokens, mean) -> global_cond, no tokens
            pooled = self.visual_encoder(self._preprocess(image.flatten(0, 1))).reshape(B, -1)   # (B, V * 512)
            return torch.cat([cond, pooled], dim=-1), None
        tok = self.visual_encoder.forward_tokens(self._preprocess(image.flatten(0, 1)))   # (B*V, 256, D)
        tok = tok.reshape(B, V * tok.shape[1], tok.shape[2])
        return cond, tok

    def compute_loss(self, obs, action_seq):
        cond, tok = self.encode_obs(obs)
        B = action_seq.shape[0]
        noise = torch.randn_like(action_seq)
        t = torch.randint(0, self.num_diffusion_iters, (B,), device=action_seq.device).long()
        noisy = self.noise_scheduler.add_noise(action_seq, noise, t)
        pred = self.noise_pred_net(noisy, t, global_cond=cond, vis_tokens=tok)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def get_action(self, obs, generator=None, scheduler=None, steps=None):
        """Return a normalized trajectory sampled with the supplied scheduler."""
        cond, tok = self.encode_obs(obs)
        B, dev = cond.shape[0], cond.device
        sch = scheduler or self.noise_scheduler
        sch.set_timesteps(steps or self.num_diffusion_iters)
        x = torch.randn(B, self.pred_horizon, self.act_dim, device=dev, generator=generator)
        for t in sch.timesteps:
            out = self.noise_pred_net(x, t.to(dev), global_cond=cond, vis_tokens=tok)
            x = sch.step(out, t, x, generator=generator).prev_sample
        return x
