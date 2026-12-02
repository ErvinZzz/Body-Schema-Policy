"""DINOv2 patch tokens, frozen or fully fine-tuned."""

import contextlib
import hashlib
import types
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


ENCODER_TUNING_MODES = ("none", "full")


def _sdpa_attention_forward(self, x, attn_bias=None):
    """DINOv2 attention through PyTorch SDPA, which has a backward pass.

    The pinned ViTs use zero attention dropout. This implementation preserves
    their head scaling and projection dropout; attention bias is unsupported."""
    if attn_bias is not None:
        raise NotImplementedError("SDPA attention patch does not support attn_bias")
    B, N, C = x.shape
    qkv = (self.qkv(x)
           .reshape(B, N, 3, self.num_heads, C // self.num_heads)
           .permute(2, 0, 3, 1, 4))
    q, k, v = qkv.unbind(0)
    x = F.scaled_dot_product_attention(q, k, v)
    x = x.transpose(1, 2).reshape(B, N, C)
    return self.proj_drop(self.proj(x))


class DinoV2TokenEncoder(nn.Module):
    """DINOv2 patch tokens with an optional output projection.

    A 224-pixel input gives 256 patch tokens. ``tuning='full'`` trains every
    backbone weight; ``'none'`` keeps the backbone frozen."""

    MODEL_EMBED_DIMS = {
        "dinov2_vits14": 384,
        "dinov2_vits14_reg": 384,
        "dinov2_vitb14": 768,
    }

    # Pin the source used to rebuild the encoder. Checkpoints also store the
    # DINOv2 weights, but an unpinned hub `main` could change the module and key
    # structure that strict loading relies on.
    HUB_REPO = (
        "facebookresearch/dinov2:"
        "7b187bd4df8efce2cbcbbb67bd01532c19bf4c9c")
    # Hash of hubconf.py and dinov2/**/*.py at that commit. A local Hub cache is
    # used offline only if its source matches.
    LOCAL_SOURCE_SHA256 = \
        "7fe4556754c7f609dbb0e98408ea2568b99c02c121c8d44b7cf6e5857c8c91da"

    @classmethod
    def _source_digest(cls, root):
        root = Path(root)
        files = [root / "hubconf.py", *root.joinpath("dinov2").rglob("*.py")]
        files = sorted(files, key=lambda path: path.relative_to(root).as_posix())
        if not files or not all(path.is_file() for path in files):
            return None
        digest = hashlib.sha256(b"dinov2-python-source-v1\0")
        for path in files:
            digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
            digest.update(path.read_bytes())
        return digest.hexdigest()

    @classmethod
    def _pinned_cache_source(cls):
        repo_info, revision = cls.HUB_REPO.split(":", 1)
        owner, repo = repo_info.split("/", 1)
        cache_name = "_".join([owner, repo, revision.replace("/", "_")])
        return Path(torch.hub.get_dir()) / cache_name

    @classmethod
    def _verified_local_source(cls):
        # Prefer the cache named after the pinned commit; a ``main`` cache is
        # accepted if its source matches the same digest.
        pinned = cls._pinned_cache_source()
        main = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
        mismatched_pinned = None
        for candidate in (pinned, main):
            if not candidate.is_dir():
                continue
            actual = cls._source_digest(candidate)
            if actual == cls.LOCAL_SOURCE_SHA256:
                return candidate
            if candidate == pinned:
                mismatched_pinned = actual
        if mismatched_pinned is not None:
            raise RuntimeError(
                "cached pinned DINOv2 source does not match its digest: "
                f"path={pinned}, expected={cls.LOCAL_SOURCE_SHA256}, "
                f"actual={mismatched_pinned}")
        return None

    @classmethod
    def _verify_downloaded_source(cls):
        """Verify torch.hub's pinned cache after a first online extraction."""
        pinned = cls._pinned_cache_source()
        actual = cls._source_digest(pinned) if pinned.is_dir() else None
        if actual != cls.LOCAL_SOURCE_SHA256:
            raise RuntimeError(
                "downloaded DINOv2 source does not match its digest: "
                f"path={pinned}, expected={cls.LOCAL_SOURCE_SHA256}, actual={actual}")
        return actual

    def __init__(self, out_dim: Optional[int] = 512, pretrained: bool = True,
                 model_name: str = "dinov2_vits14", tuning: str = "none"):
        super().__init__()
        if out_dim is not None and int(out_dim) < 1:
            raise ValueError(
                f"out_dim must be None (raw tokens) or >= 1, got {out_dim!r}")
        if model_name not in self.MODEL_EMBED_DIMS:
            raise ValueError(
                f"dino model_name must be one of {sorted(self.MODEL_EMBED_DIMS)}, "
                f"got {model_name!r}")
        if tuning not in ENCODER_TUNING_MODES:
            raise ValueError(
                f"encoder tuning must be one of {ENCODER_TUNING_MODES}, got {tuning!r}")
        self.model_name = model_name
        self.tuning = tuning
        self.hub_ref = self.HUB_REPO
        local_source = self._verified_local_source()
        if local_source is not None:
            self.hub_source_digest = self._source_digest(local_source)
            if self.hub_source_digest != self.LOCAL_SOURCE_SHA256:
                raise RuntimeError(
                    "DINOv2 source changed between verification and loading: "
                    f"path={local_source}, expected={self.LOCAL_SOURCE_SHA256}, "
                    f"actual={self.hub_source_digest}")
            self.backbone = torch.hub.load(
                str(local_source), model_name, source='local',
                pretrained=pretrained, force_reload=False, verbose=False)
        else:
            # HUB_REPO is immutable, but torch.hub reuses writable cache folders.
            # Verify the actual extracted bytes before accepting their identity.
            self.backbone = torch.hub.load(
                self.hub_ref, model_name, trust_repo=True,
                pretrained=pretrained, force_reload=False, verbose=False)
            self.hub_source_digest = self._verify_downloaded_source()
        for p in self.backbone.parameters():
            p.requires_grad_(tuning == "full")
        if tuning == "full":
            # The pinned ViTs select xFormers attention; the fine-tuned encoder
            # trains and serves through PyTorch SDPA in every block instead.
            for block in self.backbone.blocks:
                block.attn.forward = types.MethodType(_sdpa_attention_forward, block.attn)
        # eval() is behaviorally inert for these ViTs (no dropout at
        # drop_path_rate=0, no BatchNorm) and keeps runs deterministic; the
        # gradient path is controlled by the forward context below, not by mode.
        self.backbone.eval()
        self.raw_token_dim = self.MODEL_EMBED_DIMS[model_name]
        if out_dim is None:
            # Raw-token path for Patch Policy: the head
            # reads x_norm_patchtokens at the backbone's own width, exactly as
            # the reference feeds its cond_obs_emb; no projection parameter
            # exists, so nothing is counted, trained or decayed for it.
            self.proj = nn.Identity()
            self.out_dim = self.raw_token_dim
        else:
            self.proj = nn.Linear(self.MODEL_EMBED_DIMS[model_name], int(out_dim))
            self.out_dim = int(out_dim)
        self.n_tokens = 256

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()      # keep backbone dropout behavior fixed
        return self

    def _validate_patch_tokens(self, features, batch_size):
        if "x_norm_patchtokens" not in features:
            raise RuntimeError("DINOv2 forward_features omitted x_norm_patchtokens")
        t = features["x_norm_patchtokens"]
        expected = (batch_size, self.n_tokens, self.raw_token_dim)
        if t.ndim != 3 or tuple(t.shape) != expected:
            raise RuntimeError(
                f"DINOv2 patch tokens must have shape {expected}, got {tuple(t.shape)}")
        return t

    def forward_tokens(self, img):
        # The official torch-hub DINOv2 used by the policy selects xFormers'
        # memory-efficient attention, for which its installed build has no CPU
        # operator. Fail before that opaque dispatch error and point to the
        # CPU-capable visual-token alternative. CUDA behavior remains bf16.
        if img.device.type != "cuda":
            raise RuntimeError(
                "DINOv2 token encoding requires CUDA: the official DINOv2 "
                "backbone uses an xFormers attention operator with no CPU kernel. "
                "Move the model and images to CUDA, or use "
                "vis_token_src='layer4' for CPU execution.")
        # Fine-tuning keeps the graph through the backbone; both modes run the
        # backbone under the same bf16 autocast.
        grad_ctx = (contextlib.nullcontext() if self.tuning != "none"
                    else torch.no_grad())
        with grad_ctx, torch.autocast("cuda", dtype=torch.bfloat16):
            features = self.backbone.forward_features(img)
            t = self._validate_patch_tokens(features, img.shape[0])
        return self.proj(t.float())

    def forward(self, img):
        return self.forward_tokens(img).mean(1)
