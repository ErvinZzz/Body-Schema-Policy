"""Cache visual keys and values and capture BSP's denoiser in a CUDA graph.

The policy controls request concurrency. The fast path owns the storage
referenced by the captured graph and refreshes visual features each request.
"""
import os
import threading

import torch
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from torch.nn.attention import SDPBackend, sdpa_kernel

from backbones.bsp.schema import BSP_BACKBONE, ScrewTransport, canonical_backbone


def resolve_fast_path(value=None, env=None):
    env = os.environ if env is None else env
    raw = env.get("SERVE_FAST_PATH")
    if raw is not None and raw not in ("0", "1"):
        raise ValueError("SERVE_FAST_PATH must be 0 or 1")
    if value is not None:
        if not isinstance(value, bool):
            raise ValueError("fast_path must be a boolean")
        return value, "cli"
    return (raw == "1", "env") if raw is not None else (False, "default")


def validate_config(cfg):
    required = {"backbone": BSP_BACKBONE, "obs_horizon": 1, "pred_horizon": 16,
                "vis_tokens": True, "vis_token_src": "dinov2", "encoder_tuning": "full"}
    for key, expected in required.items():
        actual = canonical_backbone(cfg.get(key)) if key == "backbone" else cfg.get(key)
        if actual != expected:
            raise ValueError(f"SERVE_FAST_PATH supports only the BSP model: "
                             f"{key}={cfg.get(key)!r}, requires {expected!r}")


class VisualCache:
    def __init__(self, net):
        self.net = net
        self.kv = None
        self.projected = {}
        self.refreshes = 0
        for attention in net.vis_xattn:
            if (not attention._qkv_same_embed_dim or attention.bias_k is not None
                    or attention.bias_v is not None or attention.add_zero_attn
                    or attention.dropout != 0):
                raise ValueError("SERVE_FAST_PATH refuses unsupported visual attention geometry")

    def refresh(self, tokens):
        kv = self.net.vis_ln(self.net.vis_kv(tokens + self.net.vis_pe))
        if self.kv is None:
            self.kv = kv
        else:
            self.kv.copy_(kv)
        for attention in self.net.vis_xattn:
            e, h = attention.embed_dim, attention.num_heads
            bias = attention.in_proj_bias
            pair = F.linear(self.kv, attention.in_proj_weight[e:],
                            None if bias is None else bias[e:]).chunk(2, dim=-1)
            pair = tuple(x.reshape(x.shape[0], x.shape[1], h, e // h)
                         .transpose(1, 2).contiguous() for x in pair)
            key = id(attention)
            if key not in self.projected:
                self.projected[key] = pair
            else:
                for destination, source in zip(self.projected[key], pair):
                    destination.copy_(source)
        self.refreshes += 1

    def attention(self, attention, query, key_value):
        k, v = self.projected[id(attention)]
        b, n, e = query.shape
        h = attention.num_heads
        bias = attention.in_proj_bias
        q = F.linear(query, attention.in_proj_weight[:e], None if bias is None else bias[:e])
        q = q.reshape(b, n, h, e // h).transpose(1, 2)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            result = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        return F.linear(result.transpose(1, 2).reshape(b, n, e),
                        attention.out_proj.weight, attention.out_proj.bias)


class ServeFastPath:
    def __init__(self, model):
        from backbones.bsp.denoiser import BodySchemaDenoiser

        self.net = model.noise_pred_net
        self.device = next(self.net.parameters()).device
        if type(self.net) is not BodySchemaDenoiser or self.net.operator != BSP_BACKBONE:
            raise ValueError("SERVE_FAST_PATH supports only the BSP model")
        if self.device.type != "cuda":
            raise ValueError("SERVE_FAST_PATH requires CUDA; no partial CPU fallback")
        self.validate_scheduler(model)
        layers = [m for m in self.net.modules() if type(m) is ScrewTransport]
        if len(layers) != 8 or any(m.child_link.numel() != 31 or m.alpha.shape[-1] != 16 for m in layers):
            raise ValueError("SERVE_FAST_PATH requires eight screw blocks with 32 links and 16 channels")
        for layer in layers:
            n_joints = layer.child_link.numel()
            if layer.training or not torch.equal(layer.child_link.cpu(),
                                                 torch.arange(1, n_joints + 1)):
                raise ValueError("SERVE_FAST_PATH requires root 0 and child link d+1 for joint d")
        self.cache = VisualCache(self.net)
        self.lock = threading.Lock()
        self.graph = None
        self.tokens = torch.zeros(1, 256, 512, device=self.device)
        self.x = torch.zeros(1, 16, 36, device=self.device)
        self.t = torch.tensor(99, device=self.device, dtype=torch.long)
        self.cond = torch.zeros(1, 36, device=self.device)
        for layer in layers:
            layer.in_place_update = True

    @staticmethod
    def validate_scheduler(model):
        if type(model.noise_scheduler) is not DDPMScheduler:
            raise ValueError("SERVE_FAST_PATH requires DDPM; multistep schedulers are refused")

    def validate_request(self, model, obs):
        self.validate_scheduler(model)
        if model.training or torch.is_grad_enabled():
            raise RuntimeError("SERVE_FAST_PATH requires eval and no_grad")
        if tuple(obs["state"].shape) != (1, 1, 36):
            raise ValueError("SERVE_FAST_PATH requires batch-one state geometry (1, 1, 36)")

    def prepare(self, tokens):
        if tokens is None or tuple(tokens.shape) != (1, 256, 512):
            raise ValueError("SERVE_FAST_PATH requires fresh visual tokens (1, 256, 512)")
        if tokens.device != self.device or tokens.dtype != self.tokens.dtype:
            raise ValueError("SERVE_FAST_PATH visual token device/dtype changed")
        self.tokens.copy_(tokens)
        self.cache.refresh(self.tokens)
        if self.graph is None:
            self._capture()

    def _capture(self):
        def call():
            return self.net(self.x, self.t, global_cond=self.cond,
                            vis_tokens=self.tokens, visual_cache=self.cache)

        # No random dummy tensors: even first-request setup preserves both RNG streams.
        with torch.cuda.device(self.device):
            for _ in range(10):
                call()
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(10):
                    call()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.output = call()
            self.graph = graph
            self.capture_stream = stream

    def forward(self, sample, timestep, global_cond, vis_tokens=None):
        for value, storage in ((sample, self.x), (timestep, self.t),
                               (global_cond, self.cond), (vis_tokens, self.tokens)):
            if (value is None or value.shape != storage.shape or value.dtype != storage.dtype
                    or value.device != storage.device):
                raise ValueError("SERVE_FAST_PATH graph input geometry/device/dtype changed")
        self.x.copy_(sample)
        self.t.copy_(timestep)
        self.cond.copy_(global_cond)
        self.graph.replay()
        return self.output.clone()  # No epsilon alias survives into the next scheduler step.
