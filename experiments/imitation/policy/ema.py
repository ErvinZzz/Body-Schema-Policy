"""Exponential moving average for diffusion policy training."""

import copy

import torch


EMA_MAX_DECAY = 0.9999
EMA_MIN_DECAY = 0.0


class EMA:
    """Diffusers no-warmup EMA: first decay 0, then (1+step)/(10+step).

    The shadow state has the model's keys, so the serving model loads it directly.
    """

    def __init__(self, model, max_decay=EMA_MAX_DECAY, min_decay=EMA_MIN_DECAY):
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        self.max_decay, self.min_decay = max_decay, min_decay

    def get_decay(self, optimization_step):
        # diffusers EMAModel(use_ema_warmup=False, update_after_step=0) with a
        # zero-based step: decay 0 on the first update, then (1+step)/(10+step).
        if optimization_step <= 0:
            return 0.0
        decay = (1.0 + optimization_step) / (10.0 + optimization_step)
        return min(self.max_decay, max(self.min_decay, decay))

    @torch.no_grad()
    def update(self, model, step):
        decay = self.get_decay(step)
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            if p.requires_grad:
                s.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
            else:
                # Copy frozen parameters exactly: averaging two equal floats with a
                # separate multiply and add can round, which would drift the frozen
                # DINOv2 weights.
                s.copy_(p.detach())
        # Buffers (e.g. image mean and std) follow the model.
        for sb, pb in zip(self.shadow.buffers(), model.buffers()):
            sb.copy_(pb)

    def state_dict(self):
        return self.shadow.state_dict()
