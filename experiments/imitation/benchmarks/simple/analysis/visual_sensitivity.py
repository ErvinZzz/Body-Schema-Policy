"""Final-step visual sensitivity for the SIMPLE policy."""

from contextlib import contextmanager

import numpy as np


SEED = 2027


PATCHES = 256


ACTION_MAX_ABS_DEVIATION = 2e-2


LIMBS = np.repeat(np.arange(5), [3, 7, 7, 7, 7])


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def joint_layout():
    from backbones.bsp.denoiser import (
        G1_JOINT_PARENT, G1_JOINT_TO_ACTION, G1_DIRECT_DIMS)
    from experiments.imitation.benchmarks.simple.data import (
        G1_LEFT_ARM_JOINTS, G1_RIGHT_ARM_JOINTS, G1_LEFT_HAND_JOINTS,
        G1_RIGHT_HAND_JOINTS, G1_WAIST_JOINTS_RPY)
    by_action = (G1_LEFT_HAND_JOINTS + G1_RIGHT_HAND_JOINTS +
                 G1_LEFT_ARM_JOINTS + G1_RIGHT_ARM_JOINTS + G1_WAIST_JOINTS_RPY)
    require(sorted(G1_JOINT_TO_ACTION + G1_DIRECT_DIMS) == list(range(36)),
            "G1 action mapping is not a partition of the 36 action dimensions")
    require(len(G1_JOINT_PARENT) == 31, "Expected the 31-joint G1 tree")
    return [{"tree_index": i, "parent_link_index": G1_JOINT_PARENT[i],
             "action_dim": d, "joint": by_action[d], "limb": int(LIMBS[i])}
            for i, d in enumerate(G1_JOINT_TO_ACTION)]


def token_jacobian(outputs, tokens, method="auto", joint_indices=None):
    import torch
    if method == "replicate":
        indices = list(range(31)) if joint_indices is None else list(joint_indices)
        require(outputs.shape == (len(indices), 31), "Replicated outputs must be (batch,31)")
        require(all(t.shape[:2] == (len(indices), PATCHES) for t in tokens),
                "Replicated tokens must have independent batch rows")
        selection = torch.zeros_like(outputs)
        selection[torch.arange(len(indices), device=outputs.device), indices] = 1
        grads = torch.autograd.grad(outputs, tokens, grad_outputs=selection)
        return [g.double().norm(dim=-1).detach().cpu().numpy() for g in grads], {
            "method": "replicate", "fallback_reason": None}
    require(outputs.shape == (31,), "Jacobian output must contain 31 joint scalars")
    require(method in ("auto", "loop"), "Jacobian method must be auto or loop")
    fallback = None
    if method == "auto":
        try:
            grads = torch.autograd.grad(outputs, tokens,
                grad_outputs=torch.eye(31, device=outputs.device, dtype=outputs.dtype),
                is_grads_batched=True, retain_graph=True)
            return [g.double().norm(dim=-1)[:, 0].detach().cpu().numpy() for g in grads], {
                "method": "is_grads_batched", "fallback_reason": None}
        except RuntimeError as exc:
            message = str(exc)
            require(any(s in message.lower() for s in ("vmap", "batching", "out of memory",
                "is_grads_batched", "batchedtensor", "doesn't have storage")), f"Jacobian failed: {message}")
            fallback = message
            print(f"[sensitivity] Batched Jacobian unavailable; using loop: {message}", flush=True)
            if outputs.is_cuda:
                torch.cuda.empty_cache()
    result = [[] for _ in tokens]
    for i in range(31):
        grads = torch.autograd.grad(outputs[i], tokens, retain_graph=i < 30)
        for dest, g in zip(result, grads):
            dest.append(g.double().norm(dim=-1)[0].detach().cpu().numpy())
    return [np.stack(rows) for rows in result], {"method": "loop", "fallback_reason": fallback}


@contextmanager
def fp32_encoder_pass(encoder):
    """Override autocast inside DINO's backbone call, and at its projection.

    forward_tokens enables bf16 autocast itself, so disabling it only around
    encode_obs would not work. Keep the native encoder flow and denoiser intact.
    Instance methods are restored even when forward/backward raises (e.g. OOM).
    """
    import torch
    saved = []

    def without_autocast(original):
        def forward(x, *args, **kwargs):
            with torch.autocast(x.device.type, enabled=False):
                return original(x.float(), *args, **kwargs)
        return forward

    try:
        for module, name in ((encoder.backbone, "forward_features"), (encoder.proj, "forward")):
            original = getattr(module, name)
            saved.append((module, name, name in module.__dict__, module.__dict__.get(name)))
            setattr(module, name, without_autocast(original))
        yield
    finally:
        for module, name, had_method, previous in reversed(saved):
            if had_method:
                setattr(module, name, previous)
            else:
                delattr(module, name)


def unclipped_x0(scheduler, prediction, timestep, sample):
    """DDPMScheduler prediction-type formula, before thresholding or clipping."""
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
    require(isinstance(scheduler, DDPMScheduler), "Final-step scope requires DDPMScheduler")
    require(prediction.shape == sample.shape, "Unexpected denoiser prediction shape")
    alpha = scheduler.alphas_cumprod[int(timestep)]
    beta = 1 - alpha
    # Match scheduler scalar arithmetic on its own device before transferring
    # coefficients; computing their square roots on CUDA can round differently.
    sqrt_alpha = (alpha ** .5).to(sample.device)
    sqrt_beta = (beta ** .5).to(sample.device)
    kind = scheduler.config.prediction_type
    if kind == "epsilon":
        return (sample - sqrt_beta * prediction) / sqrt_alpha
    if kind == "sample":
        return prediction
    if kind == "v_prediction":
        return sqrt_alpha * sample - sqrt_beta * prediction
    raise SystemExit(f"Unsupported scheduler prediction_type: {kind}")


def final_step_action(model, obs, final_state):
    """One differentiable evaluation with a detached, batch-shared served x_1."""
    import torch
    generator = torch.Generator(device=obs["state"].device).manual_seed(SEED)
    cond, vtok = model.encode_obs(obs, generator=generator)
    kw = {} if vtok is None else {"vis_tokens": vtok}
    x = final_state["latent"].detach().expand(obs["state"].shape[0], -1, -1)
    require(final_state["timestep"] == 0, "Final-step Jacobian requires t=0")
    out = model.noise_pred_net(x, torch.tensor(0, device=x.device), global_cond=cond, **kw)
    return unclipped_x0(model.noise_scheduler, out, 0, x)[:, :model.act_horizon]


def action_deviation(action, reference, threshold=ACTION_MAX_ABS_DEVIATION):
    """Compare every executed action entry/replicated row in normalized units."""
    import torch
    actual, expected = action.detach().double(), reference.detach().double().expand_as(action)
    require(torch.isfinite(actual).all() and torch.isfinite(expected).all(),
            "Nonfinite instrumented or public get_action output")
    error = float((actual - expected).abs().max())
    relative = error / max(float(expected.abs().max()), torch.finfo(torch.float64).eps)
    require(threshold is None or error <= threshold,
            f"Instrumented fp32 get_action differs from public bf16 get_action "
            f"(max absolute deviation {error:.9g} exceeds {ACTION_MAX_ABS_DEVIATION} normalized units)")
    return error, relative


def crop_rgb(model, image):
    import torch
    with torch.no_grad():
        value = model._preprocess(image, apply_augmentation=False)
        value = value * model.imagenet_std + model.imagenet_mean
    return value[0].permute(1, 2, 0).cpu().numpy()
