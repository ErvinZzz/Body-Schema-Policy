"""Capture the SIMPLE sampler's clean-action estimates on one demonstration frame."""

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from backbones.bsp.denoiser import G1_JOINT_TO_ACTION
from experiments.imitation.benchmarks.simple.serve import Policy
from experiments.imitation.benchmarks.simple.data import STATE_DIM_RAW


def require(condition, message):
    if not condition:
        raise ValueError(message)


STEP_DEFINITION = "s = iterations remaining: first iteration s=100; last s=1 (not scheduler timestep)."


X0_DEFINITION = (
    "noise_scheduler.step(...).pred_original_sample, captured without modifying the returned object; "
    "denorm_action in raw units, with no additional clipping. The served scheduler's own "
    "clip_sample/thresholding is preserved and recorded, not bypassed to reconstruct epsilon-derived x0."
)


def tensor_sha(value):
    return hashlib.sha256(value.detach().cpu().numpy().astype("<f4", copy=False).tobytes()).hexdigest()


def initial_noise(seed=2027):
    return torch.randn((1, 16, 36), generator=torch.Generator("cpu").manual_seed(seed))


def scheduler_config(config):
    """Diffusers' default-field metadata is a set serialized in hash-seed order."""
    result = dict(config)
    if "_use_default_values" in result:
        result["_use_default_values"] = sorted(result["_use_default_values"])
    return result


def capture_served(policy, image, state, seed=2027):
    """Enter Policy.act twice; only the second run hooks scheduler.step.

    A scoped randn adapter supplies the same CPU-generated x_T on any device.
    It consumes the original initial draw to leave the device generator's later
    scheduler variance stream unchanged. Both runs use this identical RNG setup.
    No sampler equations, preprocessing, conditioning or guidance are reimplemented.
    """
    model, scheduler = policy.model, policy.model.noise_scheduler
    count = model.num_diffusion_iters
    require(count == 100, f"served num_diffusion_iters={count}; the denoising probe requires 100")
    require((model.pred_horizon, model.act_horizon, model.act_dim) == (16, 16, 36),
            "served horizon/action shape must be (16,36)")
    require(model.obs_horizon == 1, "the probe requires single-observation serving")
    model.eval()
    x_T = initial_noise(seed)
    original_action, original_step, original_randn = model.get_action, scheduler.step, torch.randn
    captures, timesteps, observed_noise = [], [], []

    def run(hooked):
        injected = []
        generator = torch.Generator(device=policy.device).manual_seed(seed)

        def randn(*shape, **kwargs):
            value = original_randn(*shape, **kwargs)
            if not injected and tuple(value.shape) == (1, 16, 36):
                require(kwargs.get("generator") is generator, "initial draw must use the paired generator")
                injected.append(True)
                return x_T.to(device=value.device, dtype=value.dtype).clone()
            return value

        def action(obs, **kwargs):
            require(not kwargs, "unexpected serving sampler overrides")
            return original_action(obs, generator=generator)

        def step(out, timestep, sample, *args, **kwargs):
            if not captures:
                observed_noise.append(tensor_sha(sample))
            result = original_step(out, timestep, sample, *args, **kwargs)
            require(result.pred_original_sample.shape == (1, 16, 36), "invalid x0-hat shape")
            captures.append(result.pred_original_sample.detach().cpu().clone()[0])
            timesteps.append(int(timestep))
            return result

        hook = patch.object(scheduler, "step", step) if hooked else nullcontext()
        # Preserve the caller's global RNG as well as all patched methods, even on failure.
        devices = [torch.device(policy.device).index or 0] if str(policy.device).startswith("cuda") else []
        with torch.random.fork_rng(devices=devices), torch.no_grad(), \
                patch.object(model, "get_action", action), patch.object(torch, "randn", randn), hook:
            torch.manual_seed(seed)
            result = policy.act({"rgb_head_stereo_left": image}, {"states": state},
                                history={"reset": True, "session_id": "denoising-probe"})
        require(len(injected) == 1, "served initial noise draw was not captured")
        return np.ascontiguousarray(result)

    plain, hooked = run(False), run(True)
    require(plain.shape == hooked.shape == (16, 36) and plain.dtype == hooked.dtype
            and plain.tobytes() == hooked.tobytes(), "hook changed final served action (bitwise assertion)")
    require(len(captures) == count and observed_noise == [tensor_sha(x_T)], "wrong iteration count or initial noise")
    raw = np.asarray(policy.normalizer.denorm_action(torch.stack(captures).numpy()))
    require(raw.shape == (100, 16, 36) and np.isfinite(raw).all(), "invalid denormalized x0-hat")
    return raw, {"num_diffusion_iters": count, "s": list(range(count, 0, -1)),
        "scheduler_timesteps": timesteps, "step_definition": STEP_DEFINITION,
        "scheduler": {"class": type(scheduler).__name__, "config": scheduler_config(scheduler.config)},
        "seed": seed, "x_T_sha256": tensor_sha(x_T), "x_T_shape": [1, 16, 36],
        "x_T_dtype": "float32", "x_T_generator": "torch.Generator('cpu').manual_seed(seed)",
        "variance_generator_device": str(policy.device), "x0_definition": X0_DEFINITION,
        "final_action_bitwise_equal": True, "final_action_sha256": hashlib.sha256(plain.tobytes()).hexdigest(),
        "final_action_raw": plain.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, help="training dataset, for checkpoints without an embedded normalizer")
    parser.add_argument("--frame", required=True, type=Path, help="NPZ with image, state and next action")
    parser.add_argument("--out", required=True, type=Path, help="New JSON file for the error curve")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    with np.load(args.frame, allow_pickle=False) as frame:
        image, state, action = (frame[key] for key in ("image", "state", "action"))
    require(image.shape == (360, 640, 3) and image.dtype == np.uint8,
            "image must be uint8 RGB with shape (360, 640, 3)")
    require(state.shape in ((STATE_DIM_RAW,), (36,)),
            "state must contain 32 raw coordinates or 36 padded coordinates")
    require(action.shape == (36,), "action must contain 36 raw coordinates")
    require(np.isfinite(state).all() and np.isfinite(action).all(), "frame arrays must be finite")

    policy = Policy(str(args.ckpt), str(args.data_root) if args.data_root else None,
                    device=args.device, diffusion_iters=100, timestep_spacing="leading", fast_path=False)
    estimates, result = capture_served(policy, image, state.astype(np.float32), args.seed)
    joints = list(G1_JOINT_TO_ACTION)
    difference = estimates[:, 0, joints] - action[joints]
    result["next_action_joint_mae_deg"] = np.rad2deg(np.abs(difference)).mean(axis=1).tolist()
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
