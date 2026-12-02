"""SERVE_ATTN_DUMP: per-request final-step visual sensitivity maps of a served policy.

Loaded by Policy only when SERVE_ATTN_DUMP is set. Request numbers are
process-wide and retries are separate calls. The only per-session state is
DerivedSteps, for clients that send no history.step_index.
"""
from contextlib import contextmanager
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import tempfile
import time

import numpy as np
import torch


_REQUESTS = itertools.count(1)


def append_json(path, record):
    with open(path, "a") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")
        handle.flush()


UNKNOWN_EPISODE = -1   # what the SIMPLE eval client sends (no env reports an episode index)
DERIVED = "derived_from_resets"
STEP_DEFINITION = (
    "history.step_index when the client sends it (step_source client); otherwise (step_source "
    "derived_from_resets, the SIMPLE eval-decoupled-wbc client dp_decoupled_wbc, which sends {'reset': True} on "
    "an episode's first query and {} afterwards) the number of action rows this server returned to the session "
    "since its last history.reset. That client queues every returned row, executes one per control step "
    "(upsample_factor 1) and queries again only when the queue is empty, so both count executed control steps, "
    "as dp_g1's _global_step_idx does.")


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


class DerivedSteps:
    """(episode, step) per session for requests without history.step_index.

    A request with history.reset opens the session's next episode (0 for its first) at step 0; any other request
    is at the previous request's step plus the rows that request returned. commit() runs once the returned rows
    exist, so a request that fails earlier consumes nothing and its retry gets the same ids. A session whose
    first such request has no reset is refused: its step is unknown.
    """

    def __init__(self):
        self._sessions = {}   # session -> (episode, step of the next request)

    def peek(self, session, reset, instrument):
        state = self._sessions.get(session)
        if reset:
            return (0 if state is None else state[0] + 1), 0
        if state is None:
            raise ValueError(f"{instrument}: no history.step_index, and session {session!r} did not open with "
                             "history.reset, so the step cannot be derived")
        return state

    def commit(self, request, rows):
        if request["step_source"] == DERIVED:
            self._sessions[request["session_id"]] = (request["episode_index"], request["step_index"] + int(rows))


def request_record(history, *, derived=None):
    """The dump ids of one request. derived (a DerivedSteps) supplies them when the client sends no
    history.step_index; without it such a request is refused."""
    history = history if isinstance(history, dict) else {}
    instrument = "SERVE_ATTN_DUMP"
    integer = _integer
    session = history.get("session_id", "default")
    reset = bool(history.get("reset", False))

    step = history.get("step_index")
    if step is None and derived is not None:
        client_episode = history.get("episode_index")
        if client_episode is not None and not (integer(client_episode) and client_episode == UNKNOWN_EPISODE):
            raise ValueError(f"{instrument}: history.episode_index {client_episode!r} without "
                             "history.step_index is ambiguous; send both or neither")
        episode, step = derived.peek(session, reset, instrument)
        return {"request": next(_REQUESTS), "session_id": session, "episode_index": episode,
                "step_index": step, "reset": reset, "step_source": DERIVED,
                "client_episode_index": None if client_episode is None else int(client_episode)}
    if not integer(step) or step < 0:
        raise ValueError(f"{instrument} requires a non-negative integer history.step_index")
    episode = history.get("episode_index")
    if not (integer(episode) and (episode >= 0 or episode == UNKNOWN_EPISODE)):
        raise ValueError(f"{instrument} requires a non-negative integer history.episode_index "
                         f"(or {UNKNOWN_EPISODE}: episodes are then counted per session from history.reset)")
    episode = int(episode) if isinstance(episode, np.integer) else episode
    return {"request": next(_REQUESTS), "session_id": session, "episode_index": episode,
            "step_index": int(step), "reset": reset, "step_source": "client", "client_episode_index": episode}


@contextmanager
def preserve_rng():
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    numpy = np.random.get_state()
    try:
        yield
    finally:
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        np.random.set_state(numpy)


def sanitized_session(session):
    value = str(session)
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", value)[:96]
    if safe != value or not safe:
        safe += "_" + hashlib.sha256(value.encode()).hexdigest()[:16]
    return safe


def unit_maps(maps):
    """(31, 16, 16) float64 sensitivity maps -> the stored layout: per joint, A_unit = A / max(A) as float16 in [0, 1]
    (all zeros when max(A) = 0), A_max = max(A) and A_mass = sum(A) as float32; A = A_unit * A_max."""
    flat = maps.reshape(len(maps), -1)
    peak = flat.max(axis=1)
    unit = maps / np.where(peak > 0, peak, 1.0)[:, None, None]
    return {"A_unit": unit.astype(np.float16), "A_max": peak.astype(np.float32),
            "A_mass": flat.sum(axis=1).astype(np.float32)}


def atomic_file(path, write):
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name,
                                         suffix=".tmp", delete=False) as handle:
            name = handle.name
            write(handle)
            handle.flush()
        os.replace(name, path)
    finally:
        if name is not None and os.path.exists(name):
            os.unlink(name)
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AttentionDump:
    def __init__(self, directory, model, exec_horizon):
        if not directory.strip():
            raise ValueError("SERVE_ATTN_DUMP requires a nonempty directory")
        checks = (
            (model.obs_horizon == 1, "obs_horizon must be 1"),
            (model.pred_horizon == model.act_horizon == exec_horizon == 16,
             "act/pred/exec horizons must all be 16"),
            (getattr(model.visual_encoder, "tuning", None) == "full",
             "requires full encoder tuning"),
            (not model.training, "model must be in eval mode"),
        )
        for valid, reason in checks:
            if not valid:
                raise ValueError(f"SERVE_ATTN_DUMP: {reason}")
        self.interface = "tokens" if model.vis_tokens else "pooled"
        if model.vis_tokens:
            if (not hasattr(model.visual_encoder, "proj")
                    or not hasattr(model.visual_encoder, "backbone")
                    or not hasattr(model.visual_encoder.backbone, "forward_features")):
                raise ValueError("SERVE_ATTN_DUMP requires unmodified visual_encoder.proj tokens")
            from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
            if (not isinstance(model.noise_scheduler, DDPMScheduler)
                    or model.noise_scheduler.config.thresholding):
                raise ValueError("SERVE_ATTN_DUMP requires DDPM without dynamic thresholding")
        from experiments.imitation.benchmarks.simple.analysis import visual_sensitivity

        self.sensitivity = visual_sensitivity
        self.joints = visual_sensitivity.joint_layout()
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        # session -> episode of its last written dump, for clients that send episode_index = -1
        self._episodes = {}
        self.index = self.directory / "index.jsonl"
        self.definition = {
            "site": "denoiser vis_tokens = visual_encoder.proj output (batch,256,width)",
            "units": "Jacobian row L2 norms of joint chunk-mean unclipped normalized x0-hat",
            "timestep": 0, "latent": "this request's live final denoiser input x_1, detached",
            "method": "visual_sensitivity.final_step_action + token_jacobian; replicate 31 rows, "
                      "one backward",
            "precision": "fp32_encoder_pass; fp32 graph, float64 row norms",
            "storage": "per joint: A_unit = A / max(A) float16 in [0, 1] (zeros when max(A) = 0), A_max = max(A) "
                       "float32, A_mass = sum(A) float32; A = A_unit * A_max",
            "parameter_gradients": "off during dump; original flags restored",
            "joint_order": self.joints,
            "x0_deviation": "max abs(recomputed fp32 unclipped x0 - served normalized action), "
                            "over all replicated and executed rows; recorded without a threshold",
            "served_raw_action_sha256": "C-contiguous float32 returned array bytes",
            "failure_semantics": "post session commit; failure returns 500, committed state is retained",
            "episode_index": "the client's history.episode_index when it is >= 0 (source client); when the client "
                             "sends -1, the session's reset count (source reset_count): a request with "
                             "history.reset opens the next episode (0 for the session's first), any other request "
                             "stays in the current one (0 if the session opened without a reset); the count "
                             "advances only when a dump is written, so a retried request gets the same episode; "
                             "when the client sends no step_index either (step_source derived_from_resets), the "
                             "episode that the derived step belongs to (source derived_from_resets)",
            "step_index": STEP_DEFINITION,
        }

    @contextmanager
    def capture(self, model):
        saved = {}
        if self.interface == "pooled":
            yield saved
            return
        net = model.noise_pred_net
        original = net.forward
        had_forward, previous = "forward" in net.__dict__, net.__dict__.get("forward")

        def forward(*args, **kwargs):
            sample = args[0] if args else kwargs["sample"]
            timestep = args[1] if len(args) > 1 else kwargs["timestep"]
            if int(timestep) == 0:
                saved["latent"] = sample.detach().clone()
                saved["timestep"] = 0
            # No numerical intervention, including at t=0: return the same object.
            return original(*args, **kwargs)

        net.forward = forward
        try:
            yield saved
        finally:
            if had_forward:
                net.forward = previous
            else:
                del net.forward

    def _maps(self, model, obs, latent, served):
        if "latent" not in latent:
            raise ValueError("SERVE_ATTN_DUMP: live denoising did not reach t=0")
        sensitivity = self.sensitivity
        copies = {k: v.detach().expand(31, *v.shape[1:]).clone() for k, v in obs.items()}
        copies["image"].requires_grad_(True)
        captured = []

        def capture(_module, _inputs, output):
            if (tuple(output.shape) != (31, 256, model.visual_encoder.out_dim)
                    or output.dtype != torch.float32 or not output.requires_grad):
                raise ValueError("SERVE_ATTN_DUMP requires differentiable fp32 (31,256,width) tokens")
            captured.append(output)

        def check_tokens(_module, _args, kwargs):
            if len(captured) != 1 or kwargs.get("vis_tokens") is not captured[0]:
                raise ValueError("SERVE_ATTN_DUMP: denoiser vis_tokens differ from the proj output")

        flags = [(p, p.requires_grad) for p in model.parameters()]
        handles = []
        try:
            for p, _ in flags:
                p.requires_grad_(False)
            handles.append(model.visual_encoder.proj.register_forward_hook(capture))
            handles.append(model.noise_pred_net.register_forward_pre_hook(check_tokens, with_kwargs=True))
            with sensitivity.fp32_encoder_pass(model.visual_encoder), torch.enable_grad():
                action = sensitivity.final_step_action(model, copies, latent)
                reference = torch.from_numpy(served[None]).to(action.device)
                deviation, _ = sensitivity.action_deviation(action, reference, threshold=None)
                dims = [joint["action_dim"] for joint in self.joints]
                outputs = action.double().mean(1)[:, dims]
                maps, _ = sensitivity.token_jacobian(outputs, (captured[0],), method="replicate")
            return maps[0].reshape(31, 16, 16), deviation
        finally:
            for handle in handles:
                handle.remove()
            for p, flag in flags:
                p.requires_grad_(flag)

    def episode_of(self, request):
        """(episode, source) for a request; see definition["episode_index"]."""
        if request["step_source"] == DERIVED:
            return request["episode_index"], DERIVED
        if request["episode_index"] != UNKNOWN_EPISODE:
            return request["episode_index"], "client"
        last = self._episodes.get(request["session_id"])
        if last is None:
            return 0, "reset_count"
        return (last + 1 if request["reset"] else last), "reset_count"

    def write(self, model, obs, latent, served, raw, request):
        start = time.perf_counter()
        episode, episode_source = self.episode_of(request)
        cuda_initialized = torch.cuda.is_initialized()
        cuda_before = torch.cuda.memory_allocated() if cuda_initialized else None
        if cuda_initialized:
            torch.cuda.reset_peak_memory_stats()
        # This encloses preprocessing, the sensitivity pass and the file writers, also on exceptions.
        # No live per-request generator is passed into the diagnostic.
        with preserve_rng():
            from PIL import Image
            try:
                crop = self.sensitivity.crop_rgb(model, obs["image"][:, -1])
                crop = np.rint(np.clip(crop, 0, 1) * 255).astype(np.uint8)
                if crop.shape != (224, 224, 3):
                    raise ValueError(f"SERVE_ATTN_DUMP: expected 224x224 RGB crop, got {crop.shape}")
                maps, deviation = (self._maps(model, obs, latent, served)
                                   if self.interface == "tokens" else (None, None))
            except SystemExit as exc:
                # visual_sensitivity's guards raise SystemExit; the HTTP handler catches Exception.
                raise ValueError(f"SERVE_ATTN_DUMP: {exc}") from exc
            cuda_peak = torch.cuda.max_memory_allocated() if cuda_initialized else None
            pid = os.getpid()
            stem = (Path(sanitized_session(request["session_id"]))
                    / f"ep{episode:05d}_step{request['step_index']:07d}"
                      f"_p{pid}_r{request['request']:06d}")
            crop_name, maps_name = str(stem) + "_crop.png", str(stem) + "_maps.npz"
            (self.directory / stem.parent).mkdir(parents=True, exist_ok=True)
            crop_sha = atomic_file(self.directory / crop_name,
                                   lambda f: Image.fromarray(crop).save(f, format="PNG"))
            maps_sha = None
            if maps is not None:
                maps_sha = atomic_file(self.directory / maps_name, lambda f: np.savez_compressed(
                    f, **unit_maps(maps), joint_names=np.asarray([joint["joint"] for joint in self.joints])))
            record = {**request, "episode_index": episode, "episode_index_source": episode_source,
                      "client_episode_index": request["client_episode_index"], "pid": pid,
                      "visual_interface": self.interface,
                      "crop": crop_name, "crop_sha256": crop_sha,
                      "maps": maps_name if maps is not None else None, "maps_sha256": maps_sha,
                      "served_raw_action_sha256": hashlib.sha256(
                          np.ascontiguousarray(raw).tobytes()).hexdigest(),
                      "served_vs_public_x0_max_abs": deviation,
                      "sensitivity_maps": "computed" if maps is not None else
                          "uniform by construction; not computed",
                      "cuda_allocated_before_bytes": cuda_before,
                      "cuda_peak_allocated_bytes": cuda_peak,
                      "wall_seconds": time.perf_counter() - start}
            if not self.index.exists() or self.index.stat().st_size == 0:
                record["definition"] = self.definition
            append_json(self.index, record)
            if episode_source == "reset_count":
                self._episodes[request["session_id"]] = episode
