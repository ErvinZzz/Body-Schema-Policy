"""Serve the G1 visuomotor policy to the official SIMPLE evaluator.

The ``/act`` endpoint accepts an RGB observation and a 32-coordinate robot
state using SIMPLE's NumPy JSON representation. It normalizes the state,
samples a chunk, and converts the 36 action coordinates to their native
units. The checkpoint records the architecture and can carry the normalizer.
Supply ``--data-root`` for checkpoints without an embedded normalizer.
"""
import argparse
import hashlib
import os
from base64 import b64decode, b64encode

import numpy as np
import torch
from numpy.lib.format import descr_to_dtype, dtype_to_descr

from experiments.imitation.benchmarks.simple.analysis import image_override as serve_image_override
from experiments.imitation.benchmarks.simple.run_config import release_config

# ----- vendored SIMPLE protocol (simple/baselines/client.py, verbatim) -----
def numpy_serialize(o):
    if isinstance(o, (np.ndarray, np.generic)):
        data = o.data if o.flags["C_CONTIGUOUS"] else o.tobytes()
        return {"__numpy__": b64encode(data).decode(), "dtype": dtype_to_descr(o.dtype), "shape": o.shape}
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


def numpy_deserialize(dct):
    if "__numpy__" in dct:
        np_obj = np.frombuffer(b64decode(dct["__numpy__"]), descr_to_dtype(dct["dtype"]))
        return np_obj.reshape(shape) if (shape := dct["shape"]) else np_obj[0]
    return dct


def convert_numpy_in_dict(data, func):
    if isinstance(data, dict):
        if "__numpy__" in data:
            return func(data)
        return {k: convert_numpy_in_dict(v, func) for k, v in data.items()}
    if isinstance(data, list):
        return [convert_numpy_in_dict(i, func) for i in data]
    if isinstance(data, (np.ndarray, np.generic)):
        return func(data)
    return data


def deserialize_request(payload):
    r = convert_numpy_in_dict(payload, numpy_deserialize)
    return r["image"], r["state"], r.get("instruction"), r.get("history"), r.get("dataset_name")


def serialize_response(action, err=0.0):
    msg = {"action": action, "err": err, "traj_image": np.zeros((1, 1, 3), dtype=np.uint8)}
    return convert_numpy_in_dict(msg, numpy_serialize)


_MAX_TORCH_SEED = (1 << 63) - 1
REQUEST_RNG_SCHEME = "sha256-v1"
SERVE_RNG_MODES = ("official_stream", "paired_request_hash")


def derive_request_seed(base_seed, history, states, *, allow_state_fallback=False):
    """Key a request-local RNG by stable protocol IDs.

    State-byte fallback is deliberately opt-in: it ceases to be common noise as
    soon as paired policies reach different states, so silently using it would
    invalidate a paired comparison.
    """
    digest = hashlib.sha256()
    digest.update(
        f"g1-vision-serve/{REQUEST_RNG_SCHEME}\0{int(base_seed)}\0".encode("utf-8"))

    request_ids = None
    if isinstance(history, dict):
        try:
            episode_index = int(history["episode_index"])
            step_index = int(history["step_index"])
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
        else:
            if episode_index >= 0 and step_index >= 0:
                request_ids = episode_index, step_index

    if request_ids is not None:
        episode_index, step_index = request_ids
        # Deliberately exclude session_id: SIMPLE session strings contain process
        # IDs, while episode/step IDs are stable and shared across paired policies.
        digest.update(f"protocol-id\0{episode_index}\0{step_index}".encode("ascii"))
    elif allow_state_fallback:
        state = np.ascontiguousarray(np.asarray(states, dtype="<f4"))
        digest.update(f"state-bytes\0{state.ndim}\0".encode("ascii"))
        digest.update(",".join(str(v) for v in state.shape).encode("ascii"))
        digest.update(b"\0")
        digest.update(state.tobytes(order="C"))
    else:
        raise ValueError(
            "paired_request_hash requires nonnegative history.episode_index and "
            "history.step_index; the SIMPLE client must send protocol ids")
    return int.from_bytes(digest.digest()[:8], "big") & _MAX_TORCH_SEED


def make_request_generator(device, seed):
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    return generator


def select_camera(image_dict, preferred="rgb_head_stereo_left"):
    """Select the documented SIMPLE camera without depending on dict order."""
    if preferred in image_dict:
        return image_dict[preferred]
    if len(image_dict) == 1:
        return next(iter(image_dict.values()))
    raise KeyError(
        f"camera {preferred!r} is missing; available cameras: {sorted(image_dict)}")


def resolve_normalizer(stats, embedded_state=None, expected_hash=None):
    """Resolve and verify a checkpoint's normalization contract."""
    from experiments.imitation.benchmarks.simple.data import Normalizer

    if embedded_state is None:
        if stats is None:
            raise ValueError(
                "checkpoint has no embedded normalizer; --data-root is required")
        resolved = Normalizer(stats)
    else:
        embedded = Normalizer.from_state_dict(embedded_state)
        if getattr(embedded, "mode", "official") != "official":
            raise ValueError(
                f"checkpoint normalizer mode {embedded.mode!r} is not part of this release")
        if stats is not None:
            external = Normalizer(stats)
            if embedded.contract_hash() != external.contract_hash():
                raise ValueError(
                    "external dataset statistics do not match the checkpoint's embedded "
                    "normalizer; use the training dataset or a byte-equivalent stats contract")
        resolved = embedded
    if expected_hash is not None and resolved.contract_hash() != expected_hash:
        raise ValueError(
            "resolved normalizer does not match config normalizer_contract_hash: "
            f"{resolved.contract_hash()} vs {expected_hash}")
    return resolved


def _diffusion_iters_from_env(raw):
    """SERVE_DIFFUSION_ITERS -> int in [1, 100]. Anything else refuses; nothing falls back."""
    text = raw.strip()
    if not text.isdigit():
        raise ValueError(
            f"SERVE_DIFFUSION_ITERS must be an integer in [1, 100]; got {raw!r}")
    value = int(text)
    if not 1 <= value <= 100:
        raise ValueError(
            f"SERVE_DIFFUSION_ITERS must be an integer in [1, 100]; got {raw!r}")
    return value


def resolve_diffusion_options(diffusion_iters=None, timestep_spacing=None, env=None):
    """Resolve the two sampling options from the CLI/keyword arguments and the environment.

    Explicit arguments take precedence over environment defaults. An invalid
    environment value raises an error before checkpoint loading.
    """
    env = os.environ if env is None else env
    sources = {"diffusion_iters": "default", "timestep_spacing": "default"}
    raw_iters = env.get("SERVE_DIFFUSION_ITERS")
    if raw_iters is not None:
        from_env = _diffusion_iters_from_env(raw_iters)          # refuses before any precedence
        if diffusion_iters is None:
            diffusion_iters, sources["diffusion_iters"] = from_env, "env"
    raw_spacing = env.get("SERVE_TIMESTEP_SPACING")
    if raw_spacing is not None:
        if raw_spacing.strip() not in ("leading", "trailing"):
            raise ValueError("SERVE_TIMESTEP_SPACING must be 'leading' or 'trailing'; "
                             f"got {raw_spacing!r}")
        if timestep_spacing is None:
            timestep_spacing, sources["timestep_spacing"] = raw_spacing.strip(), "env"
    if diffusion_iters is not None and sources["diffusion_iters"] == "default":
        sources["diffusion_iters"] = "cli"
    if timestep_spacing is not None and sources["timestep_spacing"] == "default":
        sources["timestep_spacing"] = "cli"
    return diffusion_iters, timestep_spacing or "leading", sources


def _configure_diffusion_sampling(model, diffusion_iters, timestep_spacing):
    """Override inference steps without changing the checkpoint's noise schedule."""
    if timestep_spacing not in ("leading", "trailing"):
        raise ValueError("timestep_spacing must be 'leading' or 'trailing'")
    if diffusion_iters is not None:
        if (not isinstance(diffusion_iters, int) or isinstance(diffusion_iters, bool)
                or not 1 <= diffusion_iters <= 100):
            raise ValueError("diffusion_iters must be an integer in [1, 100]")
        model.num_diffusion_iters = diffusion_iters
    if diffusion_iters is None and timestep_spacing == "leading":
        return
    served_scheduler = model.noise_scheduler
    served_config = served_scheduler.config
    if served_config.num_train_timesteps != 100:
        raise ValueError(
            "serve diffusion overrides require num_train_timesteps == 100; "
            f"loaded scheduler has {served_config.num_train_timesteps}")
    if timestep_spacing == "trailing":
        from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

        trailing = DDPMScheduler.from_config(served_config, timestep_spacing="trailing")
        if trailing.config.num_train_timesteps != 100:
            raise ValueError(
                "trailing scheduler must preserve num_train_timesteps == 100; "
                f"got {trailing.config.num_train_timesteps}")
        original_alphas = served_scheduler.alphas_cumprod
        trailing_alphas = trailing.alphas_cumprod
        if (original_alphas.shape != trailing_alphas.shape
                or original_alphas.dtype != trailing_alphas.dtype
                or not torch.equal(
                    original_alphas.detach().cpu().contiguous().view(torch.uint8),
                    trailing_alphas.detach().cpu().contiguous().view(torch.uint8))):
            raise ValueError(
                "trailing scheduler alphas_cumprod must be bitwise identical "
                "to the served scheduler")
        model.noise_scheduler = trailing


def validate_training_contract(model, cfg, tuned_binding=None):
    """Verify the recorded training guarantees against the strictly loaded model tensors.

    ``tuned_binding``: a fine-tuned encoder differs from its pretrained
    initialization; the checkpoint then carries the tensor identity of the
    served weights, and the loaded model must match it instead of the
    pretrained binding. Checkpoints that predate run_provenance_version 4 carry
    none of these records.
    """
    from experiments.imitation.benchmarks.simple.provenance import (
        EMA_PARAMETER_POLICY,
        tensor_state_dict_provenance,
    )

    tuning_declared = cfg.get("encoder_tuning", "none") or "none"
    if int(cfg.get("run_provenance_version", 0)) < 4:
        if tuning_declared != "none":
            # Only version-4 trainers write tuned checkpoints; a tuned config
            # without the version marker is damaged, and returning here would
            # skip every tensor-identity check.
            raise ValueError(
                "tuned-encoder checkpoint lacks v4 run provenance; refusing to "
                "serve it without its tensor-binding contract")
        return
    if cfg.get("ema_parameter_policy") != EMA_PARAMETER_POLICY:
        raise ValueError(
            "v4 checkpoint has an invalid frozen-parameter EMA policy: "
            f"{cfg.get('ema_parameter_policy')!r}")

    expected_backend = cfg.get("visual_cross_attention_sdpa_backend")
    actual_backend = getattr(
        getattr(model, "noise_pred_net", None),
        "visual_cross_attention_sdpa_backend", None)
    if expected_backend != actual_backend:
        raise ValueError(
            "v4 visual cross-attention SDPA backend mismatch: "
            f"checkpoint={expected_backend!r}, runtime={actual_backend!r}")

    expected_dino = cfg.get("dino_pretrained_tensor_binding")
    tuning = cfg.get("encoder_tuning", "none") or "none"
    if cfg.get("vis_token_src") == "dinov2":
        backbone = getattr(getattr(model, "visual_encoder", None), "backbone", None)
        if backbone is None:
            raise ValueError("v4 DINO checkpoint reconstructed without a DINO backbone")
        actual_dino = tensor_state_dict_provenance(backbone.state_dict())
        if tuning == "none":
            if expected_dino is None:
                raise ValueError(
                    "v4 DINO checkpoint is missing its pretrained tensor binding")
            if actual_dino != expected_dino:
                raise ValueError(
                    "loaded DINO backbone tensors do not match checkpoint provenance: "
                    f"checkpoint={expected_dino}, runtime={actual_dino}")
        else:
            if tuned_binding is None:
                raise ValueError(
                    "tuned-encoder checkpoint is missing dino_tuned_tensor_binding "
                    "for the served weights")
            if actual_dino != tuned_binding:
                raise ValueError(
                    "loaded tuned DINO tensors do not match checkpoint provenance: "
                    f"checkpoint={tuned_binding}, runtime={actual_dino}")
    elif expected_dino is not None:
        raise ValueError(
            "non-DINO v4 checkpoint unexpectedly declares a DINO tensor binding")


def verify_fitted_normalizer_dataset(dataset, cfg, embedded_state):
    """Recompute a train-split normalizer instead of comparing root metadata."""
    from experiments.imitation.benchmarks.simple.data import (
        Normalizer,
        fit_normalizer_from_episodes,
        normalizer_support_report,
    )

    if embedded_state is None:
        raise ValueError("train-split-normalized checkpoint has no embedded normalizer")
    fitted = fit_normalizer_from_episodes(dataset.episodes)
    embedded = Normalizer.from_state_dict(embedded_state)
    if fitted.contract_hash() != embedded.contract_hash():
        raise ValueError(
            "selected training rows do not reproduce the embedded normalizer: "
            f"{fitted.contract_hash()} vs {embedded.contract_hash()}")
    checks = {
        "normalizer_fit_episodes": len(dataset.episodes),
        "normalizer_fit_rows": sum(len(states) for states, _ in dataset.episodes),
        "normalizer_fit_state_action_fingerprint":
            dataset.state_action_rows_fingerprint(),
        "normalizer_fit_episode_manifest_hash": dataset.episode_manifest_hash(),
        "train_normalizer_support": normalizer_support_report(
            dataset.episodes, fitted),
    }
    for field, actual in checks.items():
        if cfg.get(field) != actual:
            raise ValueError(
                f"selected training rows do not match checkpoint {field}: "
                f"{actual!r} vs {cfg.get(field)!r}")
    return embedded


def verify_train_split_normalizer(data_root, cfg, embedded_state):
    """Load the recorded split from a dataset root and verify its fitted contract."""
    from experiments.imitation.benchmarks.simple.data import PsiG1LeRobotDataset

    # Explicit-subset checkpoints (episode_split_rule explicit_sorted_parquet_indices_train_complement_val_v1)
    # record their training episodes as an index list; their "train" split is exactly that list, not the
    # last-val_frac split, so the list is passed through.
    subset = cfg.get("train_episodes")
    subset_kwargs = {"train_episodes": list(subset)} if isinstance(subset, list) else {}
    fit_indices = cfg.get("normalizer_fit_episode_indices")
    if subset_kwargs and fit_indices is not None and list(fit_indices) != list(subset):
        raise ValueError("config train_episodes and normalizer_fit_episode_indices disagree")
    dataset = PsiG1LeRobotDataset(
        data_root,
        obs_horizon=int(cfg.get("obs_horizon", 1)),
        pred_horizon=int(cfg.get("pred_horizon", 16)),
        load_video=False,
        split=cfg.get("normalizer_fit_split", "train"),
        val_frac=float(cfg.get("val_frac", 0.1)),
        normalize=False,
        pad_tail=bool(cfg.get("pad_tail", True)),
        validate_stats_contract=False,
        **subset_kwargs,
    )
    return verify_fitted_normalizer_dataset(dataset, cfg, embedded_state)


# ----- policy -----
class Policy:
    # Default for policies built with Policy.__new__ (tests).
    _attn_dump = None

    def __init__(self, ckpt_path, data_root=None, device="cuda", *,
                 diffusion_iters=None, timestep_spacing=None, random_init_seed=None, fast_path=None):
        """Load a checkpoint for serving.

        ``random_init_seed`` serves the policy at its initialization instead of
        the trained weights (the "before training" rows of the visual
        sensitivity analysis): the model is built under that seed with the
        pretrained DINOv2 backbone the checkpoint started from.
        """
        from experiments.imitation.benchmarks.simple.fast_path import resolve_fast_path, validate_config
        self._fast_path_enabled, self._fast_path_source = resolve_fast_path(fast_path)
        diffusion_iters, timestep_spacing, self._diffusion_sources = resolve_diffusion_options(
            diffusion_iters, timestep_spacing)
        from experiments.imitation.benchmarks.simple.policy import G1VisuomotorPolicy
        from experiments.imitation.benchmarks.simple.data import load_meta, pad_state, STATE_DIM_RAW
        self.pad_state, self.STATE_DIM_RAW = pad_state, STATE_DIM_RAW
        self.device = torch.device(device)
        # Checkpoints contain tensors plus JSON-like primitives only. Safe loading
        # rejects arbitrary pickle globals and accepts tensor checkpoints from BSP and its backbones.
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = release_config(ck["config"])
        state_norm = cfg.get("state_norm")
        if state_norm != "official":
            raise ValueError(f"checkpoint state_norm {state_norm!r} is not part of this release")
        if self._fast_path_enabled:
            validate_config(cfg)
            if "SERVE_ATTN_DUMP" in os.environ:
                raise ValueError("SERVE_FAST_PATH refuses SERVE_ATTN_DUMP")
        if random_init_seed is not None:
            if (random_init_seed != 2027 or cfg.get("vis_token_src") != "dinov2"
                    or (cfg.get("dino_model") or "dinov2_vits14") != "dinov2_vits14"):
                raise ValueError("random initialization requires seed 2027 and the DINOv2-S/14 backbone")
        backbone = cfg["backbone"]
        needs_root_metadata = cfg.get("normalizer_fit_scope") != "train_split_only"
        meta = (load_meta(data_root) if data_root is not None and needs_root_metadata
                else {})
        self._noise_seed = int(os.environ.get(
            "SERVE_NOISE_SEED", cfg.get("seed", 2026)))
        # Match blank-image intervention assets to the checkpoint's training task.
        self._train_task = (os.path.basename(
            str(cfg.get("data_root") or "").rstrip("/")) or None)
        self._rng_mode = os.environ.get(
            "SERVE_RNG_MODE", cfg.get("serve_rng_mode", "official_stream"))
        if self._rng_mode not in SERVE_RNG_MODES:
            raise ValueError(
                f"SERVE_RNG_MODE must be one of {SERVE_RNG_MODES}, "
                f"got {self._rng_mode!r}")
        fallback_value = os.environ.get(
            "SERVE_PAIRED_ALLOW_STATE_FALLBACK", "0").strip().lower()
        if fallback_value not in ("0", "1", "false", "true", "no", "yes"):
            raise ValueError(
                "SERVE_PAIRED_ALLOW_STATE_FALLBACK must be a boolean, got "
                f"{fallback_value!r}")
        self._paired_allow_state_fallback = fallback_value in ("1", "true", "yes")
        # Server-side protocol ids (opt-in) for the image overrides that need
        # (episode, step) keys (shuffle/shift15/jitter). Off, those modes raise
        # when the client omits ids. On, they are keyed from a per-Policy
        # counter derived from the reset-flag stream, but only when the request
        # carries no valid client ids. The sampling seed never uses them.
        derive_value = os.environ.get(
            "SERVE_DERIVE_PROTOCOL_IDS", "0").strip().lower()
        if derive_value not in ("0", "1", "false", "true", "no", "yes"):
            raise ValueError(
                "SERVE_DERIVE_PROTOCOL_IDS must be a boolean, got "
                f"{derive_value!r}")
        self._derive_protocol_ids = derive_value in ("1", "true", "yes")
        # Per-Policy derivation state; -1 means no episode opened yet.
        self._derive_episode = -1
        self._derive_step = -1
        # The SIMPLE reference server seeds once and then advances a process-global
        # stream. Model construction occurs after seeding, as in the reference server.
        init_seed = self._noise_seed if random_init_seed is None else random_init_seed
        torch.manual_seed(init_seed)
        torch.cuda.manual_seed_all(init_seed)

        if data_root is not None and cfg.get("normalizer_fit_scope") == "train_split_only":
            # Root metadata contains all-episode statistics and must not be
            # compared to a train-only contract. Recompute the recorded split.
            self.normalizer = verify_train_split_normalizer(
                data_root, cfg, ck.get("normalizer_state"))
            if self.normalizer.contract_hash() != cfg.get("normalizer_contract_hash"):
                raise ValueError("recomputed train-split normalizer hash disagrees with config")
        else:
            self.normalizer = resolve_normalizer(
                meta.get("stats_psi0") or meta.get("stats"),
                ck.get("normalizer_state"), cfg.get("normalizer_contract_hash"))
        self.model = G1VisuomotorPolicy(backbone=backbone, device=self.device,
                                obs_horizon=int(cfg.get("obs_horizon", 1)),
                                pred_horizon=int(cfg.get("pred_horizon", 16)),
                                kin_preset=cfg.get("kin_preset"),
                                kin_preset_overrides=cfg.get("kin_preset_overrides"),
                                vis_tokens=bool(cfg.get("vis_tokens", False)),
                                vis_token_src=cfg.get("vis_token_src", "layer4"),
                                # Normal serving loads DINO from the checkpoint.
                                # The initialization instrument starts from pretraining.
                                dino_pretrained=random_init_seed is not None,
                                dino_model=cfg.get("dino_model") or "dinov2_vits14",
                                encoder_tuning=cfg.get("encoder_tuning", "none") or "none",
                                patchpolicy_kwargs=cfg.get("patchpolicy_kwargs"),
                                patchpolicy_raw_tokens=bool(
                                    cfg.get("patchpolicy_raw_tokens", False)),
                                **({"down_dims": tuple(cfg["down_dims"])}
                                   if cfg.get("down_dims") else {}))
        if cfg.get("vis_token_src") == "dinov2":
            expected_ref = cfg.get("dino_hub_ref")
            actual_ref = getattr(self.model.visual_encoder, "hub_ref", None)
            if expected_ref is not None and expected_ref != actual_ref:
                raise ValueError(
                    f"DINOv2 hub source mismatch: checkpoint={expected_ref!r}, "
                    f"runtime={actual_ref!r}")
            expected_digest = cfg.get("dino_source_digest")
            actual_digest = getattr(
                self.model.visual_encoder, "hub_source_digest", None)
            if expected_digest is not None and expected_digest != actual_digest:
                raise ValueError(
                    f"DINOv2 local source digest mismatch: "
                    f"checkpoint={expected_digest!r}, runtime={actual_digest!r}")
        assert self.model.pred_horizon == int(cfg.get("pred_horizon", 16))
        # Trained checkpoints record serve_weights="raw" (the SIMPLE reference
        # serves the raw weights); a config without the field serves the EMA.
        which = cfg.get("serve_weights", "ema")
        use_ema = which != "raw" and bool(ck.get("ema_state_dict"))
        sd = ck["state_dict"] if which == "raw" else (ck.get("ema_state_dict") or ck["state_dict"])
        if random_init_seed is None:
            self.model.load_state_dict(sd, strict=True)
        else:
            which = "random_init"
        tuned_binding = (ck.get("dino_tuned_tensor_binding_ema") if use_ema
                         else ck.get("dino_tuned_tensor_binding"))
        if random_init_seed is not None:
            # At initialization the backbone is the pretrained snapshot the
            # checkpoint records as its starting point.
            tuned_binding = cfg.get("dino_pretrained_tensor_binding")
        validate_training_contract(self.model, cfg, tuned_binding=tuned_binding)
        self.model.eval()
        _configure_diffusion_sampling(self.model, diffusion_iters, timestep_spacing)
        # Serve the full predicted chunk; the SIMPLE client executes every
        # returned step. SERVE_ACT_HORIZON returns fewer steps per query.
        self.model.act_horizon = int(os.environ.get("SERVE_ACT_HORIZON",
                                                    self.model.pred_horizon))
        if not 1 <= self.model.act_horizon <= int(self.model.pred_horizon):
            raise ValueError(
                f"SERVE_ACT_HORIZON must be in [1, {int(self.model.pred_horizon)}], "
                f"got {self.model.act_horizon}")
        self._exec_horizon = int(self.model.act_horizon)
        # Report the DINOv2 attention kernel that runs: fine-tuned encoders run
        # PyTorch SDPA in every block; a frozen encoder runs the hub source's
        # attention, which is xFormers when it is importable.
        dino_kernel = "none"
        if cfg.get("vis_token_src") == "dinov2":
            from backbones.common.vision import _sdpa_attention_forward
            enc = self.model.visual_encoder
            patched = [getattr(block.attn.forward, "__func__", None)
                       is _sdpa_attention_forward
                       for block in enc.backbone.blocks]
            try:
                from dinov2.layers.attention import XFORMERS_AVAILABLE as _xf_ok
            except Exception:
                _xf_ok = None
            unpatched_label = ("xformers" if _xf_ok and not os.environ.get(
                "XFORMERS_DISABLED") else "native-sdpa")
            if all(patched):
                dino_kernel = "sdpa[all]"
            elif not any(patched):
                dino_kernel = f"{unpatched_label}[all]"
            else:
                dino_kernel = "mixed"
        if self._fast_path_enabled:
            from experiments.imitation.benchmarks.simple.fast_path import ServeFastPath
            self.model._serve_fast_path = ServeFastPath(self.model)
        print(f"[serve] loaded {backbone} weights={which} norm={state_norm} "
              f"rng_mode={self._rng_mode} noise_seed={self._noise_seed} "
              f"fast_path={'on' if self._fast_path_enabled else 'off'}[{self._fast_path_source}] "
              f"diffusion_iters={self.model.num_diffusion_iters}"
              f"[{self._diffusion_sources['diffusion_iters']}] "
              f"timestep_spacing={self.model.noise_scheduler.config.timestep_spacing}"
              f"[{self._diffusion_sources['timestep_spacing']}] "
              f"paired_state_fallback={self._paired_allow_state_fallback} "
              f"derive_protocol_ids={self._derive_protocol_ids} "
              f"step={ck.get('step')} "
              f"horizons=cfg{int(cfg.get('act_horizon', 6))}/"
              f"exec{self._exec_horizon}/pred{int(self.model.pred_horizon)} "
              f"dino_kernel={dino_kernel}", flush=True)
        self._init_image_override()
        self._init_attn_dump()

    def _init_attn_dump(self):
        self._attn_dump = None
        if "SERVE_ATTN_DUMP" in os.environ:
            from experiments.imitation.benchmarks.simple.analysis.instrumentation import (
                AttentionDump, DerivedSteps)
            self._attn_dump = AttentionDump(os.environ["SERVE_ATTN_DUMP"], self.model,
                                           self._exec_horizon)
            # Step ids for clients that send no history.step_index.
            self._derived_steps = DerivedSteps()

    def _init_image_override(self):
        """Resolve the serve-time image override from the environment.

        Read once at load, so an unknown mode or an unreadable asset fails the
        server start instead of the first /act query mid-episode.
        """
        from experiments.imitation.benchmarks.simple.analysis.image_override import ImageOverride
        self._image_override = ImageOverride.from_env(
            expected_task=getattr(self, "_train_task", None))
        self._image_override_last = None
        rec = (self._image_override.describe() if self._image_override is not None
               else {"mode": "none", "asset_path": None, "asset_sha256": None,
                     "seed": None})
        print(f"[serve] image_override={rec['mode']} "
              f"asset={rec['asset_path'] or '-'} "
              f"asset_sha256={rec['asset_sha256'] or '-'} "
              f"seed={'-' if rec['seed'] is None else rec['seed']}", flush=True)

    # Per-session state maps, LRU-bounded (dict insertion order == recency;
    # _store_put refreshes on every write and trims on every insert).
    _SESSION_STORES = ("_image_override_first_frame",)
    _SESSION_LRU_MAX = 64

    def _session_store(self, name):
        store = getattr(self, name, None)
        if store is None:                 # stub-built policies (tests) lazily init
            store = {}
            setattr(self, name, store)
        return store

    def _store_put(self, name, session, value):
        """Write with recency refresh and trim after insert (a true 64 cap).

        Trimming on every insert (not only on reset) bounds clients that never
        send reset; pop-before-set refreshes recency so a long-lived session is
        never the eviction victim of a busy serve.
        """
        store = self._session_store(name)
        store.pop(session, None)
        store[session] = value
        while len(store) > self._SESSION_LRU_MAX:
            store.pop(next(iter(store)))

    def _peek_derived_ids(self, reset):
        """Peek the next per-Policy protocol-id (episode, step); PURE, no mutation.

        Pure function of the reset-flag stream (the SERVE_DERIVE_PROTOCOL_IDS
        path): the first reset opens episode 0 at step 0, every later reset opens
        the next episode at step 0, and every non-reset request advances the step
        within the current episode. A stream that opens without a reset is treated
        as episode 0, step 0. Called once per id-needing /act (independently of
        whether the request also carries client ids), so the derived value stays a
        stable function of ordering and reset flags alone. getattr keeps
        stub-built policies (tests) on a lazy -1/-1 start.

        This is a pure PEEK: it READS self._derive_episode/_derive_step but never
        assigns them back. The counter is committed after inference at the
        session-state commit point, so a request that fails before that point
        consumes no id and a client retry recomputes the same peek from the
        same base.
        """
        episode = getattr(self, "_derive_episode", -1)
        step = getattr(self, "_derive_step", -1)
        if reset:
            episode = 0 if episode < 0 else episode + 1
            step = 0
        elif episode < 0:
            episode, step = 0, 0
        else:
            step += 1
        return episode, step

    @torch.no_grad()
    def act(self, image_dict, state_dict, history=None):
        fast = getattr(self.model, "_serve_fast_path", None)
        if fast is None:
            return self._act(image_dict, state_dict, history)
        if not fast.lock.acquire(blocking=False):
            raise RuntimeError("SERVE_FAST_PATH refuses concurrent act calls; use sequential requests")
        try:
            fast.validate_scheduler(self.model)
            return self._act(image_dict, state_dict, history)
        finally:
            fast.lock.release()

    def _act(self, image_dict, state_dict, history=None):
        attn_dump = self._attn_dump
        if attn_dump is not None:
            from experiments.imitation.benchmarks.simple.analysis.instrumentation import request_record
            # Fail before reset/recency touches or sampling. Ids missing from the
            # history come from the dump's own DerivedSteps (peeked here,
            # committed below once the returned rows exist), never from
            # SERVE_DERIVE_PROTOCOL_IDS, and never reach sampling.
            instrument_request = request_record(history, derived=self._derived_steps)
        # episode boundary: client sends history={'reset': True,...} on the first query
        session = (history or {}).get("session_id", "default")
        if history and history.get("reset"):
            # Per-session eviction: other sessions keep their state.
            for store_name in self._SESSION_STORES:
                store = getattr(self, store_name, None)
                if store is not None:
                    store.pop(session, None)
        else:
            # Recency touch: dict insertion order is the eviction order, and
            # plain assignment does not refresh it, so a long-running episode
            # would otherwise be evicted while live.
            for store_name in self._SESSION_STORES:
                store = getattr(self, store_name, None)
                if store and session in store:
                    store[session] = store.pop(session)
        # image: take the single egocentric frame (H,W,3) -> (1,1,3,H,W)
        img = np.asarray(select_camera(image_dict))
        if img.ndim == 4:  # (T,H,W,3) -> last
            img = img[-1]
        override = getattr(self, "_image_override", None)  # None on stub policies
        # Derived protocol ids, committed only after get_action succeeds (see
        # the commit point below). None unless SERVE_DERIVE_PROTOCOL_IDS is on
        # and a stochastic override is active, so the counter otherwise never moves.
        pending_derived = None
        if override is not None:
            # The override replaces the raw uint8 frame the client sent, before
            # any scaling, so every later preprocessing stage is unchanged.
            apply_history = history
            if override.mode in serve_image_override.STOCHASTIC_MODES:
                # id-needing modes only (shuffle/shift15/jitter). Real client ids
                # win; the derived counter is the fallback. Derived ids go only
                # into a copy of the history, so the history that the
                # sampling-seed path reads is unchanged.
                if getattr(self, "_derive_protocol_ids", False):
                    episode, step = self._peek_derived_ids(
                        bool(history and history.get("reset")))
                    derived = (episode, step)
                    # The counter tracks the position in the id-needing /act
                    # stream, whether or not the client also sent ids.
                    pending_derived = (episode, step)
                else:
                    derived = None
                episode, step, source = serve_image_override.resolve_protocol_ids(
                    history, derived)
                if source == "derived":
                    apply_history = dict(history or {})
                    apply_history["episode_index"] = episode
                    apply_history["step_index"] = step
                if source != "absent":
                    # One line per /act. "absent" is left to override.apply,
                    # which refuses the request. A closed stdout must not turn a
                    # served request into a 500.
                    try:
                        print(f"[serve] protocol_ids source={source} "
                              f"episode={episode} step={step} mode={override.mode}",
                              flush=True)
                    except OSError:
                        pass
            img, self._image_override_last = override.apply(
                img, apply_history,
                store_get=lambda: self._session_store(
                    override.STORE_NAME).get(session),
                store_put=lambda value: self._store_put(
                    override.STORE_NAME, session, value))
        # explicit dtype scaling (SIMPLE's ToDtype(float32, scale=True) semantics)
        img = img.astype(np.float32) / 255.0 if img.dtype == np.uint8 else img.astype(np.float32)
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None, None]  # (1,1,3,H,W)
        # state: (1,32) raw -> normalized (32) -> pad 36 -> (1,1,36)
        states = np.asarray(state_dict["states"], dtype=np.float32)
        if states.ndim == 1:
            states = states[None]
        if self._rng_mode == "paired_request_hash":
            sampling_seed = derive_request_seed(
                self._noise_seed, history, states,
                allow_state_fallback=self._paired_allow_state_fallback)
            sampling_generator = make_request_generator(self.device, sampling_seed)
        else:
            # The SIMPLE reference protocol: one seeded process-global stream
            # advances across requests. This is not cross-architecture paired noise.
            sampling_seed = None
            sampling_generator = None
        sn = self.normalizer.norm_state(states[:, : self.STATE_DIM_RAW])
        sn = self.pad_state(sn)[None]                                   # (1,1,36)
        obs = {"image": t.to(self.device), "state": torch.from_numpy(sn).to(self.device)}
        kw = ({"generator": sampling_generator}
              if sampling_generator is not None else {})
        if attn_dump is None:
            act = self.model.get_action(obs, **kw)[0].cpu().numpy()    # (n,36) normalized
        else:
            with attn_dump.capture(self.model) as final_state:
                act = self.model.get_action(obs, **kw)[0].cpu().numpy()
        # --- session-state commit point: everything below runs only after a
        # successful prediction, so a failed request and its retry see the
        # same state. ---
        if pending_derived is not None:
            # The only place the protocol-id counter is written.
            self._derive_episode, self._derive_step = pending_derived
        raw = self.normalizer.denorm_action(act).astype(np.float32)    # (n,36) raw
        if attn_dump is not None:
            self._derived_steps.commit(instrument_request, len(raw))
        logp = os.environ.get("SERVE_LOG_ACTIONS")
        if logp:
            import json as _json
            with open(logp, "a") as f:
                f.write(_json.dumps({"state": states[0].tolist(),
                                     "rng_mode": self._rng_mode,
                                     "sampling_seed": sampling_seed,
                                     "image_override": (
                                         override.record(self._image_override_last)
                                         if override is not None else None),
                                     "action": raw.tolist()}) + "\n")
        if attn_dump is not None:
            # A dump failure returns 500 but keeps the committed state (and the
            # live sampling stream has advanced): a retry is a new request.
            attn_dump.write(self.model, obs, final_state, act, raw, instrument_request)
        return raw


def build_app(policy, health_token=None):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    app = FastAPI()
    if health_token is None:
        health_token = os.environ.get("SERVE_HEALTH_TOKEN", "")

    @app.get("/health")
    def health():
        # Evaluation drivers generate a fresh token for every child launch and
        # require this exact value before sending any policy requests.  This
        # prevents a healthy-but-stale server already bound to the same port
        # from being mistaken for the process that the driver just started.
        return {"status": "ok", "launch_token": health_token}

    @app.post("/act")
    async def act(request: Request):
        payload = await request.json()
        try:
            image, state, _instr, history, _ds = deserialize_request(payload)
            action = policy.act(image, state, history=history)
            return JSONResponse(serialize_response(action, 0.0))
        except Exception as e:
            import traceback; traceback.print_exc()
            # As in the SIMPLE reference server, an error surfaces to the client
            # (which raises) instead of degrading into zero actions.
            return JSONResponse(content={"error": str(e)}, status_code=500)

    return app


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument(
        "--data-root", default=None,
        help="dataset root for checkpoints without an embedded normalizer, or to "
             "verify an embedded one; '-' or '' mean absent")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=21000)
    ap.add_argument(
        "--diffusion-iters", type=int, default=None,
        help="inference steps (1..100); default leaves the loaded model unchanged, or "
             "SERVE_DIFFUSION_ITERS")
    ap.add_argument(
        "--timestep-spacing", choices=("leading", "trailing"), default=None,
        help="inference timestep spacing (default: leading, or SERVE_TIMESTEP_SPACING)")
    ap.add_argument("--fast-path", action="store_true", default=None,
                    help="serve BSP through the CUDA-graph fast path (default off, or "
                         "SERVE_FAST_PATH=1)")
    a = ap.parse_args(argv)
    if a.data_root in ("-", ""):
        a.data_root = None
    import os
    # Refuse a bad SERVE_DIFFUSION_ITERS / SERVE_TIMESTEP_SPACING before the checkpoint loads.
    # Policy resolves them again and labels each value's source in its banner.
    resolve_diffusion_options(a.diffusion_iters, a.timestep_spacing)
    from experiments.imitation.benchmarks.simple.fast_path import resolve_fast_path
    resolve_fast_path(a.fast_path)
    fast_options = {} if a.fast_path is None else {"fast_path": a.fast_path}
    policy = Policy(a.ckpt, os.path.expanduser(a.data_root) if a.data_root else None,
                    diffusion_iters=a.diffusion_iters, timestep_spacing=a.timestep_spacing,
                    **fast_options)
    import uvicorn
    uvicorn.run(build_app(policy), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
