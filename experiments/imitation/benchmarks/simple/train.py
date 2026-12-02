"""Train BSP or a baseline on one SIMPLE demonstration dataset.

The trainer learns a DDPM denoiser over action chunks and stores the model
configuration and the observation and action normalizer in each checkpoint.
See ``experiments/imitation/benchmarks/simple/README.md`` for the paper's
recipes and for serving.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from backbones.bsp.denoiser import VISUAL_CROSS_ATTENTION_SDPA_BACKEND
from backbones.bsp.schema import BSP_BACKBONE, canonical_backbone
from backbones.common.paths import REPO_ROOT
from experiments.imitation.policy.ema import EMA, EMA_MAX_DECAY, EMA_MIN_DECAY
from experiments.imitation.benchmarks.simple.data import (
    EPISODE_SPLIT_RULE,
    EXPLICIT_EPISODE_SPLIT_RULE,
    NORMALIZER_FIT_ALGORITHM,
    Normalizer,
    PsiG1LeRobotDataset,
    fit_normalizer_from_episodes,
    normalizer_support_report,
    load_train_episodes,
)
from experiments.imitation.benchmarks.simple.policy import G1VisuomotorPolicy
from experiments.imitation.benchmarks.simple.provenance import (
    EMA_PARAMETER_POLICY,
    canonical_json_sha256,
    file_artifact_provenance,
    invocation_provenance,
    runtime_environment_provenance,
    source_worktree_provenance,
    tensor_state_dict_provenance,
)
from experiments.imitation.benchmarks.simple.run_config import release_config


_MAX_TORCH_SEED = (1 << 63) - 1
RNG_SCHEME = "sha256-v1"
RUN_PROVENANCE_VERSION = 4
BACKBONES = (BSP_BACKBONE, "rodrigues", "unet", "patchpolicy")
KINEMATIC_BACKBONES = (BSP_BACKBONE, "rodrigues")
CONCRETE_TORSO_CONTRACT_MODES = frozenset({
    "command_history", "sonic_current_waist"})
# Run-config fields that a warm start must reproduce exactly.
WARM_START_SEMANTIC_FIELDS = (
    "backbone",
    "obs_horizon",
    "pred_horizon",
    "act_horizon",
    "image_size",
    "state_norm",
    "kin_preset",
    "routing_action_map",
    "vis_tokens",
    "vis_token_src",
    "visual_cross_attention_sdpa_backend",
    "dino_hub_ref",
    "dino_source_digest",
    "dino_pretrained_tensor_binding",
    "ema_parameter_policy",
)
VAL_FRAC = 0.1
OPTIMIZER_BETAS = (0.95, 0.999)
OPTIMIZER_EPS = 1e-8
LR_SCHEDULER_NUM_CYCLES = 0.5
EMA_USE_WARMUP = False
EMA_UPDATE_AFTER_STEP = 0
DINO_MODEL = "dinov2_vits14"
PATCHPOLICY_FLAGS = ("patchpolicy_n_layer", "patchpolicy_n_head", "patchpolicy_n_emb",
                     "patchpolicy_p_drop_emb", "patchpolicy_p_drop_attn")


def derive_rng_seed(base_seed, stream_name):
    """Derive a stable stream seed without Python's process-randomized hash()."""
    payload = f"g1-vision-train/{RNG_SCHEME}\0{int(base_seed)}\0{stream_name}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & _MAX_TORCH_SEED


def seeded_generator(seed, device="cpu"):
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    return generator


def validate_combined_torso_contracts(train_modes, validation_modes):
    """Reject a train/validation union that mixes the two torso-state meanings.

    ``ambiguous`` episodes satisfy both contracts and establish neither, so they
    never cause a rejection on their own.
    """
    all_modes = sorted({
        mode for mode in list(train_modes) + list(validation_modes)
        if mode is not None
    })
    concrete = sorted(set(all_modes) & CONCRETE_TORSO_CONTRACT_MODES)
    if len(concrete) > 1:
        raise ValueError(
            f"train/validation union mixes concrete torso contracts {concrete}")
    return all_modes


def _checkpoint_bound_normalizer_hash(payload):
    config = payload.get("config") if isinstance(payload, dict) else None
    configured = config.get("normalizer_contract_hash") \
        if isinstance(config, dict) else None
    embedded_state = payload.get("normalizer_state") if isinstance(payload, dict) else None
    embedded = None
    if embedded_state is not None:
        embedded = Normalizer.from_state_dict(embedded_state).contract_hash()
    if configured is not None and embedded is not None and configured != embedded:
        raise ValueError(
            "initialization checkpoint config and embedded normalizer disagree: "
            f"{configured} != {embedded}")
    return configured or embedded


def validate_warm_start_contract(
        payload, artifact, *, expected_config, expected_normalizer_hash,
        expected_dataset_fingerprint, expected_start_step,
        allow_mismatch=False, optional_field_defaults=None):
    """Validate and describe the checkpoint used to initialize training.

    ``expected_config`` holds the fields the source must reproduce. Fields in
    ``optional_field_defaults`` join it only when the current run sets them away
    from their default, so a source written before such a field existed (and
    therefore used its default) continues without an override; the source's
    value is still compared with the default, in both directions.
    """
    raw_config = payload.get("config")
    if not isinstance(raw_config, dict):
        raw_config = {}
    source_config = release_config(raw_config) if raw_config else {}
    source_step = payload.get("step")
    source_normalizer_hash = _checkpoint_bound_normalizer_hash(payload)
    source_dataset_fingerprint = payload.get(
        "dataset_fingerprint", source_config.get("dataset_fingerprint"))
    semantic_mismatches = {}
    missing_semantic_fields = []
    for field in expected_config:
        if field not in source_config:
            missing_semantic_fields.append(field)
        elif source_config[field] != expected_config[field]:
            semantic_mismatches[field] = {
                "source": source_config[field], "requested": expected_config[field]}
    # A recorded None stands for the default only for fields whose default is
    # None and for the DINO fields, which non-DINO runs record as None. For any
    # other field None is damage, e.g. encoder_tuning: null on a tuned checkpoint.
    nullable_fields = {
        field for field, default in (optional_field_defaults or {}).items()
        if default is None} | {"dino_model", "dino_pretrained_at_init"}
    for field, default in (optional_field_defaults or {}).items():
        if field in expected_config:
            continue                       # already compared above
        source_value = source_config.get(field, default)
        if source_value is None and field in nullable_fields:
            source_value = default
        if source_value != default:
            semantic_mismatches[field] = {
                "source": source_value, "requested": default}
    contract_issues = {}
    if source_normalizer_hash is None:
        contract_issues["normalizer_contract_hash"] = "missing"
    elif source_normalizer_hash != expected_normalizer_hash:
        contract_issues["normalizer_contract_hash"] = {
            "source": source_normalizer_hash,
            "requested": expected_normalizer_hash,
        }
    if source_dataset_fingerprint is None:
        contract_issues["dataset_fingerprint"] = "missing"
    elif source_dataset_fingerprint != expected_dataset_fingerprint:
        contract_issues["dataset_fingerprint"] = {
            "source": source_dataset_fingerprint,
            "requested": expected_dataset_fingerprint,
        }
    if expected_start_step > 0 and source_step != expected_start_step:
        contract_issues["source_step"] = {
            "source": source_step, "requested_start_step": expected_start_step}
    has_issues = bool(
        semantic_mismatches or missing_semantic_fields or contract_issues)
    if has_issues and not allow_mismatch:
        raise ValueError(
            "initialization checkpoint is not a verified continuation contract: "
            f"semantic_mismatches={semantic_mismatches}, "
            f"missing_semantic_fields={missing_semantic_fields}, "
            f"contract_issues={contract_issues}. Use "
            "--allow-init-contract-mismatch to initialize from it anyway")
    return {
        **artifact,
        "source_step": source_step,
        "source_config_sha256": (
            canonical_json_sha256(raw_config) if raw_config else None),
        "source_normalizer_contract_hash": source_normalizer_hash,
        "source_dataset_fingerprint": source_dataset_fingerprint,
        "semantic_mismatches": semantic_mismatches,
        "missing_semantic_fields": missing_semantic_fields,
        "contract_issues": contract_issues,
        "contract_status": (
            "verified_exact" if not has_issues else "explicit_mismatch_override"),
        "mismatch_override_used": bool(has_issues and allow_mismatch),
    }


def verify_artifact_unchanged(path, process_start_artifact):
    """Fail if an initialization file changed before or during deserialization."""
    current = file_artifact_provenance(path)
    if current != process_start_artifact:
        raise RuntimeError(
            "initialization artifact changed after process-start hashing: "
            f"start={process_start_artifact}, loaded={current}")
    return current


def dino_backbone_tensor_binding(model):
    """Return the exact loaded DINO backbone tensor identity, when present."""
    visual_encoder = getattr(model, "visual_encoder", None)
    backbone = getattr(visual_encoder, "backbone", None)
    if backbone is None:
        return None
    return tensor_state_dict_provenance(backbone.state_dict())


def verify_dino_backbone_tensor_binding(model, expected, *, artifact):
    """Fail if a frozen DINO backbone differs from its initialized bytes."""
    if expected is None:
        return None
    actual = dino_backbone_tensor_binding(model)
    if actual != expected:
        raise RuntimeError(
            f"{artifact} DINO backbone tensors changed from initialization: "
            f"expected={expected}, actual={actual}")
    return actual


def make_lr_scheduler(optimizer, warmup_steps, num_training_steps):
    """Construct the cosine schedule used by :func:`main`."""
    from diffusers.optimization import get_cosine_schedule_with_warmup
    return get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(warmup_steps),
        num_training_steps=int(num_training_steps),
        num_cycles=LR_SCHEDULER_NUM_CYCLES,
    )


def validation_batch_size(args):
    # An explicit training subset or a holdout validates with batches of 16.
    if getattr(args, "train_episodes", None) is not None:
        return 16
    return int(args.batch_size) if not args.no_holdout else 16


def visual_cross_attention_scope(backbone, vis_tokens):
    """Name the attention calls that run under the deterministic SDPA backend."""
    if not vis_tokens:
        return None, None
    backbone = canonical_backbone(backbone)
    scope = {
        "unet": "ConditionalUnet1DXAttn.vis_xattn_only",
        # the whole decoder call (self- and cross-attention) is pinned
        "patchpolicy": "PatchPolicyTransformer.decoder_all_attention",
    }.get(backbone, "BodySchemaDenoiser.vis_xattn_only")
    return VISUAL_CROSS_ATTENTION_SDPA_BACKEND, scope


def build_run_provenance(args, *, train_split, val_split, precision, img_aug):
    """Return the optimization and data-loop controls of a run.

    These fields are kept apart from the model reconstruction keys in
    ``config``. All values are JSON primitives, so the same dictionary is
    written to ``run_config.json`` and embedded in checkpoints.
    """
    # ``smoke`` is an absolute global-step target, not an additional step count.
    # This mirrors ``while step < stop_step`` below, including warm-started runs.
    stop_step = int(args.smoke) if int(args.smoke) > 0 else int(args.max_steps)
    steps_requested = max(0, stop_step - int(args.start_step))
    checkpoint_period = int(args.ckpt_every)
    periodic_events = 0 if checkpoint_period <= 0 else max(
        0, stop_step // checkpoint_period - int(args.start_step) // checkpoint_period)
    val_workers = 0 if int(args.num_workers) == 0 else max(1, int(args.num_workers) // 2)
    val_batch_size = validation_batch_size(args)
    visual_sdpa_backend, visual_sdpa_scope = visual_cross_attention_scope(
        getattr(args, "backbone", None), bool(getattr(args, "vis_tokens", False)))
    return {
        "run_provenance_version": RUN_PROVENANCE_VERSION,
        "requested_max_steps": int(args.max_steps),
        "requested_max_steps_semantics": (
            "scheduler_horizon_and_default_absolute_global_step_target"),
        "start_step": int(args.start_step),
        "start_step_semantics": "initial_absolute_global_optimizer_step",
        "stop_step": stop_step,
        "stop_step_semantics": "requested_absolute_global_optimizer_step_target",
        "smoke": int(args.smoke),
        "smoke_semantics": "absolute_global_step_target_when_positive",
        "optimizer_steps_requested_this_invocation": steps_requested,
        "batch_size": int(args.batch_size),
        "validation_batch_size": val_batch_size,
        **({"val_batch_size": val_batch_size}
           if getattr(args, "train_episodes", None) is not None else {}),
        "grad_accum": int(args.grad_accum),
        "eff_batch": int(args.batch_size) * int(args.grad_accum),
        "train_split": str(train_split),
        "val_split": str(val_split),
        "no_holdout": bool(args.no_holdout),
        "val_frac": VAL_FRAC,
        "train_shuffle": True,
        "train_drop_last": True,
        "val_shuffle": False,
        "val_drop_last": False,
        "train_num_workers": int(args.num_workers),
        "val_num_workers": val_workers,
        "num_workers": int(args.num_workers),
        "train_cache_video_ram": not bool(args.no_cache_ram),
        "val_cache_video_ram": False,
        "cache_video_ram": not bool(args.no_cache_ram),
        "train_persistent_workers": int(args.num_workers) > 0,
        "val_persistent_workers": val_workers > 0,
        "train_prefetch_factor": 2 if int(args.num_workers) > 0 else None,
        "val_prefetch_factor": 2 if val_workers > 0 else None,
        "train_pin_memory": True,
        "val_pin_memory": True,
        "optimizer": "AdamW",
        "optimizer_betas": list(OPTIMIZER_BETAS),
        "optimizer_eps": OPTIMIZER_EPS,
        "weight_decay": float(args.weight_decay),
        "warmup_steps": int(args.warmup_steps),
        "lr_scheduler": "cosine_with_warmup",
        "lr_scheduler_num_training_steps": int(args.max_steps),
        "lr_scheduler_num_cycles": LR_SCHEDULER_NUM_CYCLES,
        "lr_scheduler_fast_forward_steps": int(args.start_step),
        "lr_scheduler_resume_method": "step_call_fast_forward_not_state_restore",
        "lr_scheduler_step_order": "optimizer_step_then_scheduler_step",
        "max_grad_norm": float(args.max_grad_norm),
        "gradient_clipping_enabled": float(args.max_grad_norm) > 0,
        "val_every": int(args.val_every),
        "val_batches": int(args.val_batches),
        "ckpt_every": int(args.ckpt_every),
        "log_every": int(args.log_every),
        "periodic_checkpoint_events_requested": periodic_events,
        "ema_copy_on_periodic_checkpoint_flag": bool(args.ema_copy_on_save),
        "ema_copy_events_requested": (
            periodic_events if args.ema_copy_on_save else 0),
        "ema_copy_timing": "after_periodic_checkpoint_serialization_only",
        "periodic_checkpoint_serializes_before_ema_copy": True,
        "ema_copy_applies_to_final_nonperiodic_save": False,
        "ema_use_warmup": EMA_USE_WARMUP,
        "ema_update_after_step": EMA_UPDATE_AFTER_STEP,
        "ema_max_decay": EMA_MAX_DECAY,
        "ema_min_decay": EMA_MIN_DECAY,
        "ema_decay_schedule": "first_zero_then_clamped_(1+step)/(10+step)",
        "ema_update_step_indexing": "preincrement_absolute_zero_based_step",
        "ema_parameter_policy": EMA_PARAMETER_POLICY,
        "ema_trainable_parameters_averaged": True,
        "ema_frozen_parameters_exact_copied": True,
        "ema_buffers_exact_copied": True,
        "visual_cross_attention_sdpa_backend": visual_sdpa_backend,
        "visual_cross_attention_sdpa_scope": visual_sdpa_scope,
        "visual_cross_attention_deterministic": (
            True if visual_sdpa_backend is not None else None),
        "img_aug": bool(img_aug),
        "train_augmentation": bool(img_aug),
        "validation_augmentation": bool(img_aug),
        "train_crop_mode": "center",
        "validation_crop_mode": "center",
        "validation_network_mode": "eval",
        "validation_data_iterator_reset_each_call": True,
        "validation_rows_repeat_each_call": True,
        "validation_rng_state_reset_each_call": False,
        "validation_augmentation_rng_stateful_across_calls": True,
        "validation_diffusion_rng_stateful_across_calls": True,
        "validation_worker_rng_stateful_across_calls": True,
        "precision": str(precision),
        "device": str(args.device),
        "init_from": args.init_from,
        "allow_init_contract_mismatch": bool(
            getattr(args, "allow_init_contract_mismatch", False)),
        "checkpoint_contains_optimizer_state": False,
        "checkpoint_contains_scheduler_state": False,
        "checkpoint_contains_rng_state": False,
        "checkpoint_contains_ema_state": True,
        "optimizer_state_restored": False,
        "lr_scheduler_state_restored": False,
        "sampler_state_restored": False,
        "named_rng_state_restored": False,
        "resume_capability": "warm_start_only",
        "deterministic_algorithms": True,
        "deterministic_warn_only": True,
        "cudnn_benchmark": False,
    }


def make_dataset(root, split, obs_horizon, pred_horizon, image_size, cache_ram,
                 pad_tail=True, normalize=True, validate_stats_contract=True,
                 train_episodes=None):
    subset_kwargs = {} if train_episodes is None else {"train_episodes": train_episodes}
    return PsiG1LeRobotDataset(
        root, obs_horizon=obs_horizon, pred_horizon=pred_horizon,
        load_video=True, image_size=image_size, video_key="egocentric",
        cache_video_ram=cache_ram, split=split, val_frac=VAL_FRAC, normalize=normalize,
        pad_tail=pad_tail, validate_stats_contract=validate_stats_contract,
        **subset_kwargs,
    )


def make_data_loader(ds, batch_size, num_workers, shuffle, drop_last,
                     shuffle_generator=None, worker_generator=None):
    if shuffle:
        if shuffle_generator is None or shuffle_generator.device.type != "cpu":
            raise ValueError("shuffle_generator must be an explicit CPU generator")
        sampler = RandomSampler(ds, generator=shuffle_generator)
    else:
        sampler = None
    if worker_generator is None or worker_generator.device.type != "cpu":
        raise ValueError("worker_generator must be an explicit CPU generator")
    return DataLoader(
        ds, batch_size=batch_size, shuffle=False, sampler=sampler, num_workers=num_workers,
        pin_memory=True, drop_last=drop_last,
        generator=worker_generator,
        persistent_workers=(num_workers > 0),
        # Full-resolution batches are large: workers * prefetch * batch must fit
        # in shared memory.
        prefetch_factor=(2 if num_workers > 0 else None),
    )


def bind_split_normalizers(train_ds, val_ds, *, no_holdout):
    """Bind the train and validation datasets to one normalizer.

    Training on all episodes uses the dataset's released statistics. With an
    episode holdout the normalizer is refit on training rows only, and
    validation receives a copy of that exact contract. Call this before
    constructing DataLoaders.
    """
    if no_holdout:
        if train_ds.normalizer is None or val_ds.normalizer is None:
            raise RuntimeError("training on all episodes requires the dataset statistics")
        if train_ds.normalizer.contract_hash() != val_ds.normalizer.contract_hash():
            raise ValueError("train and validation metadata normalizer contracts differ")
        scope = "metadata_all_episodes"
        fit_split = "all"
        fit_algorithm = "dataset_metadata"
        fit_input_dtype = None
        fit_reduction_dtype = None
        fit_contract_dtype = "float32"
        fit_ddof = None
        validation_excluded = False
    else:
        fitted = fit_normalizer_from_episodes(train_ds.episodes)
        train_ds.normalizer = fitted
        val_ds.normalizer = Normalizer.from_state_dict(fitted.state_dict())
        scope = "train_split_only"
        fit_split = "train"
        fit_algorithm = NORMALIZER_FIT_ALGORITHM
        fit_input_dtype = "float32"
        fit_reduction_dtype = "float64"
        fit_contract_dtype = "float32"
        fit_ddof = 0
        validation_excluded = True
    if train_ds.normalizer.contract_hash() != val_ds.normalizer.contract_hash():
        raise ValueError("train and validation normalizer contracts differ")
    # Training rows must be within the fitted bounds. Validation rows may lie
    # outside them; that is recorded rather than hidden.
    train_ds._validate_observed_bounds()
    train_support = normalizer_support_report(train_ds.episodes, train_ds.normalizer)
    validation_support = normalizer_support_report(val_ds.episodes, val_ds.normalizer)
    fit_rows = sum(len(states) for states, _ in train_ds.episodes)
    return {
        "normalizer_fit_contract_version": 1,
        "normalizer_fit_scope": scope,
        "normalizer_fit_split": fit_split,
        "normalizer_fit_episodes": len(train_ds.episodes),
        "normalizer_fit_rows": fit_rows,
        "normalizer_fit_algorithm": fit_algorithm,
        "normalizer_fit_input_dtype": fit_input_dtype,
        "normalizer_fit_reduction_dtype": fit_reduction_dtype,
        "normalizer_fit_contract_dtype": fit_contract_dtype,
        "normalizer_fit_ddof": fit_ddof,
        "normalizer_fit_state_action_fingerprint":
            train_ds.state_action_rows_fingerprint(),
        "normalizer_fit_episode_manifest_hash": train_ds.episode_manifest_hash(),
        "episode_split_rule": EPISODE_SPLIT_RULE,
        "validation_excluded_from_normalizer_fit": validation_excluded,
        "train_normalizer_support": train_support,
        "validation_normalizer_support": validation_support,
    }


def batch_to_obs(batch, device):
    obs = {"image": batch["image"].to(device, non_blocking=True),      # (B,oh,3,H,W)
           "state": batch["obs_state"].to(device, non_blocking=True)}  # (B,oh,36)
    action = batch["action"].to(device, non_blocking=True)             # (B,ph,36)
    return obs, action


@torch.no_grad()
def validate(model, val_dl, device, max_batches, diffusion_generator,
             augmentation_generator):
    model.eval()
    tot, n = 0.0, 0
    for i, batch in enumerate(val_dl):
        if i >= max_batches:
            break
        obs, action = batch_to_obs(batch, device)
        # Validation applies the training color jitter (as the SIMPLE reference
        # pipeline does) with the network in eval mode, from its own
        # augmentation and diffusion streams.
        tot += model.compute_loss(
            obs, action,
            augmentation_generator=augmentation_generator,
            diffusion_generator=diffusion_generator,
            apply_augmentation=model.img_aug).item()
        n += 1
    model.train()
    return tot / max(1, n)


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_json(path, value) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_raw = tempfile.mkstemp(
        prefix=f".{destination.name}.tmp-", dir=destination.parent)
    temporary = Path(temporary_raw)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        _fsync_directory(destination.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def atomic_torch_save(path, value) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_raw = tempfile.mkstemp(
        prefix=f".{destination.name}.tmp-", dir=destination.parent)
    temporary = Path(temporary_raw)
    try:
        with os.fdopen(descriptor, "w+b") as handle:
            torch.save(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        _fsync_directory(destination.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def save_ckpt(path, model, ema, step, cfg, *, normalizer_state=None,
              dataset_fingerprint=None, dataset_fingerprint_scope=None):
    tuning = cfg.get("encoder_tuning", "none") or "none"
    expected_dino = cfg.get("dino_pretrained_tensor_binding")
    tuned_binding = tuned_binding_ema = None
    if tuning == "none":
        # A frozen DINO backbone must keep its initialized bytes.
        verify_dino_backbone_tensor_binding(
            model, expected_dino, artifact="live checkpoint")
        if ema is not None:
            verify_dino_backbone_tensor_binding(
                ema.shadow, expected_dino, artifact="EMA checkpoint")
    else:
        # A fine-tuned encoder moves. Record the realized tensor identities so
        # serving can verify them; cfg keeps the binding of the initialization.
        tuned_binding = dino_backbone_tensor_binding(model)
        if ema is not None:
            tuned_binding_ema = dino_backbone_tensor_binding(ema.shadow)
    provenance_start = cfg.get("start_step")
    executed_this_invocation = None if provenance_start is None else max(
        0, int(step) - int(provenance_start))
    atomic_torch_save(path, {
        "config": cfg,
        "state_dict": model.state_dict(),
        "ema_state_dict": ema.state_dict() if ema is not None else None,
        "step": step,
        # ``step`` is the absolute global optimizer step; this counts the
        # updates of this invocation, which differ for a warm start.
        "optimizer_steps_executed_this_invocation": executed_this_invocation,
        "normalizer_state": normalizer_state,
        "dataset_fingerprint": dataset_fingerprint,
        "dataset_fingerprint_scope": dataset_fingerprint_scope,
        "dino_tuned_tensor_binding": tuned_binding,
        "dino_tuned_tensor_binding_ema": tuned_binding_ema,
    })


KIN_PRESET_OVERRIDE_FLAGS = (
    ("link_channels", "kin_link_channels"), ("joint_channels", "kin_joint_channels"),
    ("global_token_dim", "kin_global_token_dim"), ("attention_dim", "kin_attention_dim"),
    ("num_layers", "kin_num_layers"))


def kin_preset_overrides_from_args(args):
    """Width overrides of the Rodrigues preset as a sorted dict, or None.

    They apply on top of ``--kin-preset official_l6`` and are refused for any
    other configuration before a model is built; the dict is recorded in the
    run configuration."""
    overrides = {key: getattr(args, attr) for key, attr in KIN_PRESET_OVERRIDE_FLAGS
                 if getattr(args, attr, None) is not None}
    if not overrides:
        return None
    if getattr(args, "backbone", None) != "rodrigues":
        raise ValueError("--kin-link-channels/--kin-joint-channels/--kin-global-token-dim/"
                         "--kin-attention-dim/--kin-num-layers require --backbone rodrigues")
    if getattr(args, "kin_preset", None) != "official_l6":
        raise ValueError("--kin-link-channels/--kin-joint-channels/--kin-global-token-dim/"
                         "--kin-attention-dim/--kin-num-layers require --kin-preset official_l6")
    bad = {k: v for k, v in overrides.items()
           if isinstance(v, bool) or not isinstance(v, int) or v <= 0}
    if bad:
        raise ValueError(f"Rodrigues width overrides must be positive integers: {bad}")
    return dict(sorted(overrides.items()))


def patchpolicy_kwargs_from_args(args):
    """Patch Policy head size, recorded so serving rebuilds the same head."""
    if args.backbone != "patchpolicy":
        return None
    return {"n_layer": args.patchpolicy_n_layer, "n_head": args.patchpolicy_n_head,
            "n_emb": args.patchpolicy_n_emb, "p_drop_emb": args.patchpolicy_p_drop_emb,
            "p_drop_attn": args.patchpolicy_p_drop_attn}


def build_policy(args, device, *, kin_preset_overrides, patchpolicy_kwargs):
    """Construct the policy for parsed arguments (consumes the seeded global RNG)."""
    return G1VisuomotorPolicy(
        backbone=args.backbone, obs_horizon=args.obs_horizon,
        pred_horizon=args.pred_horizon, act_horizon=6, device=device,
        kin_preset=args.kin_preset,
        kin_preset_overrides=kin_preset_overrides,
        vis_tokens=args.vis_tokens, vis_token_src=args.vis_token_src,
        dino_model=DINO_MODEL,
        encoder_tuning=args.encoder_tuning,
        patchpolicy_kwargs=patchpolicy_kwargs,
        patchpolicy_raw_tokens=bool(args.patchpolicy_raw_tokens),
        **({"down_dims": tuple(args.down_dims)}
           if args.down_dims is not None else {}),
    ).to(device)


def routing_action_map(model):
    """Action coordinate of each tree joint, for the body-schema backbones."""
    j2a = getattr(model.noise_pred_net, "j2a", None)
    return j2a.tolist() if j2a is not None else None


def warm_start_expectations(args, model, *, image_size, kin_preset_overrides,
                            patchpolicy_kwargs):
    """(expected_config, optional_field_defaults) for ``validate_warm_start_contract``."""
    dino = args.vis_token_src == "dinov2"
    expected = {
        "backbone": args.backbone,
        "obs_horizon": args.obs_horizon,
        "pred_horizon": args.pred_horizon,
        "act_horizon": 6,
        "image_size": list(image_size),
        "state_norm": args.state_norm,
        "kin_preset": args.kin_preset,
        "routing_action_map": routing_action_map(model),
        "vis_tokens": args.vis_tokens,
        "vis_token_src": args.vis_token_src,
        "visual_cross_attention_sdpa_backend": getattr(
            model.noise_pred_net, "visual_cross_attention_sdpa_backend", None),
        "dino_hub_ref": getattr(model.visual_encoder, "hub_ref", None) if dino else None,
        "dino_source_digest": (
            getattr(model.visual_encoder, "hub_source_digest", None) if dino else None),
        "dino_pretrained_tensor_binding": (
            dino_backbone_tensor_binding(model) if dino else None),
        "ema_parameter_policy": EMA_PARAMETER_POLICY,
    }
    assert tuple(expected) == WARM_START_SEMANTIC_FIELDS
    # field -> (value of this run, default). Fields with tensors are also checked
    # by the strict state-dict load; these are the ones it cannot see (head
    # counts, dropout, encoder tuning) or that a checkpoint may predate.
    optional = {
        "dino_model": (DINO_MODEL, DINO_MODEL),
        "dino_pretrained_at_init": (True if dino else None, True if dino else None),
        "encoder_tuning": (args.encoder_tuning, "none"),
        "kin_preset_overrides": (kin_preset_overrides, None),
        "down_dims": (list(args.down_dims) if args.down_dims else None, None),
        "patchpolicy_kwargs": (patchpolicy_kwargs, None),
        "patchpolicy_raw_tokens": (bool(args.patchpolicy_raw_tokens), False),
    }
    for field, (value, default) in optional.items():
        if value != default:
            expected[field] = value
    return expected, {field: default for field, (_, default) in optional.items()}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--backbone", default=BSP_BACKBONE, type=canonical_backbone,
                    choices=BACKBONES,
                    help="policy architecture (default: bsp). Patch Policy reads patch "
                         "tokens and requires --vis-tokens.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--max-steps", type=int, default=40000,
        help="cosine-scheduler horizon and default absolute optimizer-step target")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=1e-6)
    ap.add_argument("--max-grad-norm", type=float, default=0.0,
                    help="gradient clipping norm; 0 (default) disables clipping, as in "
                         "the SIMPLE reference trainer")
    ap.add_argument("--obs-horizon", type=int, default=1)
    ap.add_argument("--pred-horizon", type=int, default=16)
    # Native dataset resolution; the policy resizes to 256x480 (nearest) and
    # crops the 224x224 center.
    ap.add_argument("--image-h", type=int, default=360)
    ap.add_argument("--image-w", type=int, default=640)
    ap.add_argument("--state-norm", default="official", choices=["official"],
                    help="state and action normalization: SIMPLE's bounds normalization "
                         "with zeroed degenerate state dimensions")
    ap.add_argument("--no-holdout", action="store_true", default=True,
                    help="train on all episodes and monitor the loss on training "
                         "windows (default)")
    ap.add_argument("--holdout", dest="no_holdout", action="store_false",
                    help="hold out the last 10%% of episodes for validation and refit "
                         "the normalizer on the training episodes")
    ap.add_argument("--train-episodes", default=None, metavar="JSON_FILE",
                    help="training dataset indices; validation is the complement and the "
                         "normalizer is refit on training rows; overrides --no-holdout")
    ap.add_argument("--precision", default="auto", choices=["auto", "fp32", "bf16"],
                    help="auto = fp32 for bsp and rodrigues (float32 kernels), bf16 "
                         "autocast otherwise")
    ap.add_argument("--num-workers", type=int, default=12)
    ap.add_argument("--ema-copy-on-save", action="store_true", default=True,
                    help="copy the EMA weights into the live model after each periodic "
                         "checkpoint, as the SIMPLE reference trainer does (default)")
    ap.add_argument("--no-ema-copy-on-save", dest="ema_copy_on_save", action="store_false")
    ap.add_argument("--no-cache-ram", action="store_true")
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-batches", type=int, default=20)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--init-from", default=None,
                    help="checkpoint to warm-start the weights from (fresh optimizer "
                         "and schedule)")
    ap.add_argument(
        "--allow-init-contract-mismatch", action="store_true",
        help="initialize from --init-from even when it lacks or disagrees with the "
             "current model, normalizer, dataset, or continuation-step contract")
    ap.add_argument("--start-step", type=int, default=0,
                    help="warm-start counters and the LR schedule at this step (use with "
                         "--init-from). Optimizer, sampler, and RNG states are not restored, "
                         "so this is not an exact resume of an interrupted run")
    ap.add_argument(
        "--smoke", type=int, default=0,
        help=(">0: replace the stop target with this absolute global optimizer "
              "step (so --start-step 400 --smoke 1000 requests 600 updates)"))
    ap.add_argument("--wandb", action="store_true",
                    help="log to Weights & Biases (needs WANDB_API_KEY or prior wandb login)")
    ap.add_argument("--wandb-project", default="bsp-simple")
    ap.add_argument("--wandb-entity", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--vis-token-src", default="layer4", choices=["layer4", "dinov2"],
                    help="image encoder: layer4 = ResNet-18 (7x7 tokens, trained from "
                         "scratch), dinov2 = DINOv2 ViT-S/14 (256 patch tokens)")
    ap.add_argument("--vis-tokens", action="store_true",
                    help="pass patch tokens to the denoiser (BSP's visual read, the "
                         "U-Net's cross-attention, Patch Policy's decoder) instead of "
                         "the pooled image feature")
    ap.add_argument("--kin-preset", default=None, choices=[None, "official_l6"],
                    help="official_l6 = the Rodrigues Network imitation design (6 "
                         "blocks, attention every block, MLP readout); requires "
                         "--backbone rodrigues")
    for _flag, _name in (("--kin-link-channels", "link_channels"),
                         ("--kin-joint-channels", "joint_channels"),
                         ("--kin-global-token-dim", "global_token_dim"),
                         ("--kin-attention-dim", "attention_dim"),
                         ("--kin-num-layers", "num_layers")):
        ap.add_argument(_flag, type=int, default=None,
                        help=f"override the official_l6 {_name} (requires --kin-preset "
                             "official_l6; recorded as kin_preset_overrides)")
    ap.add_argument("--encoder-init-from", default=None,
                    help="checkpoint to initialize the visual_encoder.* weights from")
    ap.add_argument("--encoder-tuning", default="none", choices=["none", "full"],
                    help="none keeps DINOv2 frozen; full trains all of its parameters")
    ap.add_argument("--encoder-lr-mult", type=float, default=0.1,
                    help="learning-rate multiplier of the DINOv2 parameters under "
                         "--encoder-tuning full (Diffusion Policy's fine-tuning recipe)")
    ap.add_argument("--down-dims", type=int, nargs=3, default=None,
                    metavar=("D1", "D2", "D3"),
                    help="U-Net channel widths (default 256 512 1024; the paper's "
                         "size-matched Diffusion Policy uses 96 192 384); requires "
                         "--backbone unet")
    ap.add_argument("--patchpolicy-n-layer", type=int, default=8,
                    help="Patch Policy decoder layers (reference 8)")
    ap.add_argument("--patchpolicy-n-head", type=int, default=4,
                    help="Patch Policy attention heads (reference 4)")
    ap.add_argument("--patchpolicy-n-emb", type=int, default=256,
                    help="Patch Policy width (reference 256; the paper's size-matched "
                         "Patch Policy uses 304)")
    ap.add_argument("--patchpolicy-p-drop-emb", type=float, default=0.0,
                    help="Patch Policy embedding dropout (reference 0.0)")
    ap.add_argument("--patchpolicy-p-drop-attn", type=float, default=0.1,
                    help="Patch Policy attention and MLP dropout (reference 0.1)")
    ap.add_argument("--patchpolicy-raw-tokens", action="store_true",
                    help="Patch Policy reads the 384-D DINOv2 patch tokens directly, as "
                         "the reference does, instead of the shared 384->512 token "
                         "projection. Requires --vis-token-src dinov2")
    return ap


def check_args(ap, args):
    """Refuse inconsistent options before any dataset or model is built."""
    if args.down_dims is not None and args.backbone != "unet":
        ap.error("--down-dims requires --backbone unet")
    if args.kin_preset is not None and args.backbone != "rodrigues":
        ap.error("--kin-preset official_l6 requires --backbone rodrigues")
    if args.backbone == "patchpolicy":
        if not args.vis_tokens:
            ap.error("--backbone patchpolicy reads patch tokens: requires --vis-tokens")
        if args.obs_horizon != 1:
            ap.error("--backbone patchpolicy supports --obs-horizon 1 only")
        if args.patchpolicy_n_layer < 1 or args.patchpolicy_n_head < 1 \
                or args.patchpolicy_n_emb < 1 \
                or args.patchpolicy_n_emb % args.patchpolicy_n_head:
            ap.error("--patchpolicy-n-layer/-n-head must be >= 1 and "
                     "--patchpolicy-n-emb a positive multiple of --patchpolicy-n-head")
        if args.patchpolicy_n_emb < 4 or args.patchpolicy_n_emb % 2:
            ap.error("--patchpolicy-n-emb must be an even width >= 4 (sinusoidal "
                     "time embedding)")
        if not (0.0 <= args.patchpolicy_p_drop_emb < 1.0
                and 0.0 <= args.patchpolicy_p_drop_attn < 1.0):
            ap.error("--patchpolicy-p-drop-emb/-attn must be in [0, 1)")
        if args.patchpolicy_raw_tokens and args.vis_token_src != "dinov2":
            ap.error("--patchpolicy-raw-tokens requires --vis-token-src dinov2")
    else:
        if args.patchpolicy_raw_tokens:
            ap.error("--patchpolicy-raw-tokens requires --backbone patchpolicy")
        # A head-size flag without the head is a typo, not a no-op.
        for name in PATCHPOLICY_FLAGS:
            if getattr(args, name) != ap.get_default(name):
                ap.error(f"--{name.replace('_', '-')} requires --backbone patchpolicy")
    if args.encoder_tuning != "none" and args.vis_token_src != "dinov2":
        ap.error("--encoder-tuning requires --vis-token-src dinov2")
    if args.allow_init_contract_mismatch and not args.init_from:
        ap.error("--allow-init-contract-mismatch requires --init-from")
    if args.init_from and args.encoder_init_from:
        # --init-from loads the full state dict after the encoder initialization
        # and would overwrite it.
        ap.error("--init-from and --encoder-init-from are mutually exclusive")
    try:
        return kin_preset_overrides_from_args(args)
    except ValueError as exc:
        ap.error(str(exc))


def main():
    ap = build_parser()
    args = ap.parse_args()
    kin_preset_overrides = check_args(ap, args)
    subset_kwargs = {}
    if args.train_episodes is not None:
        train_episode_ids, train_episodes_file_sha256 = load_train_episodes(args.train_episodes)
        subset_kwargs = {"train_episodes": train_episode_ids}
        args.no_holdout = False

    # Global seeding controls parameter initialization. Data order,
    # augmentation, and diffusion draws use independent named streams, so the
    # number of initialization draws of one architecture cannot shift another
    # architecture's minibatches or diffusion targets. Deterministic algorithms
    # run in warn-only mode (custom kernels without a deterministic variant
    # warn), and cuDNN autotuning is disabled.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    # Capture before datasets, models, output directories, or checkpoints can
    # change process-visible state. The source scope excludes generated outputs.
    device = torch.device(args.device)
    source_provenance = source_worktree_provenance(REPO_ROOT)
    environment_provenance = runtime_environment_provenance(
        bind_screw_extension=(args.backbone == BSP_BACKBONE and device.type == "cuda"))
    invocation = invocation_provenance(sys.argv)
    init_artifact = file_artifact_provenance(args.init_from)
    encoder_init_artifact = file_artifact_provenance(args.encoder_init_from)
    rng_seeds = {
        name: derive_rng_seed(args.seed, name)
        for name in (
            "train_shuffle", "train_workers", "validation_workers",
            "train_augmentation", "train_diffusion",
            "validation_augmentation", "validation_diffusion",
        )
    }
    train_shuffle_generator = seeded_generator(rng_seeds["train_shuffle"])
    train_worker_generator = seeded_generator(rng_seeds["train_workers"])
    val_worker_generator = seeded_generator(rng_seeds["validation_workers"])
    # Augmentation draws are scalar seeds consumed by torchvision on the host;
    # a CPU stream avoids one CUDA synchronization per sample. Diffusion
    # tensors stay on the model device.
    train_augmentation_generator = seeded_generator(
        rng_seeds["train_augmentation"], device="cpu")
    train_diffusion_generator = seeded_generator(
        rng_seeds["train_diffusion"], device=device)
    val_augmentation_generator = seeded_generator(
        rng_seeds["validation_augmentation"], device="cpu")
    val_diffusion_generator = seeded_generator(
        rng_seeds["validation_diffusion"], device=device)
    os.makedirs(args.out_dir, exist_ok=True)
    image_size = (args.image_h, args.image_w)
    cache_ram = not args.no_cache_ram

    precision = args.precision if args.precision != "auto" else (
        "fp32" if args.backbone in KINEMATIC_BACKBONES else "bf16")
    # By default the trainer uses all episodes and monitors the loss on them;
    # --holdout validates on the last 10% of episodes.
    train_split = "all" if args.no_holdout else "train"
    val_split = "all" if args.no_holdout else "val"
    print(f"[train] backbone={args.backbone} data={args.data_root} "
          f"norm={args.state_norm} precision={precision} split={train_split}", flush=True)
    # Build and bind both datasets before constructing worker pools. A holdout
    # starts without the dataset's all-episode normalizer.
    train_ds = make_dataset(
        args.data_root, train_split, args.obs_horizon, args.pred_horizon, image_size,
        cache_ram, normalize=args.no_holdout, validate_stats_contract=args.no_holdout,
        **subset_kwargs)
    val_ds = make_dataset(
        args.data_root, val_split, args.obs_horizon, args.pred_horizon, image_size,
        False, normalize=args.no_holdout, validate_stats_contract=args.no_holdout,
        **subset_kwargs)
    print(f"[train] train windows={len(train_ds)} val windows={len(val_ds)}"
          f"{' (validation on the training episodes)' if args.no_holdout else ''}",
          flush=True)
    torso_contract_modes = validate_combined_torso_contracts(
        train_ds.torso_contract_modes, val_ds.torso_contract_modes)
    print(f"[train] torso_contract_modes={torso_contract_modes}", flush=True)
    normalizer_fit = bind_split_normalizers(train_ds, val_ds, no_holdout=args.no_holdout)
    train_dl = make_data_loader(
        train_ds, args.batch_size, args.num_workers, shuffle=True, drop_last=True,
        shuffle_generator=train_shuffle_generator,
        worker_generator=train_worker_generator)
    if len(train_dl) == 0:
        ap.error("--batch-size exceeds the number of training windows")
    val_workers = 0 if args.num_workers == 0 else max(1, args.num_workers // 2)
    val_dl = make_data_loader(
        val_ds, validation_batch_size(args),
        val_workers, shuffle=False, drop_last=False,
        worker_generator=val_worker_generator)
    normalizer_state = train_ds.normalizer.state_dict()
    normalizer_hash = train_ds.normalizer.contract_hash()
    dataset_fingerprint = train_ds.dataset_fingerprint()
    validation_dataset_fingerprint = val_ds.dataset_fingerprint()
    dataset_fingerprint_scope = train_ds.dataset_fingerprint_scope()
    if val_ds.dataset_fingerprint_scope() != dataset_fingerprint_scope:
        raise ValueError("train and validation dataset fingerprint scopes differ")
    print(f"[train] dataset_fingerprint={dataset_fingerprint} "
          f"validation_fingerprint={validation_dataset_fingerprint} "
          f"scope={dataset_fingerprint_scope} "
          f"normalizer={normalizer_hash} "
          f"normalizer_fit={normalizer_fit['normalizer_fit_scope']}", flush=True)

    patchpolicy_kwargs = patchpolicy_kwargs_from_args(args)
    model = build_policy(args, device, kin_preset_overrides=kin_preset_overrides,
                         patchpolicy_kwargs=patchpolicy_kwargs)
    dino = args.vis_token_src == "dinov2"
    visual_cross_attention_sdpa_backend = getattr(
        model.noise_pred_net, "visual_cross_attention_sdpa_backend", None)
    expected_warm_start_config, optional_field_defaults = warm_start_expectations(
        args, model, image_size=image_size, kin_preset_overrides=kin_preset_overrides,
        patchpolicy_kwargs=patchpolicy_kwargs)
    encoder_init_binding = {
        **encoder_init_artifact,
        "source_step": None,
        "source_config_sha256": None,
        "visual_encoder_tensor_count": 0,
    }
    if args.encoder_init_from:
        source = torch.load(args.encoder_init_from, map_location="cpu", weights_only=True)
        verify_artifact_unchanged(args.encoder_init_from, encoder_init_artifact)
        source_config = source.get("config")
        if isinstance(source_config, dict):
            release_config(source_config)
        encoder_state = {k[len("visual_encoder."):]: v for k, v in source["state_dict"].items()
                         if k.startswith("visual_encoder.")}
        model.visual_encoder.load_state_dict(encoder_state, strict=True)
        encoder_init_binding.update({
            "source_step": source.get("step"),
            "source_config_sha256": (
                canonical_json_sha256(source_config)
                if isinstance(source_config, dict) else None),
            "visual_encoder_tensor_count": len(encoder_state),
        })
        print(f"[train] initialized the visual encoder from {args.encoder_init_from}",
              flush=True)
        expected_warm_start_config["dino_pretrained_tensor_binding"] = (
            dino_backbone_tensor_binding(model) if dino else None)
    ick = None
    init_checkpoint_binding = {
        **init_artifact,
        "source_step": None,
        "source_config_sha256": None,
        "source_normalizer_contract_hash": None,
        "source_dataset_fingerprint": None,
        "semantic_mismatches": {},
        "missing_semantic_fields": [],
        "contract_issues": {},
        "contract_status": "from_scratch",
        "mismatch_override_used": False,
    }
    if args.init_from:
        ick = torch.load(args.init_from, map_location="cpu", weights_only=True)
        verify_artifact_unchanged(args.init_from, init_artifact)
        init_checkpoint_binding = validate_warm_start_contract(
            ick, init_artifact,
            expected_config=expected_warm_start_config,
            expected_normalizer_hash=normalizer_hash,
            expected_dataset_fingerprint=dataset_fingerprint,
            expected_start_step=args.start_step,
            allow_mismatch=args.allow_init_contract_mismatch,
            optional_field_defaults=optional_field_defaults,
        )
        model.load_state_dict(ick["state_dict"], strict=True)   # live weights, not EMA
        print(f"[train] warm-started from {args.init_from} (step {ick.get('step')})", flush=True)
    # Bind the bytes that actually enter optimization, after any encoder or
    # checkpoint initialization.
    dino_optimization_start_tensor_binding = (
        dino_backbone_tensor_binding(model) if dino else None)
    dino_pretrained_tensor_binding = dino_optimization_start_tensor_binding
    if args.init_from and args.encoder_tuning != "none":
        # A tuned continuation loads an already-tuned encoder. Keep the source's
        # binding of the pretrained origin so that a further continuation still
        # verifies; the bytes entering this optimization are recorded above.
        source_origin_binding = (ick.get("config") or {}).get(
            "dino_pretrained_tensor_binding")
        if source_origin_binding is not None:
            dino_pretrained_tensor_binding = source_origin_binding
    model.train()
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train] params={n_params/1e6:.2f}M "
          f"trainable={n_trainable_params/1e6:.2f}M", flush=True)
    # Size-matched comparisons match the denoiser; the encoder is reported beside it.
    n_denoiser_params = sum(p.numel() for p in model.noise_pred_net.parameters())
    n_visual_encoder_params = sum(p.numel() for p in model.visual_encoder.parameters())
    print(f"[train] denoiser_params={n_denoiser_params} "
          f"visual_encoder_params={n_visual_encoder_params}", flush=True)
    if args.backbone == "patchpolicy":
        token_dim = int(model.noise_pred_net.token_dim)
        print("[train] patchpolicy tokens: "
              + (f"raw {token_dim}-d DINOv2 patch tokens, no projection"
                 if args.patchpolicy_raw_tokens else f"projected {token_dim}-d tokens")
              + f"; cond_obs_emb in={model.noise_pred_net.cond_obs_emb.in_features}",
              flush=True)

    encoder_trainable_params = sum(
        p.numel() for name_, p in model.named_parameters()
        if name_.startswith("visual_encoder.backbone.") and p.requires_grad)
    if args.encoder_tuning != "none":
        # Two parameter groups: the denoiser (and the 384->512 token projection)
        # at the base learning rate, DINOv2 at encoder_lr_mult times it. The
        # cosine schedule scales each group's base rate.
        encoder_group, trunk_group = [], []
        for name_, p in model.named_parameters():
            if not p.requires_grad:
                continue
            (encoder_group if name_.startswith("visual_encoder.backbone.")
             else trunk_group).append(p)
        if not encoder_group:
            raise RuntimeError("encoder_tuning is set but no encoder params are trainable")
        opt = torch.optim.AdamW(
            [{"params": trunk_group, "lr": args.lr},
             {"params": encoder_group, "lr": args.lr * args.encoder_lr_mult,
              "weight_decay": args.weight_decay}],
            lr=args.lr, betas=OPTIMIZER_BETAS,
            eps=OPTIMIZER_EPS, weight_decay=args.weight_decay)
        print(f"[train] encoder_tuning={args.encoder_tuning} "
              f"encoder_trainable={encoder_trainable_params/1e6:.3f}M "
              f"encoder_lr={args.lr * args.encoder_lr_mult:.1e}", flush=True)
    else:
        trainable_parameters = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(
            trainable_parameters, lr=args.lr, betas=OPTIMIZER_BETAS,
            eps=OPTIMIZER_EPS, weight_decay=args.weight_decay)
    sched = make_lr_scheduler(opt, args.warmup_steps, args.max_steps)
    ema = EMA(model, max_decay=EMA_MAX_DECAY, min_decay=EMA_MIN_DECAY)
    ema_init_source = (
        "init_checkpoint_raw_state_dict" if args.init_from
        else "fresh_model_initialization")
    if args.start_step > 0:
        assert ick is not None, "--start-step requires --init-from"
        if ick.get("ema_state_dict"):
            ema.shadow.load_state_dict(ick["ema_state_dict"], strict=True)
            ema_init_source = "init_checkpoint_ema_state_dict"
        for _ in range(args.start_step):
            sched.step()                                        # fast-forward lr schedule
        print(f"[train] schedule resumed at step {args.start_step} "
              f"(lr={sched.get_last_lr()[0]:.2e})", flush=True)

    cfg = {
        "backbone": args.backbone, "obs_horizon": args.obs_horizon,
        "pred_horizon": args.pred_horizon, "act_horizon": 6,
        "data_root": args.data_root, "image_size": list(image_size),
        "lr": args.lr, "max_steps": args.max_steps,
        "eff_batch": args.batch_size * args.grad_accum,
        "precision": precision,
        # Preprocessing that serve.py reconstructs.
        "state_norm": args.state_norm,
        "torso_contract_modes": torso_contract_modes,
        "resize_mode": "nearest",
        "pad_tail": True,
        "serve_weights": "raw",     # serving loads the raw weights, not the EMA
        "serve_rng_mode": "official_stream",
        "seed": args.seed,
        "rng_scheme": RNG_SCHEME,
        "rng_stream_seeds": rng_seeds,
        "grad_clip": args.max_grad_norm,
        "encoder_pretrained": False,
        "encoder_init_from": args.encoder_init_from,
        "init_checkpoint_binding": init_checkpoint_binding,
        "encoder_init_checkpoint_binding": encoder_init_binding,
        "training_source_provenance": source_provenance,
        "training_source_snapshot_sha256":
            source_provenance["source_snapshot_sha256"],
        "training_git_head": source_provenance["git_head"],
        "training_tracked_diff_sha256":
            source_provenance["tracked_diff_sha256"],
        "training_environment_provenance": environment_provenance,
        "training_environment_sha256":
            environment_provenance["environment_sha256"],
        "training_invocation_provenance": invocation,
        "kin_preset": args.kin_preset,
        "kin_preset_overrides": kin_preset_overrides,
        "routing_action_map": routing_action_map(model),
        "total_params": n_params,
        "denoiser_params": n_denoiser_params,
        "visual_encoder_params": n_visual_encoder_params,
        "trainable_params": n_trainable_params,
        "vis_tokens": args.vis_tokens,
        "vis_token_src": args.vis_token_src,
        "dino_hub_ref": getattr(model.visual_encoder, "hub_ref", None) if dino else None,
        "dino_source_digest": (
            getattr(model.visual_encoder, "hub_source_digest", None) if dino else None),
        "dino_pretrained_at_init": True if dino else None,
        "dino_model": DINO_MODEL if dino else None,
        "dino_pretrained_tensor_binding": dino_pretrained_tensor_binding,
        "dino_optimization_start_tensor_binding":
            dino_optimization_start_tensor_binding,
        "encoder_tuning": args.encoder_tuning,
        "encoder_lr_mult": args.encoder_lr_mult,
        "encoder_trainable_params": encoder_trainable_params,
        "down_dims": (list(args.down_dims) if args.down_dims else None),
        # Patch Policy head size, which serving needs to rebuild the head.
        "patchpolicy_kwargs": patchpolicy_kwargs,
        # Raw-token checkpoints have no visual projection and 384-D tokens.
        "patchpolicy_raw_tokens": bool(args.patchpolicy_raw_tokens),
        "params_visual_encoder": n_visual_encoder_params,
        "params_noise_pred_net": n_denoiser_params,
        "visual_cross_attention_sdpa_backend":
            visual_cross_attention_sdpa_backend,
        "ema_parameter_policy": EMA_PARAMETER_POLICY,
        "ema_init_source": ema_init_source,
        "ema_state_restored_from_init": (
            ema_init_source == "init_checkpoint_ema_state_dict"),
        "normalizer_contract_hash": normalizer_hash,
        **normalizer_fit,
        "dataset_fingerprint": dataset_fingerprint,
        "train_dataset_fingerprint": dataset_fingerprint,
        "validation_dataset_fingerprint": validation_dataset_fingerprint,
        "dataset_fingerprint_scope": dataset_fingerprint_scope,
        "train_episodes": len(train_ds.episodes),
        "validation_episodes": len(val_ds.episodes),
        "train_windows": len(train_ds),
        "validation_windows": len(val_ds),
    }
    cfg.update(build_run_provenance(
        args, train_split=train_split, val_split=val_split,
        precision=precision, img_aug=model.img_aug))
    if args.train_episodes is not None:
        cfg.update({
            "train_episodes": list(train_ds.train_episode_indices),
            "train_episodes_file_sha256": train_episodes_file_sha256,
            "held_out_episodes": list(train_ds.held_out_episode_indices),
            "train_episodes_fingerprint": train_ds.train_episodes_fingerprint(),
            "normalizer_fit_episode_indices": list(train_ds.train_episode_indices),
            "episode_split_rule": EXPLICIT_EPISODE_SPLIT_RULE,
        })
    atomic_write_json(os.path.join(args.out_dir, "run_config.json"), cfg)

    wb = None
    if args.wandb:
        import wandb as wb
        wb.init(project=args.wandb_project, entity=args.wandb_entity,
                name=args.run_name or os.path.basename(args.out_dir.rstrip("/")),
                config=cfg, dir=args.out_dir)

    max_steps = args.smoke if args.smoke > 0 else args.max_steps
    step = args.start_step
    t0 = time.time()
    running = 0.0
    accum_i = 0
    opt.zero_grad(set_to_none=True)
    data_iter = iter(train_dl)
    while step < max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_dl)
            batch = next(data_iter)
        obs, action = batch_to_obs(batch, device)
        if precision == "bf16":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.compute_loss(
                    obs, action,
                    augmentation_generator=train_augmentation_generator,
                    diffusion_generator=train_diffusion_generator,
                    apply_augmentation=model.img_aug) / args.grad_accum
        else:
            loss = model.compute_loss(
                obs, action,
                augmentation_generator=train_augmentation_generator,
                diffusion_generator=train_diffusion_generator,
                apply_augmentation=model.img_aug) / args.grad_accum
        loss.backward()
        # The loss already includes the gradient-accumulation divisor; sum the microbatches.
        running += loss.item()
        accum_i += 1
        if accum_i < args.grad_accum:
            continue
        accum_i = 0
        if args.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        ema.update(model, step)
        step += 1

        if step % args.log_every == 0:
            dt = time.time() - t0
            rate = (step - args.start_step) / dt
            print(f"[{step}/{max_steps}] loss={running/args.log_every:.5f} "
                  f"lr={sched.get_last_lr()[0]:.2e} {rate:.2f}it/s "
                  f"eta={(max_steps-step)/max(rate,1e-6)/60:.1f}min", flush=True)
            if wb is not None:
                wb.log({"train/loss": running / args.log_every,
                        "train/lr": sched.get_last_lr()[0]}, step=step)
            running = 0.0
        if args.val_every and step % args.val_every == 0:
            vl = validate(
                model, val_dl, device, args.val_batches,
                diffusion_generator=val_diffusion_generator,
                augmentation_generator=val_augmentation_generator)
            print(f"[{step}] VAL loss={vl:.5f}", flush=True)
            if wb is not None:
                wb.log({"val/bc_loss": vl}, step=step)
        if args.ckpt_every and step % args.ckpt_every == 0:
            p = os.path.join(args.out_dir, f"ckpt_{step}.pt")
            save_ckpt(p, model, ema, step, cfg,
                      normalizer_state=normalizer_state,
                      dataset_fingerprint=dataset_fingerprint,
                      dataset_fingerprint_scope=dataset_fingerprint_scope)
            save_ckpt(os.path.join(args.out_dir, "latest.pt"), model, ema, step, cfg,
                      normalizer_state=normalizer_state,
                      dataset_fingerprint=dataset_fingerprint,
                      dataset_fingerprint_scope=dataset_fingerprint_scope)
            if args.ema_copy_on_save:
                # As in the SIMPLE reference trainer, the EMA weights replace the
                # live weights after a periodic save and training continues from them.
                model.load_state_dict(ema.state_dict())
            print(f"[{step}] saved {p}"
                  f"{' (EMA copied into the live model)' if args.ema_copy_on_save else ''}",
                  flush=True)

    # Skip the final save when the last step was a periodic save: the live model
    # now holds the EMA copy and would overwrite the raw weights saved above.
    if not (args.ckpt_every and step % args.ckpt_every == 0):
        save_ckpt(os.path.join(args.out_dir, "latest.pt"), model, ema, step, cfg,
                  normalizer_state=normalizer_state,
                  dataset_fingerprint=dataset_fingerprint,
                  dataset_fingerprint_scope=dataset_fingerprint_scope)
        save_ckpt(os.path.join(args.out_dir, f"ckpt_{step}.pt"), model, ema, step, cfg,
                  normalizer_state=normalizer_state,
                  dataset_fingerprint=dataset_fingerprint,
                  dataset_fingerprint_scope=dataset_fingerprint_scope)
    print(f"[done] {step} steps in {(time.time()-t0)/60:.1f}min -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
