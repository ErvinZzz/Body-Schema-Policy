"""LeRobot-v2 reader for the SIMPLE Unitree-G1 datasets (USC-PSI-Lab/psi-data).

Dataset layout (meta/info.json, meta/modality.json, meta/stats_psi0.json and
the parquet rows):

  fps = 50, robot = g1, egocentric video [360,640,3].
  per-row columns: 'states' (32-D), 'action' (36-D), 'observation.arm_joints' (14),
  'observation.hand_joints' (14), 'observation.leg_joints' (15), 'observation.prev_torso_rpy'(3),
  'observation.prev_height'(1), + bookkeeping. 'states' == concat(hand_joints[14],
  arm_joints[14], rpy[3], height[1]); arms live at states[14:28].

The SIMPLE diffusion policy (USC-PSI-Lab/psi-model dp/diffusion-policy-g1-sim) trains on
the concatenated 'states'/'action' (state padded 32->36, action already 36), with the
36-D layout pinned in experiments/imitation/benchmarks/simple/action_layout.py:
  0:7 left_hand 7:14 right_hand 14:21 left_arm 21:28 right_arm 28:31 rpy 31:32 height
  32:35 base/nav(vx,vy,turning_flag) 35:36 target_yaw   (state stops at 31:32).
State and action bounds map to [-1,1], with the degenerate-dimension handling
documented by ``Normalizer``.
"""

import glob
import hashlib
import json
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from experiments.imitation.policy.normalization import Normalizer

# G1 joint names of the policy coordinates, in action-vector order.
G1_LEFT_ARM_JOINTS = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
]
G1_RIGHT_ARM_JOINTS = [j.replace("left_", "right_") for j in G1_LEFT_ARM_JOINTS]

FPS = 50
STATE_DIM_RAW = 32      # 'states' column width
STATE_DIM = 36          # padded to match action / model obs-dim
ACTION_DIM = 36
PREV_TORSO_RPY_COLUMN = "observation.prev_torso_rpy"
LEG_JOINTS_COLUMN = "observation.leg_joints"
TORSO_RPY_STATE_SLICE = slice(28, 31)
TORSO_CONTRACT_COMMAND_HISTORY = "command_history"
TORSO_CONTRACT_SONIC_CURRENT_WAIST = "sonic_current_waist"
TORSO_CONTRACT_AMBIGUOUS = "ambiguous"
NORMALIZER_FIT_ALGORITHM = "float32_rows_float64_reduction_float32_contract_v1"
EPISODE_SPLIT_RULE = "sorted_parquet_paths_final_round_fraction_v1"
EXPLICIT_EPISODE_SPLIT_RULE = "explicit_sorted_parquet_indices_train_complement_val_v1"


def validate_train_episodes(episodes, total=None):
    """Validate dataset indices, never parquet filename suffixes or coerced IDs."""
    if not isinstance(episodes, list) or not episodes:
        raise SystemExit("train episodes must be a nonempty JSON list of integer dataset indices")
    if any(type(e) is not int or e < 0 for e in episodes):
        raise SystemExit("train episodes must contain nonnegative integer indices (no booleans)")
    if len(set(episodes)) != len(episodes):
        raise SystemExit("train episodes contain duplicate indices")
    if total is not None:
        if any(e >= total for e in episodes):
            raise SystemExit(f"train episode index outside dataset of {total} episodes")
        if len(episodes) >= total:
            raise SystemExit("train episodes must leave a nonempty held-out complement")
    return sorted(episodes)


def load_train_episodes(path):
    """Read IDs and their SHA from the same bytes, before dataset/model setup."""
    try:
        with open(os.path.expanduser(path), "rb") as handle:
            content = handle.read()
        episodes = json.loads(content)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot read train episodes {path}: {exc}") from exc
    return validate_train_episodes(episodes), hashlib.sha256(content).hexdigest()


@dataclass(frozen=True)
class TorsoRPYContractCounts:
    """Per-episode mismatch counts for both supported torso representations.

    ``sonic_*`` fields are ``None`` when no usable leg-joint column was supplied.
    A Sonic lag compares ``states[:-1, 28:31]`` with
    ``observation.prev_torso_rpy[1:]``, so it contains one fewer row.
    ``sonic_initial_*`` is informational provenance: zero indicates an uncropped
    episode initializer, while nonzero can legitimately preserve pre-crop history.
    """

    rows: int
    command_bad_rows: int
    command_bad_values: int
    sonic_waist_bad_rows: Optional[int]
    sonic_waist_bad_values: Optional[int]
    sonic_lag_bad_rows: Optional[int]
    sonic_lag_bad_values: Optional[int]
    sonic_initial_bad_rows: Optional[int]
    sonic_initial_bad_values: Optional[int]


@dataclass(frozen=True)
class TorsoRPYContractResult:
    """Classification result returned by :func:`classify_torso_rpy_episode`."""

    valid: bool
    mode: Optional[str]
    diagnostic: str
    counts: TorsoRPYContractCounts


def _close_mismatch_counts(close: np.ndarray) -> tuple[int, int]:
    """Return row and scalar mismatch counts for a ``(T, 3)`` close mask."""
    return int((~close.all(axis=1)).sum()), int((~close).sum())


def classify_torso_rpy_episode(
        states, prev_torso_rpy, leg_joints=None, *, rtol=1e-6, atol=1e-6
) -> TorsoRPYContractResult:
    """Classify one episode's policy-state torso representation.

    SIMPLE has two legitimate, incompatible contracts which must not be tested
    as if they were one global row invariant:

    ``command_history``
        The MP converter stores the previous high-level torso command in both
        ``states[:, 28:31]`` and ``observation.prev_torso_rpy``.

    ``sonic_current_waist``
        The Sonic converter stores current measured waist RPY in the state.  It
        must equal ``leg_joints[:, [13, 14, 12]]`` (roll, pitch, yaw), while the
        observation column is its one-step history, i.e.
        ``states[:-1, 28:31] == prev_torso_rpy[1:]``.  A nonzero first history
        row is reported as provenance but remains valid because task-specific
        exports may preserve the command immediately preceding an episode crop.

    An episode satisfying both (normally a stationary/short episode) is valid
    but reported as ``ambiguous``.  Shape and numerical failures are returned as
    structured invalid results rather than raised, so command-line validators
    and dataset loaders can share exactly the same semantic decision.
    """
    states = np.asarray(states)
    prev_torso_rpy = np.asarray(prev_torso_rpy)
    rows = int(states.shape[0]) if states.ndim >= 1 else 0

    empty_counts = TorsoRPYContractCounts(
        rows=rows,
        command_bad_rows=rows,
        command_bad_values=rows * 3,
        sonic_waist_bad_rows=None,
        sonic_waist_bad_values=None,
        sonic_lag_bad_rows=None,
        sonic_lag_bad_values=None,
        sonic_initial_bad_rows=None,
        sonic_initial_bad_values=None,
    )
    if states.ndim != 2 or states.shape[1] < TORSO_RPY_STATE_SLICE.stop:
        return TorsoRPYContractResult(
            False, None, f"states must have shape (T, >=31), got {states.shape}",
            empty_counts)
    if rows == 0:
        return TorsoRPYContractResult(
            False, None, "torso contract cannot classify an empty episode", empty_counts)
    if prev_torso_rpy.ndim != 2 or prev_torso_rpy.shape != (rows, 3):
        return TorsoRPYContractResult(
            False, None,
            f"{PREV_TORSO_RPY_COLUMN} must have shape ({rows}, 3), "
            f"got {prev_torso_rpy.shape}", empty_counts)

    actual = states[:, TORSO_RPY_STATE_SLICE]
    command_close = np.isclose(
        actual, prev_torso_rpy, rtol=rtol, atol=atol, equal_nan=False)
    command_bad_rows, command_bad_values = _close_mismatch_counts(command_close)

    sonic_available = False
    sonic_unavailable_reason = "no leg-joint column was supplied"
    sonic_waist_bad_rows = sonic_waist_bad_values = None
    sonic_lag_bad_rows = sonic_lag_bad_values = None
    sonic_initial_bad_rows = sonic_initial_bad_values = None
    sonic_valid = False
    if leg_joints is not None:
        leg_joints = np.asarray(leg_joints)
        if leg_joints.ndim != 2 or leg_joints.shape[0] != rows or leg_joints.shape[1] < 15:
            sonic_unavailable_reason = (
                f"{LEG_JOINTS_COLUMN} must have shape ({rows}, >=15), "
                f"got {leg_joints.shape}")
        else:
            sonic_available = True
            measured_waist = leg_joints[:, [13, 14, 12]]
            waist_close = np.isclose(
                actual, measured_waist, rtol=rtol, atol=atol, equal_nan=False)
            lag_close = np.isclose(
                actual[:-1], prev_torso_rpy[1:], rtol=rtol, atol=atol,
                equal_nan=False)
            sonic_waist_bad_rows, sonic_waist_bad_values = _close_mismatch_counts(
                waist_close)
            sonic_lag_bad_rows, sonic_lag_bad_values = _close_mismatch_counts(lag_close)
            initial_close = np.isclose(
                prev_torso_rpy[:1], np.zeros((1, 3), dtype=prev_torso_rpy.dtype),
                rtol=rtol, atol=atol, equal_nan=False)
            sonic_initial_bad_rows, sonic_initial_bad_values = _close_mismatch_counts(
                initial_close)
            sonic_valid = (
                sonic_waist_bad_rows == 0
                and sonic_lag_bad_rows == 0
            )

    counts = TorsoRPYContractCounts(
        rows=rows,
        command_bad_rows=command_bad_rows,
        command_bad_values=command_bad_values,
        sonic_waist_bad_rows=sonic_waist_bad_rows,
        sonic_waist_bad_values=sonic_waist_bad_values,
        sonic_lag_bad_rows=sonic_lag_bad_rows,
        sonic_lag_bad_values=sonic_lag_bad_values,
        sonic_initial_bad_rows=sonic_initial_bad_rows,
        sonic_initial_bad_values=sonic_initial_bad_values,
    )
    command_valid = command_bad_rows == 0
    if command_valid and sonic_valid:
        return TorsoRPYContractResult(
            True, TORSO_CONTRACT_AMBIGUOUS,
            "episode satisfies both command-history and Sonic current-waist contracts",
            counts)
    if command_valid:
        return TorsoRPYContractResult(
            True, TORSO_CONTRACT_COMMAND_HISTORY,
            "episode satisfies the command-history torso contract", counts)
    if sonic_valid:
        return TorsoRPYContractResult(
            True, TORSO_CONTRACT_SONIC_CURRENT_WAIST,
            "episode satisfies the Sonic current-waist plus one-step-lag contract",
            counts)

    command_bad = np.flatnonzero(~command_close.all(axis=1))
    command_first = int(command_bad[0])
    command_detail = (
        f"command-history has {command_bad_rows}/{rows} bad rows "
        f"({command_bad_values} values); first row {command_first}: "
        f"state={actual[command_first].tolist()} vs "
        f"prev={prev_torso_rpy[command_first].tolist()}")
    if not sonic_available:
        sonic_detail = f"Sonic contract unavailable: {sonic_unavailable_reason}"
    else:
        sonic_detail = (
            f"Sonic current-waist has {sonic_waist_bad_rows}/{rows} bad rows "
            f"({sonic_waist_bad_values} values) and one-step lag has "
            f"{sonic_lag_bad_rows}/{max(rows - 1, 0)} bad rows "
            f"({sonic_lag_bad_values} values); informational initial-history "
            f"nonzero count is "
            f"{sonic_initial_bad_rows}/1 bad rows "
            f"({sonic_initial_bad_values} values)")
    return TorsoRPYContractResult(
        False, None, f"neither torso contract is valid: {command_detail}; {sonic_detail}",
        counts)

# The policy state is not symmetric across hands. SIMPLE's postprocessor explicitly
# reorders LEFT raw [thumb,index,middle] to [thumb,middle,index], but copies the RIGHT
# raw G1Sonic slice unchanged as [thumb,index,middle]. These lists follow the
# 36-D policy vector.
G1_LEFT_HAND_JOINTS = [
    "left_hand_thumb_0_joint", "left_hand_thumb_1_joint", "left_hand_thumb_2_joint",
    "left_hand_middle_0_joint", "left_hand_middle_1_joint",
    "left_hand_index_0_joint", "left_hand_index_1_joint",
]
G1_RIGHT_HAND_JOINTS = [
    "right_hand_thumb_0_joint", "right_hand_thumb_1_joint", "right_hand_thumb_2_joint",
    "right_hand_index_0_joint", "right_hand_index_1_joint",
    "right_hand_middle_0_joint", "right_hand_middle_1_joint",
]
# state 'rpy' order is (roll, pitch, yaw) per info.json observation.prev_torso_rpy names.
G1_WAIST_JOINTS_RPY = ["waist_roll_joint", "waist_pitch_joint", "waist_yaw_joint"]


def find_dataset_root(path: str) -> str:
    """Resolve one LeRobot dataset root without silently choosing among siblings.

    Accept either the directory containing ``meta/info.json`` or a parent that
    contains exactly one such dataset.  Training against the first recursive
    match is unsafe: a parent containing train/eval variants can otherwise bind
    a checkpoint to a different normalizer and action distribution depending on
    filesystem traversal order.
    """
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isfile(os.path.join(path, "meta", "info.json")):
        return path
    hits = sorted(glob.glob(os.path.join(path, "**", "meta", "info.json"), recursive=True))
    if not hits:
        raise FileNotFoundError(f"no meta/info.json under {path}")
    if len(hits) > 1:
        roots = [os.path.dirname(os.path.dirname(hit)) for hit in hits]
        shown = "\n  - ".join(roots[:8])
        suffix = f"\n  ... and {len(roots) - 8} more" if len(roots) > 8 else ""
        raise ValueError(
            f"ambiguous dataset parent {path!r}: found {len(roots)} dataset roots; "
            f"pass one explicitly:\n  - {shown}{suffix}")
    return os.path.dirname(os.path.dirname(hits[0]))


def load_meta(root: str, *, include_stats: bool = True) -> dict:
    root = find_dataset_root(root)
    meta = {}
    names = ("info", "modality", "stats_psi0", "stats") if include_stats else \
        ("info", "modality")
    for name in names:
        fp = os.path.join(root, "meta", f"{name}.json")
        if os.path.isfile(fp):
            meta[name] = json.loads(open(fp).read())
    meta["_root"] = root
    return meta


def fit_normalizer_from_episodes(episodes) -> Normalizer:
    """Fit a normalization contract using only the supplied episode rows.

    This is intentionally separate from LeRobot's dataset-level metadata.  A
    held-out episode split must not use min/max/mean/std aggregated over the
    validation episodes, otherwise validation observations and targets influence
    training preprocessing before optimization starts.
    """
    if not episodes:
        raise ValueError("cannot fit a normalizer from zero episodes")
    state_rows, action_rows = [], []
    state_dim = action_dim = None
    for episode_index, pair in enumerate(episodes):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"episode {episode_index} is not a (states, actions) pair")
        states, actions = (np.asarray(value) for value in pair)
        if states.ndim != 2 or actions.ndim != 2 or len(states) != len(actions):
            raise ValueError(
                f"episode {episode_index} must contain aligned 2-D state/action rows; "
                f"got {states.shape} and {actions.shape}")
        if not len(states):
            raise ValueError(f"episode {episode_index} contains zero rows")
        if state_dim is None:
            state_dim, action_dim = states.shape[1], actions.shape[1]
        if states.shape[1] != state_dim or actions.shape[1] != action_dim:
            raise ValueError(
                f"episode {episode_index} dimensions differ from the first episode")
        if not np.isfinite(states).all() or not np.isfinite(actions).all():
            raise ValueError("cannot fit a normalizer from non-finite state/action rows")
        # Promote model rows before reduction. This matches the repository's
        # canonical statistics validator and avoids order-sensitive float32 sums.
        state_rows.append(states.astype(np.float64, copy=False))
        action_rows.append(actions.astype(np.float64, copy=False))
    states = np.concatenate(state_rows, axis=0)
    actions = np.concatenate(action_rows, axis=0)
    if states.ndim != 2 or actions.ndim != 2 or not len(states) or not len(actions):
        raise ValueError(
            "normalizer fitting requires non-empty 2-D state and action episode arrays")
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError("cannot fit a normalizer from non-finite state/action rows")
    stats = {
        "states": {
            "mean": states.mean(axis=0).tolist(),
            "std": states.std(axis=0).tolist(),
            "min": states.min(axis=0).tolist(),
            "max": states.max(axis=0).tolist(),
        },
        "action": {
            "min": actions.min(axis=0).tolist(),
            "max": actions.max(axis=0).tolist(),
        },
    }
    return Normalizer(stats)


def state_action_rows_fingerprint(episodes) -> str:
    """Hash ordered raw model rows without normalization or video dependencies."""
    if not episodes:
        raise ValueError("cannot fingerprint zero episodes")
    digest = hashlib.sha256(b"psi-g1-state-action-fit-rows-v1\0")
    for episode_index, (states, actions) in enumerate(episodes):
        states = np.asarray(states)
        actions = np.asarray(actions)
        if states.ndim != 2 or actions.ndim != 2 or len(states) != len(actions):
            raise ValueError(
                f"episode {episode_index} must contain aligned 2-D state/action rows")
        for value in (states, actions):
            portable = np.ascontiguousarray(value, dtype="<f4")
            digest.update(np.asarray(portable.shape, dtype="<i8").tobytes())
            digest.update(portable.tobytes())
    return digest.hexdigest()


def episode_manifest_hash(relative_paths) -> str:
    """Hash the exact ordered episode-file selection used by a split."""
    paths = list(relative_paths)
    if not paths:
        raise ValueError("cannot hash an empty episode manifest")
    digest = hashlib.sha256(b"psi-g1-episode-manifest-v1\0")
    for path in paths:
        encoded = str(path).replace(os.sep, "/").encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def normalizer_support_report(episodes, normalizer: Normalizer) -> dict:
    """Report train/eval rows outside a supplied normalization contract."""
    states = np.concatenate([np.asarray(s, dtype=np.float32) for s, _ in episodes], axis=0)
    actions = np.concatenate([np.asarray(a, dtype=np.float32) for _, a in episodes], axis=0)
    report = {"rows": int(len(states))}
    for name, values, lower, upper in (
            ("states", states, normalizer.s_min, normalizer.s_max),
            ("action", actions, normalizer.a_min, normalizer.a_max)):
        if values.ndim != 2 or values.shape[1:] != lower.shape or len(values) != len(states):
            raise ValueError(f"{name} rows do not match the normalizer contract")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} rows contain non-finite values")
        below = values < lower
        above = values > upper
        any_excursion = np.any(below | above, axis=1)
        value_range = np.clip(upper - lower, 1e-6, None)
        below_gap = np.where(below, lower - values, 0.0)
        above_gap = np.where(above, values - upper, 0.0)
        report[name] = {
            "below_cells": int(below.sum()),
            "above_cells": int(above.sum()),
            "rows_with_excursion": int(any_excursion.sum()),
            "dimensions_with_excursion": np.flatnonzero(
                np.any(below | above, axis=0)).astype(int).tolist(),
            "max_below_absolute": float(below_gap.max(initial=0.0)),
            "max_above_absolute": float(above_gap.max(initial=0.0)),
            # Bounds normalization spans two normalized units from min to max.
            "max_below_normalized_units": float(
                (2.0 * below_gap / value_range).max(initial=0.0)),
            "max_above_normalized_units": float(
                (2.0 * above_gap / value_range).max(initial=0.0)),
        }
    return report


def build_window_index(ep_lengths, obs_horizon: int, pred_horizon: int,
                       pad_tail: bool = True):
    """Sliding-window (ep_idx, t0) index.

    pad_tail=True (the SIMPLE default): one window per frame (t0 up to T-1);
    action blocks that overrun the episode are edge-padded with the last action
    at fetch time (LeRobot semantics, loss unmasked), so the model sees the
    terminal segment of every demonstration. pad_tail=False keeps only action
    blocks that lie inside the episode."""
    index = []
    for ei, T in enumerate(ep_lengths):
        hi = T if pad_tail else T - pred_horizon + 1
        for t0 in range(obs_horizon - 1, hi):
            index.append((ei, t0))
    return index


def pad_state(s: np.ndarray) -> np.ndarray:
    """32-D 'states' -> 36-D (append zeros), matching the model's pad-state-dim=36."""
    if s.shape[-1] == STATE_DIM:
        return s
    pad = np.zeros((*s.shape[:-1], STATE_DIM - s.shape[-1]), dtype=s.dtype)
    return np.concatenate([s, pad], axis=-1)


class PsiG1LeRobotDataset:
    """Sliding-window (obs_horizon, pred_horizon) reader over the parquet episodes.

    __getitem__ -> dict of float32 arrays:
      obs_state : (obs_horizon, 36)  normalized, padded (diffusion-policy conditioning)
      action    : (pred_horizon, 36) bounds-normalized to [-1,1] (diffusion target)
      image     : (obs_horizon, 3, H, W) in [0, 1], when ``load_video``

    Every parquet episode must satisfy either the MP command-history torso
    contract or the Sonic measured-waist contract, and one dataset may not mix
    the two meanings.
    """

    def __init__(self, root: str, obs_horizon: int = 2, pred_horizon: int = 16,
                 normalize: bool = True,
                 load_video: bool = False, image_size=(128, 128),
                 video_key: str = "egocentric", cache_video_ram: bool = False,
                 split: str = "all", val_frac: float = 0.1, pad_tail: bool = True,
                 validate_stats_contract: bool = True,
                 train_episodes: Optional[list] = None):
        if train_episodes is not None:
            train_episodes = validate_train_episodes(train_episodes)
            if split not in ("train", "val") or normalize:
                raise SystemExit("explicit train episodes require split=train|val and normalize=False; "
                                 "bind the training-only normalizer before use")
        self.meta = load_meta(root, include_stats=normalize)
        self.root = self.meta["_root"]
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.normalize = normalize
        self.load_video = bool(load_video)
        self.image_size = tuple(image_size)
        self.video_key = video_key
        self.cache_video_ram = bool(cache_video_ram)
        self._ram = None            # list[ uint8 (T,3,H,W) ] when cache_video_ram
        stats = self.meta.get("stats_psi0") or self.meta.get("stats")
        self.pad_tail = bool(pad_tail)
        self.validate_stats_contract = bool(validate_stats_contract)
        # One entry per loaded parquet episode. ``ambiguous`` is valid but does
        # not establish either torso contract.
        self.torso_contract_modes = []
        self.normalizer = Normalizer(stats) if (normalize and stats) else None

        self.episodes = []          # list of (states[T,32], action[T,36])
        self.video_paths = []       # aligned with episodes (mp4 per episode), or None
        self.index = []             # list of (ep_idx, t0)
        self._vr_cache = {}         # lazy per-process decord VideoReader cache (fork-safe)
        # Bound the per-worker decoder cache; PSI_VR_CACHE controls its size.
        self._vr_cache_max = max(1, int(os.environ.get("PSI_VR_CACHE", 8)))
        import pandas as pd
        import re
        all_pq = sorted(glob.glob(os.path.join(self.root, "data", "**", "*.parquet"), recursive=True))
        self.all_episode_relpaths = tuple(
            os.path.relpath(path, self.root).replace(os.sep, "/") for path in all_pq)
        # deterministic train/val split by episode (last val_frac held out). "all" = no split.
        if split not in ("all", "train", "val"):
            raise ValueError(f"split must be all|train|val, got {split!r}")
        if train_episodes is not None:
            self.train_episode_indices = validate_train_episodes(train_episodes, len(all_pq))
            selected = set(self.train_episode_indices)
            self.held_out_episode_indices = [i for i in range(len(all_pq)) if i not in selected]
            self.episode_indices = (self.train_episode_indices if split == "train"
                                    else self.held_out_episode_indices)
            all_pq = [all_pq[i] for i in self.episode_indices]
        elif split != "all":
            n_val = max(1, round(len(all_pq) * val_frac))
            all_pq = all_pq[:-n_val] if split == "train" else all_pq[-n_val:]
        self.split = split
        self.episode_relpaths = tuple(
            os.path.relpath(path, self.root).replace(os.sep, "/") for path in all_pq)
        for pq in all_pq:
            cols = ["states", "action", PREV_TORSO_RPY_COLUMN, LEG_JOINTS_COLUMN]
            df = pd.read_parquet(pq, columns=cols)
            s = np.stack(df["states"].to_numpy()).astype(np.float32)   # (T,32)
            a = np.stack(df["action"].to_numpy()).astype(np.float32)   # (T,36)
            if s.ndim != 2 or s.shape[1] != STATE_DIM_RAW:
                raise ValueError(
                    f"{pq}: states must have shape (T, {STATE_DIM_RAW}), got {s.shape}")
            if a.ndim != 2 or a.shape[1] != ACTION_DIM or len(a) != len(s):
                raise ValueError(
                    f"{pq}: action must have shape ({len(s)}, {ACTION_DIM}), got {a.shape}")
            prev_torso = np.stack(df[PREV_TORSO_RPY_COLUMN].to_numpy()).astype(np.float32)
            leg = np.stack(df[LEG_JOINTS_COLUMN].to_numpy()).astype(np.float32)
            torso_result = classify_torso_rpy_episode(s, prev_torso, leg)
            if not torso_result.valid:
                raise ValueError(
                    f"{pq}: corrupt torso-state contract: {torso_result.diagnostic}. "
                    "Repair or regenerate the episode; statistics-only repair cannot fix "
                    "row semantics.")
            self.torso_contract_modes.append(torso_result.mode)
            concrete_modes = {
                mode for mode in self.torso_contract_modes
                if mode in (
                    TORSO_CONTRACT_COMMAND_HISTORY,
                    TORSO_CONTRACT_SONIC_CURRENT_WAIST,
                )
            }
            if len(concrete_modes) > 1:
                counts = {
                    mode: self.torso_contract_modes.count(mode)
                    for mode in sorted(concrete_modes)
                }
                raise ValueError(
                    f"{self.root}: dataset mixes incompatible torso-state meanings "
                    f"across episodes: {counts}. Dims 28:31 cannot simultaneously mean "
                    "previous command history and current measured waist RPY. Keep task "
                    "families separate.")
            self.episodes.append((s, a))
            if self.load_video:
                # LeRobot layout: data/chunk-CCC/episode_EEEEEE.parquet ->
                # videos/chunk-CCC/<video_key>/episode_EEEEEE.mp4 (frame i == row i).
                m = re.search(r"chunk-(\d+)/episode_(\d+)\.parquet$", pq.replace(os.sep, "/"))
                chunk, ep = m.group(1), m.group(2)
                vp = os.path.join(self.root, "videos", f"chunk-{chunk}", video_key,
                                  f"episode_{ep}.mp4")
                if not os.path.isfile(vp):
                    raise FileNotFoundError(f"video for {pq} not found at {vp}")
                self.video_paths.append(vp)
        if self.validate_stats_contract and self.normalizer is not None:
            self._validate_observed_bounds()
        self.index = build_window_index([len(s) for s, _ in self.episodes],
                                        obs_horizon, pred_horizon, pad_tail=self.pad_tail)
        if self.load_video and self.cache_video_ram:
            self._build_ram_cache()

    def _validate_observed_bounds(self, rtol=1e-6, atol=1e-6):
        """Reject metadata bounds that would silently clip loaded training rows.

        Wider metadata bounds are allowed (the official release contains harmless
        aggregation slack). Non-finite rows and values outside a bound beyond a
        float32-scale numerical tolerance are hard errors. This prevents NaN loss
        poisoning and label clipping before a training process is launched.
        """
        if not self.episodes:
            raise ValueError("dataset contains no parquet episodes")
        observed = {
            "states": np.concatenate([s for s, _ in self.episodes], axis=0),
            "action": np.concatenate([a for _, a in self.episodes], axis=0),
        }
        stored = {
            "states": (self.normalizer.s_min, self.normalizer.s_max),
            "action": (self.normalizer.a_min, self.normalizer.a_max),
        }
        failures = []
        for name, values in observed.items():
            finite = np.isfinite(values)
            if not finite.all():
                bad = np.argwhere(~finite)
                row, dim = map(int, bad[0])
                failures.append(
                    f"{name} contains {len(bad)} non-finite values; first at "
                    f"row {row}, dim {dim}: {values[row, dim]!r}")
                continue
            actual_min = values.min(axis=0)
            actual_max = values.max(axis=0)
            stored_min, stored_max = stored[name]
            if stored_min.shape != actual_min.shape or stored_max.shape != actual_max.shape:
                failures.append(
                    f"{name} bound shape {stored_min.shape}/{stored_max.shape} does not "
                    f"match loaded rows {actual_min.shape}")
                continue
            low_slack = atol + rtol * np.maximum(np.abs(stored_min), np.abs(actual_min))
            high_slack = atol + rtol * np.maximum(np.abs(stored_max), np.abs(actual_max))
            for side, bad, magnitude, stored_value, actual_value in (
                    ("min", actual_min < stored_min - low_slack,
                     stored_min - actual_min, stored_min, actual_min),
                    ("max", actual_max > stored_max + high_slack,
                     actual_max - stored_max, stored_max, actual_max)):
                if bad.any():
                    dim = int(np.argmax(np.where(bad, magnitude, -np.inf)))
                    failures.append(
                        f"{name}.{side} is narrower than loaded data on "
                        f"{int(bad.sum())}/{len(bad)} dims (worst dim {dim}: "
                        f"stored={stored_value[dim]:.9g}, data={actual_value[dim]:.9g})")
        if failures:
            raise ValueError(
                "normalization metadata would silently clip training rows: "
                + "; ".join(failures)
                + ". Recompute the statistics from this dataset.")

    def _build_ram_cache(self):
        """Decode every episode's frames ONCE into RAM (uint8, resized) so training is
        not decord-per-sample bound. ~T_total * 3 * H * W bytes (e.g. 23.7k frames @
        128^2 ~= 1.1 GB). Forked read-only to DataLoader workers (COW)."""
        import decord
        H, W = self.image_size
        self._ram = []
        for ei, vp in enumerate(self.video_paths):
            vr = decord.VideoReader(vp, width=W, height=H)
            frames = vr.get_batch(list(range(len(vr)))).asnumpy()   # (T,H,W,3) uint8
            self._ram.append(np.ascontiguousarray(frames.transpose(0, 3, 1, 2)))  # (T,3,H,W)
        tot = sum(a.nbytes for a in self._ram) / 1e9
        print(f"[psi_g1] cached {len(self._ram)} episode videos in RAM ({tot:.2f} GB)", flush=True)

    def dataset_fingerprint_scope(self) -> str:
        """Describe which modalities are bound by :meth:`dataset_fingerprint`."""
        return "state-action-normalizer+encoded-video" if self.video_paths else \
            "state-action-normalizer"

    def state_action_rows_fingerprint(self) -> str:
        return state_action_rows_fingerprint(self.episodes)

    def train_episodes_fingerprint(self) -> str:
        """Bind explicit global IDs, ordered paths and raw training rows."""
        if not hasattr(self, "train_episode_indices") or self.split != "train":
            raise SystemExit("train_episodes_fingerprint requires an explicit training subset")
        payload = {
            "rule": EXPLICIT_EPISODE_SPLIT_RULE,
            "train_episodes": self.train_episode_indices,
            "episode_manifest_hash": self.episode_manifest_hash(),
            "state_action_rows_sha256": self.state_action_rows_fingerprint(),
        }
        return hashlib.sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def episode_manifest_hash(self) -> str:
        return episode_manifest_hash(self.episode_relpaths)

    def dataset_fingerprint(self) -> str:
        """Hash rows, normalizer, and (when loaded) episode-aligned video bytes.

        Paths are excluded for portability. For vision training ``video_paths`` is
        populated, so swapping or corrupting a camera stream changes the contract.
        Hashing encoded bytes deliberately binds exact training inputs; a video
        re-encode is therefore a new dataset even if it looks visually equivalent.
        """
        h = hashlib.sha256(b"psi-g1-dataset-v2\0")
        for states, actions in self.episodes:
            for arr in (states, actions):
                a = np.ascontiguousarray(arr, dtype="<f4")
                h.update(np.asarray(a.shape, dtype="<i8").tobytes())
                h.update(a.tobytes())
        if self.normalizer is not None:
            h.update(self.normalizer.contract_hash().encode("ascii"))
        video_paths = getattr(self, "video_paths", [])
        h.update(np.asarray([len(video_paths)], dtype="<i8").tobytes())
        for video_path in video_paths:
            video_hash = hashlib.sha256()
            size = 0
            with open(video_path, "rb") as handle:
                while True:
                    chunk = handle.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    video_hash.update(chunk)
            h.update(np.asarray([size], dtype="<i8").tobytes())
            h.update(video_hash.digest())
        return h.hexdigest()

    def _video_frames(self, ei, frame_ids):
        """Specific frames of episode `ei` -> (n,3,H,W) float[0,1]. RAM cache if built,
        else decord (resize on decode), reader cached per process."""
        ids = list(frame_ids)
        if self._ram is not None:
            return self._ram[ei][ids].astype(np.float32) / 255.0
        import decord
        vr = self._vr_cache.get(ei)
        if vr is None:
            H, W = self.image_size
            # Evict before opening a decoder so peak decoder count stays within the bound.
            # A cache miss reopens the video and seeks to the requested frames.
            if len(self._vr_cache) >= self._vr_cache_max:
                self._vr_cache.pop(next(iter(self._vr_cache)), None)
            vr = decord.VideoReader(self.video_paths[ei], width=W, height=H)
            self._vr_cache[ei] = vr
        frames = vr.get_batch(ids).asnumpy()                  # (n,H,W,3) uint8
        return (frames.astype(np.float32) / 255.0).transpose(0, 3, 1, 2)  # (n,3,H,W)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ei, t0 = self.index[i]
        s, a = self.episodes[ei]
        oh, ph = self.obs_horizon, self.pred_horizon
        s_win = s[t0 - oh + 1: t0 + 1]                  # (oh,32) raw
        a_win = a[t0: t0 + ph]                          # (ph,36) raw
        if a_win.shape[0] < ph:                         # tail window: edge-pad with the
            pad = np.repeat(a_win[-1:], ph - a_win.shape[0], axis=0)   # last action
            a_win = np.concatenate([a_win, pad], axis=0)               # (LeRobot semantics)
        obs_state = self.normalizer.norm_state(s_win) if self.normalizer else s_win
        action = self.normalizer.norm_action(a_win) if self.normalizer else a_win
        out = {
            "obs_state": pad_state(obs_state.astype(np.float32)),
            "action": action.astype(np.float32),
        }
        if self.load_video:
            frame_ids = range(t0 - oh + 1, t0 + 1)      # obs_horizon frames, row == frame
            out["image"] = self._video_frames(ei, frame_ids).astype(np.float32)  # (oh,3,H,W)
        return out
