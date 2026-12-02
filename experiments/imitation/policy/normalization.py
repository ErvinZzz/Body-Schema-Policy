"""Checkpoint-compatible state and action normalization."""

import hashlib
import json

import numpy as np


def _stat(stats: dict, key: str, field: str) -> np.ndarray:
    return np.asarray(stats[key][field], dtype=np.float32)


class Normalizer:
    """Scale states and actions with training bounds.

    Degenerate states become zero. Degenerate action coordinates retain
    their training target and decode to the recorded lower bound.
    """

    ILL_EPS = 1e-4
    MODES = ("official",)

    def __init__(self, stats: dict, mode: str = "official"):
        if mode not in self.MODES:
            raise ValueError(f"normalizer mode must be one of {self.MODES}, got {mode!r}")
        self.mode = mode
        self.s_mean = _stat(stats, "states", "mean")
        raw_s_std = _stat(stats, "states", "std")
        if not np.isfinite(raw_s_std).all() or np.any(raw_s_std < 0):
            raise ValueError("normalization vector states.std must be finite and non-negative")
        self.s_std = np.clip(raw_s_std, 1e-6, None)
        self.s_min = _stat(stats, "states", "min")
        self.s_max = _stat(stats, "states", "max")
        self.a_min = _stat(stats, "action", "min")
        self.a_max = _stat(stats, "action", "max")
        state_shapes = {tuple(a.shape) for a in (
            self.s_mean, self.s_std, self.s_min, self.s_max)}
        action_shapes = {tuple(a.shape) for a in (self.a_min, self.a_max)}
        if len(state_shapes) != 1 or next(iter(state_shapes), ()) == ():
            raise ValueError(
                "state normalization vectors must be non-empty and have identical 1-D shapes")
        if len(action_shapes) != 1 or next(iter(action_shapes), ()) == ():
            raise ValueError(
                "action normalization vectors must be non-empty and have identical 1-D shapes")
        if self.s_mean.ndim != 1 or self.a_min.ndim != 1:
            raise ValueError("normalization vectors must be one-dimensional")
        for name, value in (
                ("states.mean", self.s_mean), ("states.std", self.s_std),
                ("states.min", self.s_min), ("states.max", self.s_max),
                ("action.min", self.a_min), ("action.max", self.a_max)):
            if not np.isfinite(value).all():
                raise ValueError(f"normalization vector {name} contains non-finite values")
        if np.any(self.s_max < self.s_min) or np.any(self.a_max < self.a_min):
            raise ValueError("normalization max values must be greater than or equal to min values")
        self._a_rng = np.clip(self.a_max - self.a_min, 1e-6, None)
        self._s_rng = np.clip(self.s_max - self.s_min, 1e-6, None)
        # A dim is degenerate when |max-min| < eps*(|max|+|min|+1e-8).
        self.s_ill = np.abs(self.s_max - self.s_min) < self.ILL_EPS * (
            np.abs(self.s_max) + np.abs(self.s_min) + 1e-8)
        self.a_ill = np.abs(self.a_max - self.a_min) < self.ILL_EPS * (
            np.abs(self.a_max) + np.abs(self.a_min) + 1e-8)

    # The three maps follow the SIMPLE reference transforms.
    def norm_state(self, s):
        out = 2.0 * (s - self.s_min) / self._s_rng - 1.0
        out = np.where(self.s_ill[: s.shape[-1]], 0.0, out)     # degenerate dims -> 0
        out = np.clip(out, -1.0, 1.0)
        out = np.nan_to_num(out, nan=0.0)
        return out.astype(np.float32)

    def norm_action(self, a):
        out = 2.0 * (a - self.a_min) / self._a_rng - 1.0
        out = np.where(self.a_ill[: a.shape[-1]], a, out)       # degenerate dims pass through
        out = np.clip(out, -1.0, 1.0)
        return out.astype(np.float32)

    def denorm_action(self, a):
        out = (a + 1.0) * 0.5 * self._a_rng + self.a_min
        # A degenerate dim has zero range, so it decodes to its recorded value.
        out = np.where(self.a_ill[: a.shape[-1]], self.a_min[: a.shape[-1]], out)
        return out.astype(np.float32)

    def state_dict(self) -> dict:
        """Portable normalization contract embedded in new checkpoints."""
        return {
            "version": 1,
            "mode": self.mode,
            "ill_eps": self.ILL_EPS,
            "state_dim": int(self.s_mean.shape[0]),
            "action_dim": int(self.a_min.shape[0]),
            "states": {
                "mean": self.s_mean.tolist(),
                "std": self.s_std.tolist(),
                "min": self.s_min.tolist(),
                "max": self.s_max.tolist(),
            },
            "action": {
                "min": self.a_min.tolist(),
                "max": self.a_max.tolist(),
            },
        }

    @classmethod
    def from_state_dict(cls, state: dict):
        """Reconstruct a normalizer without consulting a mutable dataset path."""
        if int(state.get("version", -1)) != 1:
            raise ValueError(f"unsupported normalizer contract version {state.get('version')!r}")
        if float(state.get("ill_eps", cls.ILL_EPS)) != cls.ILL_EPS:
            raise ValueError(
                f"normalizer ILL_EPS mismatch: checkpoint={state.get('ill_eps')} code={cls.ILL_EPS}")
        stats = {"states": state["states"], "action": state["action"]}
        obj = cls(stats, mode=state["mode"])
        state_dim = int(state["state_dim"])
        action_dim = int(state["action_dim"])
        for name, value in (
                ("states.mean", obj.s_mean), ("states.std", obj.s_std),
                ("states.min", obj.s_min), ("states.max", obj.s_max)):
            if value.shape != (state_dim,):
                raise ValueError(
                    f"embedded {name} has shape {value.shape}, expected ({state_dim},)")
        for name, value in (("action.min", obj.a_min), ("action.max", obj.a_max)):
            if value.shape != (action_dim,):
                raise ValueError(
                    f"embedded {name} has shape {value.shape}, expected ({action_dim},)")
        return obj

    def contract_hash(self) -> str:
        payload = json.dumps(
            self.state_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
