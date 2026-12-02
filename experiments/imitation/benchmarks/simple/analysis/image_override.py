"""Serve-time raw-frame overrides for closed-loop visual interventions.

Imported by ``experiments/imitation/benchmarks/simple/serve.py`` at load time. numpy + hashlib
only (no torch), so the CPU tests never pull in the model stack.

Modes (SERVE_IMAGE_OVERRIDE): ``blank`` serves the task's mean frame
(SERVE_IMAGE_ASSET), ``shuffle`` a frame drawn from a bank of frames,
``freeze`` the first frame of the episode, ``shift15`` the frame translated by
15 pixels, and ``jitter`` a brightness or contrast change of the same mean
pixel magnitude as ``shift15``.

Every per-request draw is a pure function of (seed, episode_index, step_index):
compared policies must see the SAME intervention at the same (episode, step) even on
different hosts, and a re-sent request must reproduce its own draw. That is why
there is no rng stream and no per-session counter fallback anywhere below, and
why the seed is a constant shared by every compared policy that the operator must
state (SERVE_IMAGE_SEED): inheriting the checkpoint's own seed would give two
policies different interventions at the same (episode, step).
"""
import hashlib
import io
import os

import numpy as np

MODES = ("blank", "shuffle", "freeze", "shift15", "jitter")
# The three modes whose per-request draw is keyed on the seed. They REQUIRE an
# explicit shared SERVE_IMAGE_SEED (see ImageOverride.from_env); blank
# and freeze draw nothing and carry seed=None.
STOCHASTIC_MODES = ("shuffle", "shift15", "jitter")
SEED_ENV = "SERVE_IMAGE_SEED"
# The freeze store lives on the Policy and is listed in Policy._SESSION_STORES,
# which is what gives it the reset / LRU / recency semantics of every other
# per-session map (episode boundaries must clear it).
FREEZE_STORE = "_image_override_first_frame"
SHIFT15_PX = 15
# (dy, dx): the four axis-aligned unit directions at SHIFT15_PX pixels
SHIFT15_DIRECTIONS = ((0, SHIFT15_PX), (0, -SHIFT15_PX),
                      (SHIFT15_PX, 0), (-SHIFT15_PX, 0))
JITTER_KINDS = ("brightness", "contrast")
MATCH_RTOL = 0.005                 # 0.5% relative: the magnitude-match tolerance
_BISECT_MAX_ITERS = 64
_BISECT_MIN_BRACKET = 1e-6         # the objective is a step function: stop here
_BRIGHTNESS_MAX = 255.0            # b in [0, 255]
_CONTRAST_MAX_D = 4.0              # d in [0, 4]           (factor 1 + d)
_CONTRAST_MAX_D_NEG = 0.99         # d in [0, 0.99]        (factor 1 - d >= 0.01)
# Provenance every asset npz carries next to its ``frame`` (blank, (H,W,3)) or
# ``frames`` (shuffle, (N,H,W,3)) uint8 array. A bare frame/frames array is
# refused: without these the request log cannot say which task, camera and
# videos the served pixels came from.
ASSET_META_INT_KEYS = ("every", "n_frames", "n_videos")
ASSET_META_STR_KEYS = ("camera", "data_root_basename", "builder")
ASSET_META_KEYS = ASSET_META_INT_KEYS + ASSET_META_STR_KEYS + ("video_sha256",)
ASSET_META_OPTIONAL_INT_KEYS = ("max_frames",)


# ----- keying -----
def hash_index(tag, seed, episode_index, step_index, modulus):
    """Draw in [0, modulus) from (seed, episode, step); hashlib only.

    Little-endian int64 packing keeps the key byte-identical across hosts and
    numpy builds, so two policies evaluated on different machines select the
    same intervention at the same (episode, step).
    """
    key = tag + np.asarray([int(seed), int(episode_index), int(step_index)],
                           dtype="<i8").tobytes()
    return int.from_bytes(hashlib.sha1(key).digest()[:4], "big") % int(modulus)


def require_protocol_ids(history, mode):
    """(episode_index, step_index), or ValueError.

    Fail closed: a per-session query counter would still produce a "random"
    intervention, but it would no longer be the same one the paired policy
    draws, which silently invalidates the contrast the mode exists for.
    """
    try:
        episode_index = int((history or {})["episode_index"])
        step_index = int((history or {})["step_index"])
    except (KeyError, TypeError, ValueError, OverflowError):
        episode_index = step_index = -1
    if episode_index < 0 or step_index < 0:
        raise ValueError(
            f"SERVE_IMAGE_OVERRIDE={mode} requires nonnegative "
            "history.episode_index and history.step_index; send them from the "
            "SIMPLE client or set SERVE_DERIVE_PROTOCOL_IDS=1")
    return episode_index, step_index


def resolve_protocol_ids(history, derived=None):
    """(episode_index, step_index, source) for an id-needing override.

    PRECEDENCE: a request that already carries valid nonnegative
    ``episode_index`` and ``step_index`` is used verbatim (source ``"client"``),
    so a client that sends ids is honoured unchanged. Only when the client ids
    are absent or negative is the caller-supplied ``derived`` fallback consulted
    (source ``"derived"``). ``(-1, -1, "absent")`` when neither is available --
    the serve loop then leaves ``require_protocol_ids`` to fail closed (this is
    the SERVE_DERIVE_PROTOCOL_IDS=off path).

    Pure: same (history ids, derived) in, same tuple out; it never advances a
    counter (the serve loop owns the per-Policy derivation state). The id parse
    mirrors ``require_protocol_ids`` / ``derive_request_seed`` byte for byte so a
    non-numeric id falls back rather than raising here.
    """
    try:
        episode_index = int((history or {})["episode_index"])
        step_index = int((history or {})["step_index"])
    except (KeyError, TypeError, ValueError, OverflowError):
        episode_index = step_index = -1
    if episode_index >= 0 and step_index >= 0:
        return episode_index, step_index, "client"
    if derived is not None:
        d_episode, d_step = int(derived[0]), int(derived[1])
        if d_episode >= 0 and d_step >= 0:
            return d_episode, d_step, "derived"
    return -1, -1, "absent"


def optional_episode_index(history):
    """The episode id when the client sent a usable one, else None (freeze)."""
    try:
        episode_index = int((history or {})["episode_index"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    return episode_index if episode_index >= 0 else None


# ----- frame helpers -----
def check_frame(img):
    """Validate the RAW client frame.

    Resizing or converting here would change the very preprocessing pipeline
    the intervention is supposed to hold fixed, so a surprising frame is an
    error rather than something to coerce.
    """
    img = np.asarray(img)
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[-1] != 3:
        raise ValueError(
            "image override expects a raw uint8 (H,W,3) frame, got "
            f"dtype={img.dtype} shape={img.shape}")
    return img


def shift_frame(img, dy, dx):
    """Translate by (dy, dx) with edge replication (pad + crop)."""
    h, w = img.shape[:2]
    pad = max(abs(int(dy)), abs(int(dx)))
    padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    top, left = pad - int(dy), pad - int(dx)
    return np.ascontiguousarray(padded[top:top + h, left:left + w])


def shift15(img, seed, episode_index, step_index):
    """SHIFT-15: integer translation, direction drawn per (seed, ep, step)."""
    idx = hash_index(b"shift15", seed, episode_index, step_index,
                     len(SHIFT15_DIRECTIONS))
    dy, dx = SHIFT15_DIRECTIONS[idx]
    return shift_frame(img, dy, dx), (dy, dx)


def _mean_abs_delta(out, base):
    return float(np.mean(np.abs(out - base)))


def _to_uint8(frame):
    """The bytes actually served: one rounding to the byte lattice."""
    return np.rint(frame).astype(np.uint8)


def _brightness(base, sign, b):
    return np.clip(base + sign * b, 0.0, 255.0)


def _contrast(base, mean, sign, d):
    return np.clip(mean + (1.0 + sign * d) * (base - mean), 0.0, 255.0)


def jitter_max_magnitude(kind, sign):
    """Upper end of the magnitude bracket for one (kind, sign) pair.

    The contrast factor ``1 + sign*d`` is constrained POSITIVE: a factor of
    zero or below does not attenuate contrast, it flattens the frame to its
    mean and then INVERTS it, which is a different intervention than the one
    the mode is meant to apply. Hence d <= 0.99 (factor >= 0.01) on the negative side.
    """
    if kind == "brightness":
        return _BRIGHTNESS_MAX
    return _CONTRAST_MAX_D if sign > 0 else _CONTRAST_MAX_D_NEG


def _match_magnitude(objective, hi, target):
    """Smallest magnitude in [0, hi] whose objective reaches `target`.

    `objective` is measured on the ROUNDED uint8 output -- the bytes the client
    actually receives -- so it is a monotone nondecreasing STEP function of the
    magnitude, not a continuous one. Bisection therefore cannot be run to a
    fixed-point tolerance: it runs until the value lands inside
    MATCH_RTOL*target or the bracket falls below _BISECT_MIN_BRACKET, and then
    reports the CLOSEST value seen. When clipping caps the reachable magnitude
    below the target the boundary is returned with matched=False rather than a
    magnitude that does not mean what it says.
    """
    tol = MATCH_RTOL * target
    zero = objective(0.0)
    if abs(zero - target) <= tol:
        return 0.0, zero, True
    top = objective(hi)
    if abs(top - target) <= tol:
        return float(hi), top, True
    if top < target:                    # unreachable: clipping caps it here
        return float(hi), top, False
    # closest-so-far starts at whichever bracket end is nearer the target
    if abs(zero - target) < abs(top - target):
        best_m, best_value = 0.0, zero
    else:
        best_m, best_value = float(hi), top
    best_err = abs(best_value - target)
    lo, high = 0.0, float(hi)
    for _ in range(_BISECT_MAX_ITERS):
        if high - lo < _BISECT_MIN_BRACKET:
            break
        mid = 0.5 * (lo + high)
        value = objective(mid)
        err = abs(value - target)
        if err < best_err:
            best_m, best_value, best_err = mid, value, err
        if err <= tol:
            return mid, value, True
        if value < target:
            lo = mid
        else:
            high = mid
    return best_m, best_value, best_err <= tol


# Deterministic fallback order over (kind, sign), as offsets from the drawn
# pair: the draw itself, then the same kind with the opposite sign, then the
# other kind at the drawn sign, then the other kind with the opposite sign.
_JITTER_FALLBACKS = ((0, 0), (0, 1), (1, 0), (1, 1))


def _jitter_candidates(kind, sign):
    """The four (kind, sign) pairs in fallback order from the drawn pair."""
    drawn = JITTER_KINDS.index(kind)
    return [(JITTER_KINDS[(drawn + dk) % 2], sign if not ds else -sign)
            for dk, ds in _JITTER_FALLBACKS]


def _jitter_attempt(base, mean, kind, sign, target):
    """(magnitude, achieved, matched, frame) for one (kind, sign) pair."""
    if kind == "brightness":
        def transform(m):
            return _brightness(base, sign, m)
    else:
        def transform(m):
            return _contrast(base, mean, sign, m)

    def objective(m):
        return _mean_abs_delta(_to_uint8(transform(m)).astype(np.float64), base)

    magnitude, achieved, matched = _match_magnitude(
        objective, jitter_max_magnitude(kind, sign), target)
    return magnitude, achieved, matched, _to_uint8(transform(magnitude))


def jitter(img, seed, episode_index, step_index):
    """JITTER: photometric change matched in pixel magnitude to SHIFT-15.

    The point of the control is that the corruption severity (mean |pixel
    delta|) equals SHIFT-15's while the scene information is kept, so the
    target is measured from this frame's own SHIFT-15 output, not from a
    constant. The match is judged on the SERVED BYTES (mean|rint(f(m)) - x| on
    the uint8 output), because that -- not the float transform before rounding
    -- is what the policy sees.

    BRIGHTNESS MOVES WHOLE LEVELS ONLY: its objective steps through ~integer
    values, so a SHIFT-15 target (generally not near an integer) is often
    unreachable inside 0.5%. That is expected, and falling back to CONTRAST is
    the intended behaviour of this mode, not an error. The fallback order is
    fixed and deterministic -- drawn pair, same kind / opposite sign, other
    kind / drawn sign, other kind / opposite sign -- so paired policies on
    different hosts still serve the same frame. FAIL CLOSED: if none of the
    four reaches the target, ValueError; a frame is never served unmatched.
    """
    base = img.astype(np.float64)
    mean = float(base.mean())
    shifted, _ = shift15(img, seed, episode_index, step_index)
    target = _mean_abs_delta(shifted.astype(np.float64), base)
    # one 4-way draw carries both categorical choices (kind, sign)
    draw = hash_index(b"jitter", seed, episode_index, step_index, 4)
    drawn_kind = JITTER_KINDS[draw % 2]
    drawn_sign = 1 if (draw // 2) % 2 == 0 else -1
    attempts = []
    for index, (kind, sign) in enumerate(_jitter_candidates(drawn_kind,
                                                            drawn_sign)):
        magnitude, achieved, matched, out = _jitter_attempt(
            base, mean, kind, sign, target)
        attempts.append((kind, sign, achieved))
        if matched:
            realized = {"kind": kind, "sign": sign, "magnitude": magnitude,
                        "target": target, "achieved": achieved,
                        "matched": True, "drawn_kind": drawn_kind,
                        "drawn_sign": drawn_sign, "fallback_index": index}
            return out, realized
    raise ValueError(
        "jitter cannot match the SHIFT-15 magnitude on this frame: target="
        f"{target:.6f}, best achieved per (kind, sign) = "
        + ", ".join(f"{k}{'+' if s > 0 else '-'}={a:.6f}"
                    for k, s, a in attempts)
        + f" (tolerance {MATCH_RTOL:g} relative)")


# ----- assets -----
def read_asset_bytes(path):
    """The whole asset file, read ONCE. Every derived fact comes from these."""
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except OSError as exc:
        raise ValueError(
            f"cannot read image-override asset {path!r}: {exc}") from exc


def _meta_scalar(entries, key, path):
    value = entries[key].reshape(-1)
    if value.size != 1:
        raise ValueError(
            f"image-override asset {path!r} metadata {key!r} must be a scalar, "
            f"got shape {entries[key].shape}")
    return value[0]


def read_asset_meta(entries, path):
    """Asset provenance as plain Python types, from the npz's meta arrays.

    The npz's own sha256 pins the bytes but says nothing about WHERE they came
    from, and a blank/shuffle intervention whose asset was built from the wrong task or
    camera is a silently wrong experiment. Every asset carries this block; a
    bare frame/frames array is refused rather than served without provenance.

    ``video_sha256`` is a per-video list, which does not belong in a per-request
    log record: its LENGTH and a sha256 over the concatenated hex strings identify
    the same source set in two fields.
    """
    missing = [k for k in ASSET_META_KEYS if k not in entries]
    if missing:
        raise ValueError(
            f"image-override asset {path!r} is missing provenance {missing}: "
            f"store {list(ASSET_META_KEYS)} next to the frame array (a bare "
            "frame/frames array cannot say which task, camera or videos it came from)")
    meta = {}
    for key in ASSET_META_INT_KEYS:
        meta[key] = int(_meta_scalar(entries, key, path))
    for key in ASSET_META_STR_KEYS:
        meta[key] = str(_meta_scalar(entries, key, path))
    for key in ASSET_META_OPTIONAL_INT_KEYS:
        if key in entries:
            meta[key] = int(_meta_scalar(entries, key, path))
    shas = [str(s) for s in entries["video_sha256"].reshape(-1)]
    meta["video_sha256_count"] = len(shas)
    meta["video_sha256_digest"] = hashlib.sha256(
        "".join(shas).encode("utf-8")).hexdigest()
    return meta


def load_asset(path, key, ndim):
    """(array, meta, sha256) from ONE read of the npz asset, or ValueError.

    The file is read once into memory and BOTH the content id and the arrays
    are derived from those same bytes: hashing the path and then reopening it
    lets the file change in between, so the log would pin a file that was
    never served (TOCTOU).
    """
    blob = read_asset_bytes(path)
    sha256 = hashlib.sha256(blob).hexdigest()
    wanted_meta = set(ASSET_META_KEYS) | set(ASSET_META_OPTIONAL_INT_KEYS)
    try:
        # Decoding happens inside the try (a corrupt member raises here); the
        # provenance is VALIDATED outside it, so its own ValueError is not
        # rewritten into "cannot read".
        with np.load(io.BytesIO(blob), allow_pickle=False) as data:
            files = list(data.files)
            array = np.asarray(data[key]) if key in files else None
            entries = {k: np.asarray(data[k]) for k in files
                       if k in wanted_meta}
    except Exception as exc:            # unreadable / not an npz: fail at load
        raise ValueError(
            f"cannot read image-override asset {path!r}: {exc!r}") from exc
    meta = read_asset_meta(entries, path) if array is not None else None
    if array is None:
        raise ValueError(
            f"image-override asset {path!r} has no {key!r} array "
            f"(found {sorted(files)})")
    if array.dtype != np.uint8 or array.ndim != ndim or array.shape[-1] != 3:
        raise ValueError(
            f"image-override asset {path!r} array {key!r} must be uint8 with "
            f"{ndim} dims ending in 3, got dtype={array.dtype} "
            f"shape={array.shape}")
    return array, meta, sha256


class ImageOverride:
    """One resolved intervention: mode + asset + seed, applied per request."""

    STORE_NAME = FREEZE_STORE

    def __init__(self, mode, asset_path=None, seed=None, expected_task=None):
        mode = str(mode).strip().lower()
        if mode not in MODES:
            raise ValueError(
                f"SERVE_IMAGE_OVERRIDE must be one of {MODES} or 'none', "
                f"got {mode!r}")
        self.mode = mode
        # blank and freeze draw nothing, so a seed on them would be a recorded
        # field that means nothing; it is dropped rather than echoed.
        self.seed = (None if mode not in STOCHASTIC_MODES or seed is None
                     else int(seed))
        self.expected_task = (None if expected_task is None
                              else str(expected_task))
        self.asset_path = None
        self.asset_sha256 = None
        self.asset_meta = None
        self.bank_task = None
        self.crosses_task = None
        self._frame = None
        self._frames = None
        if mode in ("blank", "shuffle"):
            if not asset_path:
                raise ValueError(
                    f"SERVE_IMAGE_OVERRIDE={mode} requires "
                    "SERVE_IMAGE_ASSET=<path.npz>")
            self.asset_path = str(asset_path)
            key, ndim = ("frame", 3) if mode == "blank" else ("frames", 4)
            array, self.asset_meta, self.asset_sha256 = load_asset(
                self.asset_path, key, ndim)
            if mode == "blank":
                self._frame = array
            else:
                self._frames = array
                if self._frames.shape[0] < 2:
                    raise ValueError(
                        "shuffle asset needs at least 2 frames, got "
                        f"{self._frames.shape[0]} in {self.asset_path!r}")
            self._check_task()

    def _check_task(self):
        """Bind the asset's source task to the task actually being served.

        BLANK is a within-task null -- the task's OWN mean frame -- so an asset
        built from another data root is simply the wrong intervention and is
        refused. SHUFFLE is the opposite: its bank may deliberately come
        from another task, so the crossing is RECORDED, never refused.
        """
        self.bank_task = self.asset_meta["data_root_basename"]
        if self.expected_task is None:
            return
        if self.mode == "blank":
            if self.bank_task != self.expected_task:
                raise ValueError(
                    f"blank asset {self.asset_path!r} was built from data root "
                    f"{self.bank_task!r}, but this server is evaluating "
                    f"{self.expected_task!r}; the BLANK null is the task's own "
                    "mean frame")
        else:
            self.crosses_task = self.bank_task != self.expected_task

    @classmethod
    def from_env(cls, env=None, expected_task=None):
        """Resolve SERVE_IMAGE_OVERRIDE/ASSET/SEED; None when no override is set.

        Every drawing mode requires an explicit SERVE_IMAGE_SEED shared by all
        compared policies, so the interventions at a given (episode, step) do
        not depend on the checkpoint.
        """
        env = os.environ if env is None else env
        mode = (env.get("SERVE_IMAGE_OVERRIDE") or "").strip().lower()
        if mode in ("", "none"):
            return None
        seed_text = (env.get(SEED_ENV) or "").strip()
        seed = None
        if seed_text:
            try:
                seed = int(seed_text)
            except ValueError as exc:
                raise ValueError(
                    f"{SEED_ENV} must be an integer, got {seed_text!r}"
                ) from exc
        elif mode in STOCHASTIC_MODES:
            raise ValueError(
                f"SERVE_IMAGE_OVERRIDE={mode} requires an explicit "
                f"{SEED_ENV}=<int>: the intervention draw must be a "
                "constant shared by every compared policy, not the "
                "checkpoint's own seed (paired policies would otherwise see "
                "different interventions at the same (episode, step))")
        asset = (env.get("SERVE_IMAGE_ASSET") or "").strip() or None
        # the asset is meaningful only for the two bank-backed modes; the
        # others must not inherit a stale path into their record.
        return cls(mode,
                   asset_path=(asset if mode in ("blank", "shuffle") else None),
                   seed=seed, expected_task=expected_task)

    def describe(self):
        """Configured identity of the intervention."""
        record = {"mode": self.mode, "asset_path": self.asset_path,
                  "asset_sha256": self.asset_sha256, "seed": self.seed,
                  "asset_meta": self.asset_meta,
                  "expected_task": self.expected_task}
        if self.mode == "shuffle":
            record["bank_task"] = self.bank_task
            record["crosses_task"] = self.crosses_task
        return record

    def record(self, realized):
        """describe() plus the parameters actually drawn for one request."""
        return dict(self.describe(), realized=realized)

    def _require_seed(self):
        """Fail closed on a drawing mode built without a seed.

        from_env() already refuses this, so it can only be reached by a direct
        construction; hash_index() would otherwise die on int(None) mid-episode.
        """
        if self.seed is None:
            raise ValueError(
                f"SERVE_IMAGE_OVERRIDE={self.mode} requires a seed "
                f"({SEED_ENV}); it draws per (seed, episode, step)")
        return self.seed

    def _asset_frame(self, img, frame):
        if frame.shape != img.shape:
            raise ValueError(
                f"image-override asset frame {frame.shape} does not match the "
                f"served frame {img.shape}; assets are per-task and per-camera")
        return np.array(frame, dtype=np.uint8, copy=True)

    def _freeze(self, img, history, store_get, store_put):
        episode = optional_episode_index(history)
        entry = store_get() if store_get is not None else None
        # A new episode_index refreshes the frame even without a reset flag:
        # two episodes served back to back must not share one frozen frame.
        first = entry is None or (episode is not None and entry[0] != episode)
        if first:
            frame = np.array(img, dtype=np.uint8, copy=True)
            if store_put is not None:
                store_put((episode, frame))
            frozen_from = episode
        else:
            frozen_from, frame = entry
        return (np.array(frame, dtype=np.uint8, copy=True),
                {"frozen_from_episode": frozen_from, "first_query": first})

    def apply(self, img, history=None, *, store_get=None, store_put=None):
        """Replace the raw frame; returns (uint8 frame, realized parameters).

        `store_get` / `store_put` address ONLY this override's own per-session
        store (freeze); nothing else in the request is touched.
        """
        img = check_frame(img)
        if self.mode == "blank":
            return self._asset_frame(img, self._frame), {}
        if self.mode == "shuffle":
            episode, step = require_protocol_ids(history, self.mode)
            k = hash_index(b"shuffle", self._require_seed(), episode, step,
                           self._frames.shape[0])
            return self._asset_frame(img, self._frames[k]), {"k": k}
        if self.mode == "freeze":
            return self._freeze(img, history, store_get, store_put)
        if self.mode == "shift15":
            episode, step = require_protocol_ids(history, self.mode)
            out, (dy, dx) = shift15(img, self._require_seed(), episode, step)
            return out, {"dy": dy, "dx": dx}
        episode, step = require_protocol_ids(history, self.mode)
        return jitter(img, self._require_seed(), episode, step)
