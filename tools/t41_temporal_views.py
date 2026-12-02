"""T41 native-time descriptors and two views of the same admitted clip.

The descriptors are computed on the complete native sequence *before* either
view selects frames.  ``fixed48`` preserves the historical rounded-linspace
indices, including repeated indices on short clips.  ``physical16`` selects
nearest existing frames on a 16 Hz clock, includes the last frame, and removes
duplicates.  Neither view interpolates coordinates or truncates a clip.

These are offline research representations: the static intervention uses a
whole-clip mean, and duration is supplied explicitly.  They do not establish
causal streaming or linguistic evidence.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

K = 104
FEATURE_DIM = 12 * K + 1
LAGS_SECONDS = (1.0 / 16.0, 4.0 / 16.0)
DEFAULT_SEED = 411602


def _clock(n_frames: int, fps: float) -> tuple[int, float]:
    if isinstance(n_frames, (bool, np.bool_)):
        raise ValueError("n_frames must be a positive integer")
    n = int(n_frames)
    if n != n_frames or n < 1:
        raise ValueError("n_frames must be a positive integer")
    rate = float(fps)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("fps must be finite and positive")
    if not math.isfinite((n - 1) / rate):
        raise ValueError("native clock is not finite")
    return n, rate


def sample_indices(n_frames: int, fps: float, view: str) -> np.ndarray:
    """Return native frame indices for one complete-clip view.

    Nearest-frame ties use NumPy's round-to-even rule.  The final frame is
    retained even when it lies between two 16 Hz grid points.
    """
    n, rate = _clock(n_frames, fps)
    if view == "fixed48":
        return np.rint(np.linspace(0, n - 1, 48)).astype(np.int64)
    if view != "physical16":
        raise ValueError(f"unknown temporal view: {view!r}")
    last_time = (n - 1) / rate
    grid_last = int(np.floor(np.nextafter(last_time * 16.0, np.inf)))
    grid = np.arange(grid_last + 1, dtype=np.float64) / 16.0
    ix = np.rint(grid * rate).astype(np.int64)
    ix = np.clip(ix, 0, n - 1)
    return np.unique(np.concatenate((ix, np.array([n - 1], np.int64))))


def sampling_receipt(n_frames: int, fps: float, view: str) -> dict:
    """Summarize the actual clock without including source coordinates."""
    n, rate = _clock(n_frames, fps)
    ix = sample_indices(n, rate, view)
    distinct = np.unique(ix)
    dt = np.diff(distinct).astype(np.float64) / rate
    elapsed = (n - 1) / rate
    return {
        "view": view,
        "native_frames": n,
        "native_fps": rate,
        "sampled_frames": int(len(ix)),
        "distinct_sampled_frames": int(len(distinct)),
        "duplicate_samples": int(len(ix) - len(distinct)),
        "native_frames_retained_fraction": float(len(distinct) / n),
        "last_timestamp_seconds": elapsed,
        "effective_hz": float((len(distinct) - 1) / elapsed) if elapsed else None,
        "min_step_seconds": float(dt.min()) if len(dt) else None,
        "median_step_seconds": float(np.median(dt)) if len(dt) else None,
        "max_step_seconds": float(dt.max()) if len(dt) else None,
        "first_and_last_retained": bool(ix[0] == 0 and ix[-1] == n - 1),
    }


def _intervene(x: np.ndarray, m: np.ndarray, kind: str, seed: int):
    if kind == "original":
        return x, m
    if kind == "zero":
        return np.zeros_like(x), m
    if kind == "static":
        # x has already been sanitized at missing landmarks. Accumulate in
        # float64 so a long clip does not unnecessarily degrade the mean.
        count = m.sum(axis=0)
        mean = x.sum(axis=0, dtype=np.float64) / np.maximum(count[:, None], 1)
        return np.where(m[..., None], mean[None], 0).astype(np.float32), m
    if kind == "reverse":
        return x[::-1].copy(), m[::-1].copy()
    if kind == "shuffle":
        groups = defaultdict(list)
        for t, row in enumerate(np.packbits(m, axis=1)):
            groups[row.tobytes()].append(t)
        out = x.copy()
        rng = np.random.default_rng(seed)
        for ids in groups.values():
            out[ids] = x[rng.permutation(ids)]
        return out, m
    raise ValueError(f"unknown geometry intervention: {kind!r}")


def features(
    x: np.ndarray,
    m: np.ndarray,
    fps: float,
    duration: float,
    kind: str = "original",
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Build ``[F, 12*K+1]`` descriptors in the native physical clock.

    Feature blocks, in order, are absolute xy, anchor-relative xy, two physical
    velocities, presence, anchor presence, two velocity-presence masks, and
    log(duration). The lags are 1/16 and 1/4 seconds. For each native frame, a
    lag uses the latest existing frame at or before ``t-lag`` and divides by
    the *actual* elapsed time. No preceding frame means a missing velocity.

    Geometry interventions happen before all derived features. Missing input
    coordinates may contain NaN/inf; valid coordinates must be finite. A real
    frame with no visible landmarks is retained as a real frame. Padding is a
    separate responsibility of the batching/model code.
    """
    x = np.asarray(x, dtype=np.float32)
    m = np.asarray(m, dtype=bool)
    if x.ndim != 3 or x.shape[1:] != (K, 2):
        raise ValueError(f"expected x shaped [F,{K},2], got {x.shape}")
    if m.shape != x.shape[:2]:
        raise ValueError("coordinate and landmark-mask shapes differ")
    n, rate = _clock(len(x), fps)
    d = float(duration)
    if not math.isfinite(d) or d <= 0:
        raise ValueError("duration must be finite and positive")
    if not np.isfinite(x[m]).all():
        raise ValueError("a present landmark has non-finite coordinates")
    x = np.where(m[..., None], x, 0.0).astype(np.float32)
    m = m.copy()
    x, m = _intervene(x, m, kind, seed)

    local = x.copy()
    local_mask = m.copy()
    for start, end in ((33, 54), (54, 75), (75, K)):
        local[:, start:end] = x[:, start:end] - x[:, start:start + 1]
        local_mask[:, start:end] = m[:, start:end] & m[:, start:start + 1]
    local = np.where(local_mask[..., None], local, 0.0)

    times = np.arange(n, dtype=np.float64) / rate
    # An allowance of a few floating-point ulps preserves exact native-grid
    # coincidences (e.g. 1/16 s at 16 fps), without changing physical lags.
    tolerance = 8 * np.finfo(np.float64).eps * max(1.0, float(times[-1]))
    deltas, delta_masks = [], []
    for lag in LAGS_SECONDS:
        previous = np.searchsorted(times, times - lag + tolerance, side="right") - 1
        has_previous = previous >= 0
        previous = np.maximum(previous, 0)
        dt = times - times[previous]
        has_previous &= dt > 0
        dm = m & m[previous] & has_previous[:, None]
        denominator = np.where(has_previous, dt, 1.0)
        velocity = (x - x[previous]) / denominator[:, None, None]
        deltas.append(np.where(dm[..., None], velocity, 0.0).astype(np.float32))
        delta_masks.append(dm)

    out = np.concatenate(
        [x.reshape(n, -1), local.reshape(n, -1)]
        + [v.reshape(n, -1) for v in deltas]
        + [m, local_mask] + delta_masks
        + [np.full((n, 1), math.log(d), dtype=np.float32)],
        axis=1,
    ).astype(np.float32)
    if out.shape != (n, FEATURE_DIM) or not np.isfinite(out).all():
        raise ValueError("non-finite or malformed native-time descriptors")
    return out


# An explicit alias also supports callers that prefer the descriptive name.
compute_features = features
