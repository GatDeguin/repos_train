"""Fixed motion measurements from one compact 16 Hz track. No corpus statistics."""

import numpy as np
from scipy.ndimage import convolve1d

from .v14_local import windows
from .v16_model import geometry

WIDTH = 24
REGIONS = {"face": slice(0, 14), "hands": slice(14, 72), "all": slice(0, 72)}
KERNEL = np.array([1, 4, 6, 4, 1], float) / 16


def track(x):
    if x.ndim != 2 or x.shape[1] not in (505, 508) or len(x) < WIDTH:
        raise ValueError("expected at least 24 observations from one track")
    return geometry(x).numpy().astype(float)


def smooth(a):
    # Mass-normalized finite filter. Keep long gaps unobserved.
    valid = np.isfinite(a)
    mass = convolve1d(valid.astype(float), KERNEL, axis=0, mode="nearest")
    z = convolve1d(np.where(valid, a, 0.0), KERNEL, axis=0, mode="nearest")
    return np.where(mass >= 0.49, z / np.maximum(mass, 1e-8), np.nan)


def moment(x):
    valid = np.isfinite(x)
    return np.where(valid, x, 0.0).sum(1) / valid.sum(1).clip(1)


def measure(a, stable=True):
    if a.ndim != 2 or a.shape[1] != 72 or len(a) < WIDTH:
        raise ValueError("invalid compact measurements")
    starts = np.array(windows(len(a)))
    # Bound the receptive field to each candidate window.
    w = a[starts[:, None] + np.arange(WIDTH)]
    if stable:
        w = smooth(w.transpose(1, 0, 2)).transpose(1, 0, 2)
    lag = 3 if stable else 1
    center = moment(w)
    spread = np.sqrt(moment((w - center[:, None, :]) ** 2))
    d = (w[:, lag:] - w[:, :-lag]) / lag
    interior = np.ones_like(d, dtype=bool)
    for j in range(1, lag):
        interior &= np.isfinite(w[:, j : j + d.shape[1]])
    d = np.where(interior, d, np.nan)
    avg = moment(abs(d))
    direction = moment(d)
    # Oppositely signed displacements at a common scale highlight reversals.
    left = w[:, 4:-4] - w[:, :-8]
    right = w[:, 8:] - w[:, 4:-4]
    complete = np.isfinite(w[:, :-8])
    for j in range(1, 9):
        complete &= np.isfinite(w[:, j : j + len(w[0]) - 8])
    turn = np.where(
        complete,
        np.where(left * right < 0, np.minimum(abs(left), abs(right)), 0.0),
        np.nan,
    )
    reversal = moment(turn)
    early = moment(w[:, :8])
    late = moment(w[:, -8:])
    shift = np.where(
        np.isfinite(w[:, :8]).any(1) & np.isfinite(w[:, -8:]).any(1), late - early, 0.0
    )
    out = np.column_stack([center, spread, avg, direction, reversal, shift]).astype("f")
    if not np.isfinite(out).all():
        raise ValueError("nonfinite feature")
    return out


def features(x, stable=True):
    return measure(track(x), stable)
