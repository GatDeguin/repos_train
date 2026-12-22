"""Local, masked trajectories. All temporal operations stay inside the window."""

import numpy as np

from .v17_features import WIDTH, moment, smooth, track


def starts(n, step=4):
    if n < WIDTH or step < 1:
        raise ValueError("invalid clock")
    return np.array(sorted(set(range(0, n - WIDTH + 1, step)) | {n - WIDTH}))


def baseline(w):
    """Identical to V17 on stable 24-frame windows, supports arbitrary stride."""
    lag = 3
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


def arms(x):
    # Shoulder coordinates and signed forearm offsets as in v21_kernel.
    n = len(x)
    ids = [0, 7, 8, 9, 10, 11, 12]
    pos = x[:, :202].astype(float).reshape(n, 101, 2)[:, ids]
    mask = x[:, 404:505].astype(bool)
    pos = np.where(mask[:, ids, None], pos, np.nan)
    axis = pos[:, 1] - pos[:, 2]
    norm = (axis**2).sum(1)
    d = pos[:, [0, 3, 4, 5, 6]] - pos[:, 1:3].mean(1, keepdims=True)
    den = np.where(norm > 0.01, norm, np.nan)[:, None, None]
    p = (
        np.stack(
            [
                (d * axis[:, None]).sum(2),
                d[:, :, 1] * axis[:, 0:1] - d[:, :, 0] * axis[:, 1:2],
            ],
            axis=2,
        )
        / den
    )
    arm = np.column_stack([p, p[:, 3:] - p[:, 1:3], p[:, 3:4] - p[:, 4:5]]).reshape(
        n, -1
    )
    return arm


def bins(x, size=3):
    n, t, d = x.shape
    return moment(x.reshape(n * t // size, size, d)).reshape(n, -1)


BLOCKS = (
    "v17",
    "arm",
    "face",
    "hand",
    "arm_path",
    "face_path",
    "hand_path",
    "arm_delta",
    "face_delta",
    "hand_delta",
)
CONTROLS = ("posture", "energy", "masks")


def describe(x, step=4, warp=False):
    if x.ndim != 2 or x.shape[1] != 505 or not np.isfinite(x).all():
        raise ValueError("expected one finite track")
    offsets = np.arange(WIDTH)
    if warp:
        offsets = np.rint(offsets + 2 * np.sin(np.pi * offsets / (WIDTH - 1))).astype(
            int
        )
    ix = starts(len(x), step)[:, None] + offsets
    raw = np.column_stack([arms(x), track(x)])[ix]
    mask = np.column_stack(
        [
            x[:, 404 + i : 404 + j].astype(float).mean(1)
            for i, j in [(0, 17), (17, 38), (38, 59), (59, 101)]
        ]
    )
    w = smooth(raw.transpose(1, 0, 2)).transpose(1, 0, 2)
    mu = moment(raw)
    delta = np.where(
        np.isfinite(w[:, 1:-2]) & np.isfinite(w[:, 2:-1]), w[:, 3:] - w[:, :-3], np.nan
    )
    out = {
        "v17": baseline(w[:, :, 16:]),
        "posture": np.column_stack([mu, np.sqrt(moment((raw - mu[:, None]) ** 2))]),
        "energy": bins(abs(delta[:, :, 6:10])),
        "masks": mask[ix].reshape(len(ix), -1),
    }
    for name, lo, hi in [("arm", 0, 16), ("face", 16, 30), ("hand", 30, 88)]:
        a = w[:, :, lo:hi]
        center = moment(a)
        out[name] = np.column_stack(
            [center, np.sqrt(moment((a - center[:, None]) ** 2))]
        )
        out[name + "_path"] = bins(a - center[:, None])
        out[name + "_delta"] = bins(delta[:, :, lo:hi])
    return {k: v.astype("f") for k, v in out.items()}


def normalize(train):
    result = {}
    for k in BLOCKS + CONTROLS:
        x = np.concatenate([t[k] for t in train])
        result[k] = (x.mean(0), x.std(0).clip(min=1e-5))
    return result


def scaled(x, stats):
    return {
        k: ((x[k] - v[0]) / v[1]).clip(-4, 4) / np.float32(np.sqrt(len(v[0])))
        for k, v in stats.items()
    }


def embed(z, weights):
    coeff = np.asarray(weights, dtype="f")
    if (
        coeff.shape != (len(BLOCKS),)
        or not np.isfinite(coeff).all()
        or coeff.min() < 0
        or coeff.sum() <= 0
    ):
        raise ValueError("invalid metric")
    return np.column_stack(
        [z[k] * v for k, v in zip(BLOCKS, np.sqrt(coeff / coeff.sum()), strict=True)]
    )
