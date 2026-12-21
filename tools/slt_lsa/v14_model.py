"""V14 offline diagnostic. The model receives only one 16 Hz geometric track."""

from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .v13_signal import signal

LAGS = (2, 3, 5, 8)
PROBES = (
    "v14",
    "blank",
    "static",
    "shuffle",
    "reverse",
    "no_head",
    "no_face",
    "no_hands",
)


def descriptors(y, valid):
    """Absolute excursions, turns and repeated turns on uninterrupted runs.

    A reversal is bounded by its smaller leg, so a lone outlier cannot
    produce a large sustained oscillation. Summaries contain no clock or ID.
    """
    y = np.asarray(y, float)
    valid = np.broadcast_to(np.asarray(valid, bool), y.shape)
    out = []
    missing = np.vstack((np.zeros(y.shape[1], int), np.cumsum(~valid, axis=0)))

    def collect(a, ok):
        z = np.where(ok, a, 0.0)
        count = np.maximum(ok.sum(0), 1)
        out.extend(
            (z.sum(0) / count, np.sqrt((z * z).sum(0) / count), z.max(0, initial=0.0))
        )

    for lag in LAGS:
        d = y[lag:] - y[:-lag]
        seen = missing[lag + 1 :] == missing[: -(lag + 1)]
        collect(abs(d), seen)
        back, forth = d[:-lag], d[lag:]
        turns = np.where(back * forth < 0, np.minimum(abs(back), abs(forth)), 0.0)
        both = seen[lag:] & seen[:-lag]
        collect(turns, both)
        collect(np.minimum(turns[lag:], turns[:-lag]), both[lag:] & both[:-lag])
    return np.concatenate(out)


def _combine(parts):
    # Every region starts with the same total prior variance after scaling.
    return np.concatenate(parts), np.concatenate(
        [np.full(v.size, np.sqrt(v.size)) for v in parts]
    )


def _features(x, drop=None):
    parts = signal(x)
    body, face, hands = (parts[k].astype(float) for k in ("head", "face", "hands"))
    q = parts["quality"]
    m = x[:, 404:505].astype(bool)
    ok = (q[:, 0] == 1) & m[:, :5].all(1)
    tracked = (q[:, 4] == 1) & (
        np.linalg.norm(x[:, 168:170].astype(float) - x[:, 132:134], axis=1) > 0.01
    )
    # Mesh nose in the interocular frame plus nose/eye and nose/ear offsets.
    yaw = np.column_stack([face[:, 0], body[:, 2], body[:, 4]])
    head = np.column_stack([body[:, :2], face[:, 1:3], body[:, [3, 5]]])
    brows = np.column_stack(
        [face[:, 3:9].reshape(len(q), 3, 2).mean(2), face[:, 9:11], face[:, 14]]
    )
    wrist = hands[:, :28].reshape(len(q), 2, 7, 2)
    # A hand must be visible from wrist through all fingers for a sample.
    seen = (q[:, 5:7] == 1) & (q[:, 0:1] == 1)
    palms = np.stack(
        [
            wrist[:, :, 0, 0],
            wrist[:, :, 0, 1],
            wrist[:, :, 3, 0],
            wrist[:, :, 3, 1],
            np.linalg.norm(wrist[:, :, 2] - wrist[:, :, 3], axis=2),
            np.linalg.norm(wrist[:, :, 3] - wrist[:, :, 6], axis=2),
        ],
        axis=2,
    )

    def summary(v, mask, reg):
        return (
            descriptors(v, mask[:, None])
            if drop != reg
            else np.zeros(v.shape[1] * 9 * len(LAGS))
        )

    # The yaw proxy depends on two regions. Dropping either must remove it.
    joint = ok & tracked
    yawstat = summary(yaw, joint, "no_head")
    headstat = summary(head, joint, "no_head")
    if drop == "no_face":
        yawstat.fill(0)
        headstat.fill(0)
    manual = np.stack([summary(palms[:, j], seen[:, j], "no_hands") for j in (0, 1)])
    return _combine(
        [yawstat, headstat, summary(brows, tracked, "no_face"), manual.max(0)]
    )


def features(x, drop=None):
    return _features(np.asarray(x), drop)[0]


def _fit(x, y, norm):
    # Solve two class-balanced logistic objectives. Training only.
    center = x.mean(0)
    scale = np.maximum(x.std(0), 1.0e-5)
    z = np.clip((x - center) / scale, -4, 4) / norm
    betas = []
    losses = []
    for j in range(2):
        valid = y[:, j] >= 0
        a = z[valid]
        b = y[valid, j]
        if set(b) != {0, 1}:
            raise ValueError("insufficient classes")
        weight = 0.5 / np.bincount(b)[b]

        def objective(w, a=a, b=b, weight=weight):
            f = a @ w[:-1] + w[-1]
            err = (expit(f) - b) * weight
            penalty = 0.025
            value = weight @ (np.logaddexp(0.0, f) - b * f) + 0.5 * penalty * (
                w[:-1] @ w[:-1]
            )
            return value, np.r_[a.T @ err + penalty * w[:-1], err.sum()]

        opt = minimize(
            objective,
            np.zeros(a.shape[1] + 1),
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1e-12, "maxiter": 300},
        )
        if not opt.success or not np.isfinite(opt.fun):
            raise ValueError("optimization failed")
        betas.append(opt.x)
        losses.append(opt.fun)
    return {
        "center": center,
        "scale": scale,
        "norm": norm,
        "weights": np.stack(betas, axis=1),
        "cut": np.zeros(2),
        "loss": np.array(losses),
    }


def score(model, x):
    v = np.asarray(x, dtype=float)
    if (
        not np.isfinite(v).all()
        or v.ndim not in (1, 2)
        or v.shape[-1] != len(model["center"])
    ):
        raise ValueError("invalid descriptors")
    z = np.clip((v - model["center"]) / model["scale"], -4, 4) / model["norm"]
    w = model["weights"]
    return z @ w[:-1] + w[-1] - model["cut"]


def train(x, y, t, c, norm):
    if np.intersect1d(t, c).size:
        raise ValueError("training/calibration overlap")
    d = _fit(x[t], y[t], norm)
    z = score(d, x[c])
    for j, p in enumerate((0.75, 0.89)):
        neg = y[c, j] == 0
        if not neg.any():
            raise ValueError("empty calibration")
        d["cut"][j] = np.quantile(z[neg, j], p)
    return d


def load_model(path: Path):
    with np.load(path, allow_pickle=False) as f:
        d = dict(f)
    n = len(d["center"])
    shapes = {
        "center": (n,),
        "scale": (n,),
        "norm": (n,),
        "weights": (n + 1, 2),
        "cut": (2,),
        "loss": (2,),
    }
    if (
        set(d) != set(shapes)
        or not all(
            d[k].shape == s and np.isfinite(d[k]).all() for k, s in shapes.items()
        )
        or np.min(d["scale"]) <= 0
        or np.min(d["norm"]) <= 0
    ):
        raise ValueError("invalid V14 model")
    return d
