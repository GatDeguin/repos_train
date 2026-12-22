"""Weakly supervised, time-shift invariant visual evidence for one binary contrast."""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist
from scipy.special import expit, softmax

WIDTH = 16
COUNT = 65 - WIDTH
SEED = 20019
CUES = ("v20", "global", "posture", "duration", "coverage", "shuffle")


def shuffled(z):
    return z[np.random.default_rng(SEED).permutation(len(z))]


def windows(z):
    if z.shape != (64, 14) or not np.isfinite(z).all():
        raise ValueError("invalid body series")
    x = z[np.arange(COUNT)[:, None] + np.arange(WIDTH)]
    c = x - x.mean(1, keepdims=True)
    velocity = np.gradient(c, axis=1) * 4
    return np.concatenate(
        [t.reshape(COUNT, 4, 4, 14).mean(2).reshape(COUNT, -1) for t in (c, velocity)],
        axis=1,
    )


def similarity(w, anchors, scale):
    if scale <= 0:
        raise ValueError("invalid bandwidth")
    return np.exp(-cdist(w, anchors, metric="sqeuclidean") / (2 * scale))


def summary(f, method):
    if method == "global":
        z = f["z"]
        return np.r_[
            z.mean(0), z.std(0), (z - z.mean(0)).ravel(), np.diff(z, axis=0).ravel()
        ]
    return f[method]


def learn(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if not (
        x.ndim == 2 and len(y) == len(x) and set(y) == {0, 1} and np.isfinite(x).all()
    ):
        raise ValueError("two classes required")
    sd = x.std(0)
    scale = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 1e-7) / np.sqrt(
        x.shape[1]
    )
    centered = (x - x.mean(0)) * scale
    mass = 0.5 / np.bincount(y.astype(int))[y.astype(int)]

    def objective(p):
        w = p[:-1]
        z = centered @ w + p[-1]
        g = mass * (expit(z) - y)
        return mass @ (np.logaddexp(0, z) - y * z) + 0.05 * (w @ w), np.r_[
            centered.T @ g + 0.1 * w, g.sum()
        ]

    opt = minimize(
        objective,
        np.zeros(x.shape[1] + 1),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not opt.success or not np.isfinite(opt.fun):
        raise ValueError("failed to converge")
    coef = opt.x[:-1] * scale
    return {
        "coef": coef.tolist(),
        "bias": float(opt.x[-1] - x.mean(0) @ coef),
        "loss": float(opt.fun),
    }


def templates(bank, ids):
    return np.concatenate([windows(bank[i]["z"])[::8] for i in ids])


def fit(bank, ids, y):
    anchors = templates(bank, ids)
    scale = float(np.median(pdist(anchors, "sqeuclidean")))
    feats = [similarity(windows(bank[i]["z"]), anchors, scale).max(0) for i in ids]
    cards = {"v20": learn(feats, y)}
    for name in CUES[1:-1]:
        cards[name] = learn([summary(bank[i], name) for i in ids], y)
    return {"train": ids, "scale": scale, "cards": cards}


def score(z, anchors, model):
    s = similarity(windows(z), anchors, model["scale"])
    card = model["cards"]["v20"]
    terms = s.max(0) * card["coef"]
    margin = float(terms.sum() + card["bias"])
    curve = softmax(s / 0.05, axis=0) @ terms + card["bias"] / COUNT
    if not np.isfinite(margin) or abs(curve.sum() - margin) > 1e-7:
        raise ValueError("evidence mismatch")
    peak = int(np.argmax(curve if margin > 0 else -curve))
    return {"margin": margin, "peak": peak, "curve": curve.tolist()}


def control(z, start):
    # Equal length, no shared samples. Ties resolved by the earlier interval.
    e = np.linalg.norm(np.diff(z, axis=0), axis=1)
    sums = np.convolve(e, np.ones(WIDTH - 1), mode="valid")
    return min(
        (abs(sums[t] - sums[start]), t) for t in range(COUNT) if abs(t - start) >= WIDTH
    )[1]


def interpolate(z, t):
    if not 0 <= t < COUNT:
        raise ValueError("bad offset")
    left = max(t - 1, 0)
    right = min(t + WIDTH, len(z) - 1)
    a = z.copy()
    if t == 0:
        a[:WIDTH] = z[right]
    elif right < t + WIDTH:
        a[t:] = z[left]
    else:
        a[t:right] = np.linspace(z[left], z[right], WIDTH + 2)[1:-1]
    return a


def predict(features, anchors, model, locked=None):
    if features is None:
        return None
    z = features["z"]
    main = score(z, anchors, model)
    margins = {
        "v20": main["margin"],
        "shuffle": score(shuffled(z), anchors, model)["margin"],
    }
    for name, card in model["cards"].items():
        if name != "v20":
            margins[name] = float(summary(features, name) @ card["coef"] + card["bias"])
    peak = main["peak"]
    a, b = (peak, control(z, peak)) if locked is None else locked
    erased = [score(interpolate(z, t), anchors, model)["margin"] for t in (a, b)]
    return {"main": main, "margins": margins, "positions": [a, b], "erased": erased}
