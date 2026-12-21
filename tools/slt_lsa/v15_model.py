"""Single-track multiple-instance learning. Input: one array of poses, 16 Hz."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .v13_signal import signal
from .v14_local import windows

TAU = 0.35
MODES = ("v15", "shuffle", "reverse", "no_face", "no_hands", "static", "blank")
# Windowed Fourier energy of first differences. Never difference across a missing point.
MATRIX = np.exp(-2j * np.pi * np.outer(np.arange(23), np.arange(1, 12)) / 23)
ORDER = np.random.default_rng(61434).permutation(24)


def coordinates(x):
    s = signal(x)
    f, h, q = (s[k].astype(float) for k in ("face", "head", "quality"))
    p = x[:, :202].astype(float).reshape(len(x), 101, 2)
    m = x[:, 404:505].astype(bool)
    a = p[:, 59:]
    eye = a[:, 25] - a[:, 7]
    d = np.linalg.norm(eye, axis=1)
    tilt = eye[:, 1] / np.maximum(d, 1e-4)
    axis = eye / np.maximum(d, 1e-4)[:, None] ** 2
    temples = -(axis * (a[:, 24] + a[:, 41]) * 0.5).sum(1)
    head = np.column_stack([f[:, 0], temples, h[:, 2], h[:, 4], f[:, 1], h[:, 1], tilt])
    valid = (q[:, 0] == 1) & (q[:, 4] == 1) & (d > 1e-4) & m[:, :5].all(1)
    face = np.column_stack(
        [
            (f[:, 3] + f[:, 4]) * 0.5,
            (f[:, 5] + f[:, 6]) * 0.5,
            f[:, 14],
            (f[:, 7] + f[:, 8]) * 0.5,
            f[:, 9],
            f[:, 10],
            f[:, 11:13].mean(1),
        ]
    )
    body = s["hands"][:, :28].reshape(len(x), 2, 7, 2).astype(float)
    streams = [head, face]
    masks = [valid, valid]
    for j in (0, 1):
        hand = body[:, j]
        palm = hand[:, 1]
        size = np.linalg.norm(palm, axis=1)
        fingers = hand[:, 2:] / np.maximum(size, 0.02)[:, None, None]
        lens = np.linalg.norm(fingers, axis=-1)
        pointer = fingers[:, 1]
        gap = np.linalg.norm(pointer - fingers[:, 2], axis=1)
        opening = np.linalg.norm(pointer - fingers[:, 0], axis=1)
        shape = np.column_stack(
            [
                hand[:, 0],
                pointer,
                pointer[:, 0] - fingers[:, 2, 0],
                lens[:, 1] - lens[:, 2:].mean(1),
                gap,
                opening,
                lens.mean(1),
            ]
        )
        streams.append(shape)
        masks.append((q[:, 0] == 1) & (q[:, 5 + j] == 1) & (size > 0.02))
    return np.column_stack(streams), np.column_stack(
        [
            np.broadcast_to(b[:, None], a.shape)
            for a, b in zip(streams, masks, strict=True)
        ]
    )


def describe(a, seen):
    """[window, time, channel] to [window, channel, feature]."""
    d = np.diff(a, axis=1)
    ok = seen[:, 1:] & seen[:, :-1]
    d = np.where(ok, d, 0.0)
    count = ok.sum(1).clip(1)
    energy = np.abs(d.transpose(0, 2, 1) @ MATRIX) / count[..., None]
    pieces = [
        np.abs(d).sum(1) / count,
        d.sum(1) / count,
        np.sqrt((d * d).sum(1) / count),
    ]
    for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 6), (6, 11)):
        pieces.append(np.linalg.norm(energy[:, :, lo:hi], axis=2))
    missing = np.pad(np.cumsum(~seen, axis=1), ((0, 0), (1, 0), (0, 0)))
    for lag in (2, 4, 7):
        mask = missing[:, lag + 1 :] == missing[:, : -lag - 1]
        move = np.where(mask, a[:, lag:] - a[:, :-lag], 0)
        left, right = move[:, :-lag], move[:, lag:]
        turn = np.where(left * right < 0, np.minimum(np.abs(left), np.abs(right)), 0)
        pieces.extend([np.abs(move).max(1), turn.max(1), turn.mean(1)])
    return np.stack(pieces, axis=2)


def blocks(stream, mask):
    z = describe(stream, mask)
    head = z[:, :7]
    face = z[:, 7:14]
    hands = z[:, 14:].reshape(len(z), 2, 9, -1)
    # Keep the more active hand per channel, plus synchrony of motion.
    manual = np.take_along_axis(
        hands, np.argmax(hands[..., 0], axis=1)[:, None, :, None], 1
    )[:, 0]
    power = np.stack(
        [
            q[:, :, 2].mean(1)
            for q in (
                head[:, :4],
                head[:, 4:],
                face[:, :4],
                face[:, 4:],
                manual[:, :2],
                manual[:, 2:],
            )
        ],
        1,
    )
    i, j = np.triu_indices(6, 1)
    joint = np.sqrt(power[:, i] * power[:, j])
    return [
        head.reshape(len(z), -1),
        face.reshape(len(z), -1),
        manual.reshape(len(z), -1),
        joint,
    ]


def extract(x, modes=MODES):
    a, m = coordinates(x)
    ticks = windows(len(x))
    ix = np.array(ticks)[:, None] + np.arange(24)
    a, m = a[ix], m[ix]
    base = blocks(a, m)
    norm = np.concatenate([np.full(b.shape[1], np.sqrt(b.shape[1])) for b in base])
    vals = {}
    for mode in modes:
        if mode == "v15":
            parts = base
        elif mode == "shuffle":
            parts = blocks(a[:, ORDER], m[:, ORDER])
        elif mode == "reverse":
            parts = blocks(a[:, ::-1], m[:, ::-1])
        elif mode in ("no_face", "no_hands"):
            keep = [2] if mode == "no_face" else [0, 1]
            parts = [b if i in keep else np.zeros_like(b) for i, b in enumerate(base)]
        elif mode == "blank":
            parts = blocks(np.zeros_like(a), np.zeros_like(m))
        elif mode == "static":
            parts = blocks(
                np.repeat(a[:, 12:13], 24, axis=1), np.repeat(m[:, 12:13], 24, axis=1)
            )
        else:
            raise ValueError(mode)
        vals[mode] = np.column_stack(parts)
        if not np.isfinite(vals[mode]).all():
            raise ValueError("nonfinite window")
    return vals, norm


def combine(logits, sizes, tau):
    """Stable normalized pooling, with its derivative for each instance."""
    start = np.r_[0, np.cumsum(sizes)[:-1]]
    if tau == 0:
        return np.add.reduceat(logits, start) / sizes, np.repeat(1 / sizes, sizes)
    top = np.maximum.reduceat(logits, start)
    e = np.exp((logits - np.repeat(top, sizes)) / tau)
    denom = np.add.reduceat(e, start)
    return top + tau * np.log(denom / sizes), e / np.repeat(denom, sizes)


def objective(w, z, sizes, labels, weights, tau):
    bag, grad = combine(z @ w[:-1] + w[-1], sizes, tau)
    err = (expit(bag) - labels) * weights
    val = weights @ (np.logaddexp(0.0, bag) - labels * bag) + 0.0125 * (w[:-1] @ w[:-1])
    return val, np.r_[z.T @ (grad * np.repeat(err, sizes)) + 0.025 * w[:-1], err.sum()]


def linear(net, x):
    return np.clip((x - net["center"]) / net["scale"], -4, 4) / net["norm"]


def predict(net, mat):
    z = linear(net, mat)
    values = z @ net["coef"][:-1] + net["coef"][-1] - net["cut"]
    scores = np.array(
        [combine(a, np.array([len(a)]), float(net["tau"]))[0][0] for a in values.T]
    )
    return scores, values


def train(mats, y, fit, cal, norm):
    """Use only clip labels for fitting. Calibration never contributes to scaling."""
    if np.intersect1d(fit, cal).size:
        raise ValueError("calibration leakage")
    sizes = np.array([len(mats[i]) for i in fit])
    stack = np.vstack([mats[i] for i in fit])
    weight = np.repeat(1 / sizes, sizes)
    center = np.average(stack, axis=0, weights=weight)
    scale = np.sqrt(np.average((stack - center) ** 2, axis=0, weights=weight)).clip(
        1e-5
    )
    base = {"center": center, "scale": scale, "norm": norm}
    z = linear(base, stack)
    start = np.zeros((len(center) + 1, 2))
    nets = {}
    for name, tau in (("mean", 0.0), ("v15", TAU)):
        w = start.copy()
        for j in range(2):
            known = y[fit, j] >= 0
            label = y[fit[known], j]
            if set(label) != {0, 1}:
                raise ValueError("missing class")
            obs = z[np.repeat(known, sizes)]
            args = (obs, sizes[known], label, 0.5 / np.bincount(label)[label], tau)
            result = minimize(
                objective,
                w[:, j],
                args=args,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 300, "ftol": 1e-12, "gtol": 1e-7},
            )
            if not result.success or not np.isfinite(result.x).all():
                raise ValueError(result.message)
            w[:, j] = result.x
        net = {**base, "coef": w, "tau": np.asarray(tau), "cut": np.zeros(2)}
        pred = np.array([predict(net, mats[i])[0] for i in cal])
        net["cut"] = np.array(
            [
                np.quantile(pred[y[cal, j] == 0, j], p)
                for j, p in enumerate((0.75, 0.89))
            ]
        )
        nets[name] = net
        start = w
    return nets
