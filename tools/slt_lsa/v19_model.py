"""Symmetric pair metric. Neither its encoder nor its comparator reads references."""

import hashlib

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.special import expit

from .transfer import digest
from .v13_data import verified_json
from .v13_train import configure
from .v14_data import load_pose
from .v14_single import certified
from .v17_features import measure, track
from .v17_infer import WEIGHTS as OLD17
from .v17_train import SEEDS, readnet
from .v18_infer import WEIGHTS as OLD18
from .visual import indices

BASE = "ee7c57746495aacebed4afc463ce2a4a131e7ba2d7fd84223cdf49a7876109e4"
NATIVE = "a88acb58c976c12e0994088634e4d5fb9a934e9c6b28a4d1ef73b579c63c665a"
REVIEW = "23142282c5d7561f9863a1bd2f48e647521e576de30768c69ec95e11a11c52ba"
SELECT = "2ec3c4848735ff00b092d2d92e741dfef0cd95dfb1bfac83c40709720e6befd7"
METHODS = (
    "v19",
    "v17",
    "v18",
    "duration",
    "coverage",
    "posture",
    "shuffle",
    "random",
    "uniform",
    "old17",
    "old18",
)
STEPS = 64


def admission(root, c, native=False, strict=False):
    folder = root / "source19"
    k = c["key"]
    review = verified_json(folder / "review.json", REVIEW)[k]
    item = verified_json(folder / "selected.json", SELECT)[k]
    from .v14_data import read

    scan = read(folder / "scans" / (k + ".json"))
    if (
        scan["key"] != k
        or scan["video"] != c["video"]
        or not certified(scan, review, 0, c["frames"], c["fps"])
    ):
        raise ValueError("not an admitted take")
    if native:
        m = verified_json(root / "replay19/manifest.json", NATIVE)[k]
        with np.load(root / "replay19" / (k + ".npz"), allow_pickle=False) as f:
            x = f["x"]
        if (
            m["video"] != c["video"]
            or not m["native"]
            or hashlib.sha256(x.tobytes()).hexdigest() != m["pose"]
            or x.shape != (c["samples"], 505)
            or x.dtype != np.float16
        ):
            raise ValueError("invalid native replay")
    else:
        x = load_pose(folder / "x" / (k + ".npz"), k, c["pose"])
    if len(x) != c["samples"] or not np.isfinite(x).all():
        raise ValueError("clock or values")
    i, j = c["start"], c["end"]
    if strict:
        pad = min(0.5, float(item["prev"] or 0.5))
        times = indices(c["frames"], c["fps"]) / c["fps"]
        i = max(i, int(np.searchsorted(times, pad - 1e-8)))
        j = min(
            j,
            int(
                np.searchsorted(
                    times, pad + float(item["end"]) - float(item["start"]) - 1e-8
                )
            ),
        )
    if not 0 <= i <= j - 24 or j > len(x):
        raise ValueError("invalid time bounds")
    return x[i:j]


def resample(a, allow_missing=False):
    if a.ndim != 2 or len(a) < 2:
        raise ValueError("expected a time series")
    grid = np.arange(len(a))
    t = np.linspace(0, len(a) - 1, STEPS)
    out = np.empty((STEPS, a.shape[1]))
    for i, v in enumerate(a.T):
        seen = np.isfinite(v)
        if not seen.any():
            if not allow_missing:
                raise ValueError("empty body channel")
            out[:, i] = np.nan
            continue
        out[:, i] = np.interp(t, grid[seen], v[seen])
        if allow_missing:
            out[~seen[np.rint(t).astype(int)], i] = np.nan
    return out


def body(x):
    if x.ndim != 2 or x.shape[1] not in (505, 508) or len(x) < 24:
        raise ValueError("invalid sequence")
    joints = [0, 7, 8, 9, 10, 11, 12]
    p = x[:, :202].astype(float).reshape(len(x), 101, 2)[:, joints]
    m = x[:, 404:505][:, joints]
    if (
        not np.isfinite(p).all()
        or not np.isin(m, [0, 1]).all()
        or np.min(m.mean(0)) < 0.75
    ):
        raise ValueError("body not observed")
    p = np.where(m[:, :, None].astype(bool), p, np.nan)
    axis = p[:, 1] - p[:, 2]
    scale = np.sum(axis**2, 1)
    good = scale > 0.01
    if good.mean() < 0.75:
        raise ValueError("shoulder coverage")
    q = p[:, [0, 3, 4, 5, 6]] - (p[:, 1:2] + p[:, 2:3]) / 2
    den = np.where(good, scale, np.nan)[:, None]
    u = (q * axis[:, None]).sum(2) / den
    v = (q[:, :, 1] * axis[:, None, 0] - q[:, :, 0] * axis[:, None, 1]) / den
    z = np.stack([u, v], axis=-1)
    vec = np.concatenate([z, z[:, 3:5] - z[:, 1:3]], axis=1).reshape(len(x), 14)
    return gaussian_filter1d(resample(vec), 1.25, axis=0, mode="nearest")


def coverage(x):
    a = x[:, 404 + 17 : 404 + 59].reshape(len(x), 2, 21).astype(float)
    return np.r_[a.mean(axis=(0, 2)), (a[:, :, 0] > 0).all(1).mean()]


class Encoder:
    def __init__(self, root):
        configure()
        self.nets = {}
        base = verified_json(root / "r19/base.json", BASE)["cards"]
        for code in ("v17", "v18", "old17", "old18"):
            old = code.startswith("old")
            ver = code[-2:]
            path = root / ("r" + ver if old else "r19")
            cards = (
                verified_json(path / "weights.json", OLD17 if ver == "17" else OLD18)[
                    "cards"
                ]
                if old
                else []
            )
            models = []
            for j in range(5) if old else [0]:
                for seed in SEEDS:
                    prefix = (
                        (str(j) + "-" + ("stable" if ver == "17" else "v18"))
                        if old
                        else code
                    )
                    name = f"{prefix}-{seed}.safetensors"
                    table = cards[j]["models"] if old else base
                    if digest(path / name) != table[name]["sha"]:
                        raise ValueError("bad baseline")
                    models.append(readnet(path / name))
            self.nets[code] = models

    @torch.inference_mode()
    def __call__(self, x):
        v = body(x)
        y = body(np.random.default_rng(19000 + len(x)).permutation(x))
        z = torch.from_numpy(measure(resample(track(x), True)))
        data = {
            "v19": v,
            "duration": np.array([np.log(len(x))]),
            "coverage": coverage(x),
            "shuffle": y,
        }
        for name, nets in self.nets.items():
            data[name] = (
                torch.cat([m.net[:3](m.normalize(z)) for m in nets], 1)
                .numpy()
                .astype(float)
            )
        return data


def attributes(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("incompatible observations")
    if a.ndim == 1:
        return abs(a - b)
    c, d = a - a.mean(0), b - b.mean(0)
    return np.r_[
        abs(a.mean(0) - b.mean(0)),
        abs(a.std(0) - b.std(0)),
        np.sqrt(((c - d) ** 2).mean(0)),
        np.sqrt((np.diff(c - d, axis=0) ** 2).mean(0)),
    ]


def vector(a, b, method):
    if method not in METHODS:
        raise ValueError("unknown method")
    name = "v19" if method in ("random", "uniform", "posture") else method
    x = attributes(a[name], b[name])
    return x[:14] if method == "posture" else x


def objective(p, x, y, weights):
    z = x @ p[:-1] + p[-1]
    v = (np.logaddexp(0, z) - y * z) @ weights + 0.05 * (p[:-1] @ p[:-1])
    g = (expit(z) - y) * weights
    return v, np.r_[x.T @ g + 0.1 * p[:-1], g.sum()]


def learn(x, y, uniform=False):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if (
        x.ndim != 2
        or len(x) != len(y)
        or not np.isfinite(x).all()
        or (x < 0).any()
        or set(y) != {0, 1}
    ):
        raise ValueError("invalid two-class comparison")
    sd = x.std(0)
    scale = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 1e-7)
    xs = x * scale
    if uniform:
        xs = xs.mean(1, keepdims=True)
    center = xs.mean(0)
    mass = 0.5 / np.bincount(y.astype(int))[y.astype(int)]
    fit = minimize(
        objective,
        np.zeros(xs.shape[1] + 1),
        args=(xs - center, y, mass),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, None)] * xs.shape[1] + [(None, None)],
        options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not fit.success or not np.isfinite(fit.fun):
        raise ValueError("fit did not converge")
    w = fit.x[:-1]
    threshold = float(center @ w - fit.x[-1])
    coef = scale * (w[0] / len(scale) if uniform else w)
    return {"coef": coef.tolist(), "threshold": threshold, "loss": float(fit.fun)}


def apply(vec, card):
    d = float(np.asarray(card["coef"]) @ vec)
    t = card["threshold"]
    if not np.isfinite([d, t]).all():
        raise ValueError("invalid score")
    return {"distance": d, "threshold": t, "same": bool(d <= t)}
