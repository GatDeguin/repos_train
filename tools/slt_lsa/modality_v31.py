"""Exploratory nonmanual cues. Never inject a question or a negation in the decoder."""

from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.model_selection import GroupKFold

from .regions_v31 import LOCK, REPORT
from .v15_text_score import read
from .v16_model import geometry
from .v21_data import save
from .v22_data import data
from .v25_train import TASK, write_arrays
from .v26_data import verify
from .v30_data import legacy, tokens
from .v31_blind import KEYS, get_pair

TASKS = ("question", "no")
MODES = ("dynamic", "posture", "duration", "tracking", "reverse", "shuffle", "permuted")


def label(text):
    return ["?" in text or "¿" in text, "no" in tokens(text)]


def moments(x):
    valid = np.isfinite(x)
    n = valid.sum(0).clip(1)
    u = np.where(valid, x, 0).sum(0) / n
    sd = np.sqrt((np.where(valid, x - u, 0) ** 2).sum(0) / n)
    return u, sd


def features(x, mode):
    if mode == "duration":
        return np.array([np.log(len(x))])
    if mode == "tracking":
        return np.r_[
            np.isfinite(x).mean(0),
            np.abs(np.diff(np.isfinite(x).astype(float), axis=0)).mean(0),
        ]
    if mode == "reverse":
        x = x[::-1]
    if mode == "shuffle":
        x = x[np.random.default_rng(3107 + len(x)).permutation(len(x))]
    mu, sd = moments(x)
    if mode == "posture":
        return np.r_[mu, sd]
    k = max(1, len(x) // 3)
    early, late = moments(x[:k])[0], moments(x[-k:])[0]
    trajectory = [mu, sd, late - early, late - mu]
    for delay in [1, 3, 6]:
        d = x[delay:] - x[:-delay]
        d[
            ~np.logical_and.reduce(
                [np.isfinite(x[j : j + len(d)]) for j in range(delay + 1)]
            )
        ] = np.nan
        speed, spread = moments(abs(d))
        a, b = d[:-delay], d[delay:]
        turns = moments(
            np.where(
                np.isfinite(a + b),
                np.where(a * b < 0, np.minimum(abs(a), abs(b)), 0),
                np.nan,
            )
        )[0]
        trajectory.extend([speed, spread, turns])
    return np.concatenate(trajectory)


def auc(y, z):
    pos = z[y]
    neg = z[~y]
    if not len(pos) or not len(neg):
        return None
    return float(((pos[:, None] > neg) + 0.5 * (pos[:, None] == neg)).mean())


def ridge(x, y):
    mu = x.mean(0)
    sd = x.std(0).clip(1e-6)
    h = ((x - mu) / sd).clip(-5, 5)
    b = y.mean(0)
    coef = np.linalg.solve(h.T @ h + len(h) * np.eye(h.shape[1]), h.T @ (y - b))
    return {"mu": mu, "sd": sd, "coef": coef, "b": b}


def apply(net, x):
    return ((x - net["mu"]) / net["sd"]).clip(-5, 5) @ net["coef"] + net["b"]


def trajectories(x):
    return geometry(x).numpy()[:, :14].astype(float)


def training(root):
    examples = list(legacy(root))
    inventory = data(root)[0] + list(
        read(root / "lab25/task.json", TASK)["rows"].values()
    )
    src = {r["key"]: r for r in inventory}
    groups = np.array([src[k]["group"] for k, *_ in examples])
    episodes = [src[k]["episode"] for k, *_ in examples]
    verify(len(set(zip(groups, episodes, strict=True))) == len(set(episodes)) == 45)
    verify(len(examples) == 486 and len(set(groups)) == 42)
    y = np.array([label(t) for k, p, t, g in examples])
    x = [
        trajectories(
            p[0][
                np.rint(
                    np.linspace(0, len(p[0]) - 1, round(len(p[0]) * 12.5 / 16))
                ).astype(int)
            ]
        )
        for k, p, t, g in examples
    ]
    verify(min(map(len, x)) >= 7)
    folds = list(GroupKFold(n_splits=6).split(groups, groups=groups))
    stats = {}
    raw = {}
    full = np.stack([features(a, "dynamic") for a in x])
    fold_id = np.empty(len(x), int)
    for mode in MODES:
        z = (
            full
            if mode in ("dynamic", "permuted")
            else np.stack([features(a, mode) for a in x])
        )
        verify(np.isfinite(z).all())
        out = np.zeros(y.shape)
        for i, (tr, te) in enumerate(folds):
            verify(not set(groups[tr]) & set(groups[te]))
            train_y = y[tr]
            if mode == "permuted":
                train_y = np.random.default_rng(3101 + i).permutation(train_y)
            train_x = z if mode not in ("reverse", "shuffle") else full
            out[te] = apply(ridge(train_x[tr], train_y), z[te])
            fold_id[te] = i
        if mode == "dynamic":
            net = ridge(z, y)
        stats[mode] = {}
        for j, name in enumerate(TASKS):
            local = []
            for g in np.unique(groups):
                s = groups == g
                value = auc(y[s, j], out[s, j])
                if value is not None:
                    local.append(value)
            stats[mode][name] = {
                "auc": auc(y[:, j], out[:, j]),
                "groups": len(local),
                "within": mean(local),
                "positives": int(y[:, j].sum()),
            }
        raw[mode] = out.tolist()
    h = write_arrays(root / "r31/modality.safetensors", net)
    stamp = save(
        root / "r31/modality_fit.json",
        {
            "after": REPORT,
            "exploratory": True,
            "weights": h,
            "summary": stats,
            "pred": raw,
            "groups": groups.tolist(),
            "fold": fold_id.tolist(),
            "truth": y.tolist(),
        },
    )
    return net, stamp


def scan(net, pair):
    paths = [trajectories(x) for x in pair]
    t = np.arange(0, min(map(len, pair)), 6)
    # Fixed 4.8 s windows. No editorial time or word count.
    curves = {}
    for mode in ("dynamic", "reverse", "shuffle"):
        z = []
        for x in paths:
            windows = []
            for j in t:
                a = max(0, min(int(j) - 30, len(x) - 60))
                windows.append(features(x[a : a + 60], mode))
            z.append(apply(net, np.stack(windows)))
        curves[mode] = np.mean(z, axis=0).tolist()
    return {"time": (t / 12.5).tolist(), "scores": curves}


def run(root):
    lock = read(root / "r31/lock.json", LOCK)
    read(root / "r31/report.json", REPORT)
    net, fit = training(root)
    curves = {k: scan(net, get_pair(root, k, lock["records"][k])) for k in KEYS}
    raw = save(root / "r31/modality_raw.json", {"fit": fit, "by": curves})
    summary = {}
    for k in KEYS:
        meta = read(root / f"tracks31/{k}.json", lock["records"][k])
        folder = "alt31" if k != "n17_10" else "fresh31"
        gold = read(root / folder / f"refs/{k}.json", lock["refs"][k])
        t = np.array(curves[k]["time"])
        flag = np.array([label(r["text"]) for r in gold])
        mask = []
        for r in gold:
            a, b = (np.array(r["frames"]) - meta["span"][0]) / meta["fps"]
            mask.append((t >= a) & (t < b))
        verify(all(m.any() for m in mask))
        scores = {
            mode: np.stack([np.array(z)[s].mean(0) for s in mask])
            for mode, z in curves[k]["scores"].items()
        }
        summary[k] = {
            name: {
                "intervals": len(flag),
                "positive": int(flag[:, j].sum()),
                "auc": {mode: auc(flag[:, j], z[:, j]) for mode, z in scores.items()},
            }
            for j, name in enumerate(TASKS)
        }
    return save(
        root / "r31/modality.json", {"raw": raw, "by": summary, "exploratory": True}
    )


if __name__ == "__main__":
    print(run(Path(".")))
