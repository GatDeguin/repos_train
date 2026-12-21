"""Independent V10 probe of weak negative/interrogative labels.

Predictions consume one packed 16 Hz sequence at a time. TRAIN dyads define
regularization targets. Neither clips nor target strings are paired at inference.
The only development view for this specialist is V9 dev_filtered (92 clips).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .corpus import catalog, key, sha
from .transfer import digest
from .v6_data import labels
from .v9_data import TRAIN, save

# V9 dev_filtered indices are frozen by panel hash below. Remove the two
# pairs excluded by its reference and repeat-broadcast filter, without
# loading the combined score report containing held-out results.
DEV_EXCLUDED = {54, 55, 94, 95}
BLOCKS = ("availability", "head", "hands", "context")
ARMS = {
    "head": ["head"],
    "hands": ["hands"],
    "context": ["context"],
    "pose": ["head", "hands"],
    "fusion": ["head", "hands", "context"],
}
PLAN = {
    "train": TRAIN,
    "training_count": 365,
    "dev": "7f65542552081177084910480794b855b117136ce0a7edcaa17c937fe94facab",
    "dev_count": 92,
    "arms": ARMS,
    "controls": ["availability", "scrambled"],
    "kernel": "0.5 linear and 0.5 radial kernel normalized per block then averaged",
    "objective": "ridge lambda 1 with unit point and double dyad difference loss on TRAIN",
    "calibration": "5 folds by TRAIN episode SHA, regularized positive logistic slope per axis",
    "selection": "maximize lower axis paired accuracy then mean on dev_filtered, ties by declared order",
    "order": list(ARMS),
    "pair_score": "positive > negative within matched dyad, near ties within 1e-8 count half",
    "scramble": "exchange each of 180 TRAIN dyads with probability 0.5 using numpy seed 10771. Last five unchanged.",
    "scope": "exploratory probe of subtitle labels. No translation or production claims.",
}


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "v9", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--plan-only", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    save(a.out / "plan.json", PLAN)
    print("plan", digest(a.out / "plan.json"), flush=True)
    if not a.plan_only:
        run(a)


def fill(x, ok):
    """Interpolate missing observations locally. Never differentiate padded zeros."""
    x = x.reshape(len(ok), -1)
    valid = ok.nonzero()[0]
    if len(valid) < 1:
        return np.zeros_like(x)
    j = np.searchsorted(valid, np.arange(len(x)))
    lo = valid[np.maximum(j - 1, 0)]
    hi = valid[np.minimum(j, len(valid) - 1)]
    t = (np.arange(len(x)) - lo) / np.maximum(hi - lo, 1)
    return x[lo] + t[:, None] * (x[hi] - x[lo])


def motion(x):
    """Summary of temporal excursions, short bursts, endpoints and oscillations."""
    n = len(x)
    mean = x.mean(0)
    z = x - mean
    q = max(1, n // 4)
    out = [
        mean,
        z.std(0),
        *np.quantile(z, [0.1, 0.9], axis=0),
        z[:q].mean(0),
        z[-q:].mean(0),
    ]
    for lag in (1, 3, 6, 9):
        if n <= lag:
            out.extend([np.zeros_like(mean)] * 3)
            continue
        diff = np.abs(x[lag:] - x[:-lag])
        out.extend(
            [diff.mean(0), np.quantile(diff, 0.9, axis=0), (z[lag:] * z[:-lag]).mean(0)]
        )
    return np.concatenate(out)


def head(p, m):
    f = p[:, 59:]
    tracked = m[:, 59:].all(1)
    # Eye-aligned coordinate frame. Landmark 1 at index 0 is the nose.
    eye = f[:, 25] - f[:, 7]
    norm = np.linalg.norm(eye, axis=1)
    u = eye / np.maximum(norm, 0.1)[:, None]
    v = u[:, ::-1] * np.array([-1.0, 1.0])
    center = 0.5 * (f[:, 25] + f[:, 7])
    yaw = (center * u).sum(1)
    pitch = (center * v).sum(1)
    brows = [8, 9, 10, 12, 13, 17, 18, 26, 27, 28, 30, 31, 35, 36]
    vertical = ((f[:, brows] - center[:, None]) * v[:, None]).sum(2)
    # Articulation and head displacement relative to normalized shoulders.
    mouth = np.column_stack([(f[:, 5] - f[:, 4]) * v, (f[:, 29] - f[:, 11]) * u])
    z = np.column_stack([yaw, pitch, u[:, 1], vertical, mouth])
    resp = fill(z, tracked & (norm > 0.1))
    body = fill(p[:, [0, 1, 2, 3, 4]], m[:, [0, 1, 2, 3, 4]].all(1))
    # Detect short alternating excursions with a range of half-periods.
    # Missing support never becomes a high-frequency zero/observed toggle.
    signals = np.column_stack([resp[:, :3], body[:, :2]])
    feats = [motion(resp), motion(body)]
    for lag in (2, 3, 4, 5, 6):
        if len(signals) <= 2 * lag:
            feats.append(np.zeros(signals.shape[1] * 2))
            continue
        a, b, c = signals[: -2 * lag], signals[lag:-lag], signals[2 * lag :]
        amplitude = np.maximum(0, (a - b) * (c - b)) ** 0.5
        feats.extend([amplitude.mean(0), np.max(amplitude, axis=0)])
    return np.concatenate(feats)


def hands(p, m):
    feats = []
    wrist = []
    for j in (17, 38):
        ok = m[:, j : j + 21].all(1)
        # The pack stores the wrist in shoulder space, and the 20 remaining
        # hand points relative to that wrist, scaled by a factor of three.
        w = fill(p[:, j], ok)
        wrist.append(w)
        rel = p[:, j + 1 : j + 21]
        palm = rel[:, 8]
        size = np.linalg.norm(palm, axis=1)
        shape = rel / np.maximum(size, 0.12)[:, None, None]
        tips = shape[:, [3, 7, 11, 15, 19]]
        spread = np.linalg.norm(np.diff(tips, axis=1), axis=-1)
        extension = np.linalg.norm(tips, axis=-1)
        index = tips[:, 1]
        desc = np.column_stack(
            [spread, extension, index, shape[:, [4, 8, 16]].reshape(len(p), -1)]
        )
        feats.append(motion(fill(desc, ok & (size > 0.07))))
        feats.append(motion(w))
        feats.append(motion(fill(p[:, j] - p[:, 0], ok & m[:, 0])))
    feats.append(motion(wrist[0] - wrist[1]))
    return np.concatenate(feats)


def features(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 1276 or not len(x) or not np.isfinite(x).all():
        raise ValueError("finite packed 16 Hz sample required")
    p = x[:, :202].reshape(-1, 101, 2)
    m = x[:, 404:505] > 0.5
    availability = np.column_stack((m[:, [0, 17, 38, 59]], x[:, 505:508] > 0.5)).astype(
        float
    )
    u = x[:, 508:]
    q = max(1, len(u) // 4)
    return {
        "availability": np.r_[np.log(len(x)), motion(availability)],
        "head": head(p, m),
        "hands": hands(p, m),
        "context": np.concatenate(
            (
                u.mean(0),
                u.std(0),
                u[:q].mean(0),
                u[-q:].mean(0),
                np.abs(np.diff(u, axis=0, prepend=u[:1])).mean(0),
            )
        ),
    }


def matrices(xs):
    z = [features(x) for x in xs]
    return {k: np.stack([r[k] for r in z]).astype("f") for k in BLOCKS}


def normalized(x, mu, scale):
    return ((x - mu) / scale).clip(-3, 3) / np.sqrt(float(x.shape[1]))


def kernel(x, y):
    x = x.astype("d")
    y = y.astype("d")
    xy = x @ y.T
    d = (x * x).sum(1)[:, None] + (y * y).sum(1) - 2 * xy
    return 0.5 * xy + 0.5 * np.exp(-np.maximum(d, 0) / 2)


def prepare(data, ids, other):
    train = {}
    ks = {}
    for k, x in data.items():
        mu = x[ids].mean(0)
        scale = np.maximum(x[ids].std(0), 1.0e-5)
        z = normalized(x[ids], mu, scale).astype("f")
        train[k + "_mu"] = mu
        train[k + "_scale"] = scale
        train[k + "_data"] = z
        ks[k] = (
            kernel(z, z),
            kernel(normalized(x[other], mu, scale), z) if len(other) else None,
        )
    return train, ks


def combine(blocks, arms, index):
    return np.mean([blocks[k][index] for k in arms], axis=0)


def coefficients(K, ids, Y):
    # Inverse of I + 2 D.T D for disjoint training dyads, D=(1,-1).
    # Point loss is retained for every clip including the five extra clips.
    if len(K) != len(ids) or len(set(ids)) != len(ids):
        raise ValueError("invalid training indices")
    inv = np.eye(len(ids))
    pairs = {v: i for i, v in enumerate(ids)}
    for v, i in pairs.items():
        if v >= 360:
            continue
        if v ^ 1 not in pairs:
            raise ValueError("partial matched pair")
        inv[i, i] = 0.6
        inv[i, pairs[v ^ 1]] = 0.4
    centered = Y[ids] - Y[ids].mean(0)
    return np.linalg.solve(K + inv, centered)


def calibrate(pred, Y):
    """Two cross-fitted logistic calibrations. Never see DEV labels here."""
    transform = []
    for p, t in zip(pred.T, Y.T, strict=True):
        scale = max(p.std(), 1.0e-4)
        A = np.column_stack((np.ones(len(p)), p / scale))
        beta = np.zeros(2)
        reg = np.diag([0.01, 1.0])
        for _ in range(15):
            prob = 1 / (1 + np.exp(-(A @ beta).clip(-30, 30)))
            beta -= np.linalg.solve(
                (A.T * (prob * (1 - prob))) @ A + reg, A.T @ (prob - t) + reg @ beta
            )
        if beta[1] <= 0:
            rate = t.mean().clip(0.001, 0.999)
            beta = np.array([np.log(rate / (1 - rate)), 0.0])
        transform.append([beta[0], beta[1] / scale])
    return np.array(transform).T


def fit(data, Y, episodes, selected=None):
    arms = ARMS if selected is None else {selected: ARMS[selected]}
    arms = {**arms, "availability": ["availability"]}
    if selected is not None:
        arms["scrambled"] = ARMS[selected]
    y = Y.copy()
    flip = np.random.default_rng(10771).integers(2, size=180)
    y[:360] = Y[np.arange(360) ^ np.repeat(flip, 2)]
    targets = {k: y if k == "scrambled" else Y for k in arms}
    fold = np.array([int(e[:8], 16) % 5 for e in episodes])
    if (
        len(Y) != 365
        or len(episodes) != 365
        or not np.all(fold[:360:2] == fold[1:360:2])
        or len(set(fold)) != 5
    ):
        raise ValueError("training cohorts or folds")
    oof = {k: np.zeros_like(Y, dtype=float) for k in arms}
    for f in range(5):
        ids = np.nonzero(fold != f)[0]
        other = np.nonzero(fold == f)[0]
        _, ks = prepare(data, ids, other)
        for k, parts in arms.items():
            w = coefficients(combine(ks, parts, 0), ids, targets[k])
            oof[k][other] = combine(ks, parts, 1) @ w
    ids = np.arange(len(Y))
    state, ks = prepare(data, ids, [])
    for k, parts in arms.items():
        state[k + "_w"] = coefficients(combine(ks, parts, 0), ids, targets[k])
        state[k + "_cal"] = calibrate(oof[k], targets[k])
    return state


def project(state, data, variant, chosen=None):
    parts = (
        ["availability"]
        if variant == "availability"
        else ARMS[chosen if variant == "scrambled" else variant]
    )
    blocks = []
    for k in parts:
        z = normalized(data[k], state[k + "_mu"], state[k + "_scale"])
        blocks.append(kernel(z, state[k + "_data"]))
    b, a = state[variant + "_cal"]
    return b + a * (np.mean(blocks, axis=0) @ state[variant + "_w"])


def pair_quality(y, logits):
    if (
        y.shape != logits.shape
        or y.ndim != 2
        or y.shape[1] != 2
        or len(y) % 2
        or not np.isfinite(logits).all()
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("misaligned pair scores")
    out = {}
    for j, k in enumerate(["neg", "q"]):
        direction = y[::2, j].astype(float) - y[1::2, j]
        margin = ((logits[::2, j] - logits[1::2, j]) * direction)[direction != 0]
        wins = int((margin > 1.0e-8).sum())
        ties = int((np.abs(margin) <= 1.0e-8).sum())
        out[k] = {
            "n": len(margin),
            "wins": wins,
            "ties": ties,
            "acc": (wins + 0.5 * ties) / len(margin) if len(margin) else None,
        }
    return out


def rank(x):
    a, b = x["neg"]["acc"], x["q"]["acc"]
    return min(a, b), (a + b) / 2


def subset(csv, v9, root, split):
    if split not in ("train", "dev"):
        raise ValueError("train and historical development only")
    rows = {key(r): r for r in catalog(csv).values() if r["split"] == split}
    train = split == "train"
    panel = json.loads(
        (v9 / ("training.json" if train else "dev/audit.json")).read_bytes()
    )
    if not train:
        if len(panel) != 96:
            raise ValueError("wrong development source")
        panel = [d for i, d in enumerate(panel) if i not in DEV_EXCLUDED]
    if (
        len(panel) != PLAN["training_count" if train else "dev_count"]
        or sha("".join(r["key"] for r in panel).encode()) != PLAN[split]
    ):
        raise ValueError("wrong cohort")
    xs = []
    ys = []
    for p in panel:
        r = rows[p["key"]]
        path = root / "packed" / (p["key"] + ".npz")
        if digest(path) != p["packed"] or sha(r["video_ref"].encode()) != p["episode"]:
            raise ValueError("changed video or episode")
        with np.load(path, allow_pickle=False) as d:
            if d["source"].item() != p["source"]:
                raise ValueError("source mismatch")
            xs.append(d["x"])
        ys.append(labels(r["text"]))
    return matrices(xs), np.array(ys, dtype=float), panel


class Specialist:
    """Input: list of [T,1276] arrays. Output: [B,2] logits in NEG,Q order."""

    def __init__(self, folder):
        folder = Path(folder)
        cfg = json.loads((folder / "model.json").read_bytes())
        file = folder / "operator.npz"
        if (
            cfg["plan"] != digest(folder / "plan.json")
            or json.loads((folder / "plan.json").read_bytes()) != PLAN
            or cfg["weights"] != digest(file)
        ):
            raise ValueError("operator digest mismatch")
        self.chosen = cfg["selected"]
        if self.chosen not in ARMS:
            raise ValueError("operator selection")
        with np.load(file, allow_pickle=False) as d:
            self.state = {k: d[k] for k in d.files}

    def predict(self, xs, variant=None):
        variant = self.chosen if variant is None else variant
        if variant not in (self.chosen, "availability", "scrambled"):
            raise ValueError("unavailable variant")
        return project(self.state, matrices(xs), variant, self.chosen)

    def predict_all(self, xs):
        data = matrices(xs)
        return {
            k: project(self.state, data, k, self.chosen)
            for k in (self.chosen, "availability", "scrambled")
        }


def run(a):
    data, Y, fit_rows = subset(a.csv, a.v9, a.root, "train")
    episodes = [r["episode"] for r in fit_rows]
    if any(a != b for a, b in zip(episodes[:360:2], episodes[1:360:2], strict=True)):
        raise ValueError("cross-recording training pair")
    trial = fit(data, Y, episodes)
    print("TRAIN", len(Y), Y.sum(0).tolist(), len(set(episodes)), flush=True)
    dev, dy, dev_rows = subset(a.csv, a.v9, a.root, "dev")
    if set(episodes) & {r["episode"] for r in dev_rows}:
        raise ValueError("overlap")
    scores = {k: pair_quality(dy, project(trial, dev, k)) for k in ARMS}
    chosen = max(PLAN["order"], key=lambda k: rank(scores[k]))
    final = fit(data, Y, episodes, chosen)
    preds = {
        k: project(final, dev, k, chosen) for k in (chosen, "availability", "scrambled")
    }
    for k, v in preds.items():
        if k == chosen and not np.array_equal(v, project(trial, dev, k)):
            raise ValueError("selected model changed")
        scores[k] = pair_quality(dy, v)
    print("DEV", json.dumps(scores), flush=True)
    print("selected", chosen, flush=True)
    path = a.out / "operator.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as prior:
            if set(prior.files) != set(final) or any(
                not np.array_equal(prior[k], final[k]) for k in final
            ):
                raise ValueError("checkpoint mismatch")
    else:
        np.savez_compressed(path, **final)
    save(
        a.out / "model.json",
        {
            "selected": chosen,
            "plan": digest(a.out / "plan.json"),
            "weights": digest(path),
            "train_n": len(Y),
            "train_counts": Y.sum(0).tolist(),
            "axes": ["neg", "q"],
            "calibration": "logit on TRAIN sampling distribution",
        },
    )
    save(
        a.out / "dev.json",
        {
            "scores": scores,
            "keys": [p["key"] for p in dev_rows],
            "logits": {k: v.tolist() for k, v in preds.items()},
        },
    )
    loaded = Specialist(a.out)
    if not np.array_equal(project(loaded.state, dev, chosen), preds[chosen]):
        raise ValueError("failed reload")


if __name__ == "__main__":
    main()
