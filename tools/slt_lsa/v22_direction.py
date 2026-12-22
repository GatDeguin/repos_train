"""Matched-pair regression. Rank weak subtitle marks before attempting scope."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist, pdist

from .transfer import digest
from .v15_text_score import read
from .v17_features import moment, track
from .v21_check import OLD
from .v21_data import change, pose, save
from .v22_data import data
from .v22_features import arms, describe

RULE = Path(__file__).resolve().parents[2] / "research/SLT_V22_DIRECTION.md"
CONTRACT = "a3c43e1288d1418031f0543462589d9272eb122932a07f27af0d7af71ff15cd9"
CONTROLS = ("duration", "posture", "masks", "energy", "shuffle")


def pool(x):
    width = max(len(x) // 3, 1)
    return np.concatenate(
        [
            x.mean(0),
            x.std(0),
            x.max(0),
            x.min(0),
            x[-width:].mean(0) - x[:width].mean(0),
        ]
    )


def measurements(x, controls=True):
    z = describe(x)
    a = z["v17"].reshape(len(z["v17"]), 6, 72)
    face = pool(a[:, :, :14].reshape(len(a), -1))
    hand = pool(a[:, :, 14:].reshape(len(a), -1))
    body = pool(np.column_stack([z["arm"], z["arm_delta"]]))
    if not controls:
        return (face, hand, body)
    v = np.column_stack([arms(x), track(x)])[None]
    avg = moment(v)
    posture = np.concatenate([avg[0], np.sqrt(moment((v - avg[:, None]) ** 2))[0]])
    return {
        "real": (face, hand, body),
        "face": (face,),
        "posture": (posture,),
        "energy": (pool(z["energy"]),),
        "masks": (pool(z["masks"]),),
        "duration": (np.array([np.log(len(x))]),),
    }


def kernel(values, train, held):
    result = 0
    for view in zip(*values, strict=True):
        x = np.array(view, dtype=float)
        z = ((x - x[train].mean(0)) / x[train].std(0).clip(min=1e-6)).clip(-4, 4)
        m = max(float(np.median(pdist(z[train], "sqeuclidean"))), 1e-8)
        result += np.exp(-cdist(z[held], z[train], "sqeuclidean") / m)
    return result / len(values[0])


def coefficients(gram, pairs):
    selector = np.zeros((len(pairs), len(gram)))
    for n, (i, j) in enumerate(pairs):
        if i == j:
            raise ValueError("self pair")
        selector[n, i] = 1
        selector[n, j] = -1
    return selector.T @ np.linalg.solve(
        selector @ gram @ selector.T + np.eye(len(pairs)), np.ones(len(pairs))
    )


def compare(scores, pairs, rows):
    groups = sorted({rows[i]["group"] for i, j in pairs})
    values = {}
    for name, pred in scores.items():
        diff = np.array([pred[i] - pred[j] for i, j in pairs])
        hit = (1 + np.sign(diff)) / 2
        values[name] = np.array(
            [
                np.mean(
                    [
                        t
                        for (i, _), t in zip(pairs, hit, strict=True)
                        if rows[i]["group"] == g
                    ]
                )
                for g in groups
            ]
        )
    values["chance"] = np.full(len(groups), 0.5)
    boot = np.random.default_rng(2233).integers(len(groups), size=(10000, len(groups)))
    delta = {
        k: np.quantile((values["real"] - v)[boot].mean(1), [0.025, 0.975]).tolist()
        for k, v in values.items()
        if k != "real"
    }
    return {
        "n": len(pairs),
        "groups": len(groups),
        "score": {k: float(v.mean()) for k, v in values.items()},
        "wins": {k: sum(int(x[i] > x[j]) for i, j in pairs) for k, x in scores.items()},
        "ties": {
            k: sum(int(x[i] == x[j]) for i, j in pairs) for k, x in scores.items()
        },
        "delta": delta,
        "localize": all(delta[k][0] > 0 for k in (*CONTROLS, "chance")),
    }


def run(root, out):
    if digest(RULE) != CONTRACT:
        raise ValueError("protocol")
    rows, _ = data(root)
    bank = read(root / "r14/data.json", OLD)
    if [t["key"] for t in bank["clips"]] != [r["key"] for r in rows[:453]]:
        raise ValueError("key order")
    pairs = bank["pairs"]
    if any(
        rows[i]["episode"] != rows[j]["episode"] or rows[i]["fold"] != rows[j]["fold"]
        for p in pairs.values()
        for i, j in p
    ):
        raise ValueError("pair leakage")
    features = defaultdict(list)
    for r in rows:
        x = pose(root, r)
        for k, v in measurements(x).items():
            features[k].append(v)
        for k in ("shuffle", "reverse"):
            features[k].append(measurements(change(x, k), False))
    result = {axis: {k: np.full(len(rows), np.nan) for k in features} for axis in pairs}
    fitted = {}
    for fold in range(5):
        train = [i for i, r in enumerate(rows) if r["fold"] != fold]
        held = [i for i, r in enumerate(rows) if r["fold"] == fold]
        pos = {idx: j for j, idx in enumerate(train)}
        for k, v in features.items():
            if k == "reverse":
                continue
            gram = kernel(v, train, train)
            test = kernel(v, train, held)
            if k == "real":
                rev = kernel(
                    [
                        features["reverse"][i] if i not in pos else a
                        for i, a in enumerate(v)
                    ],
                    train,
                    held,
                )
            for axis, indices in pairs.items():
                subset = [(pos[i], pos[j]) for i, j in indices if i in pos and j in pos]
                coef = coefficients(gram, subset)
                fitted[f"{fold}/{axis}/{k}"] = {
                    "train": train,
                    "coefficients": coef.tolist(),
                    "n_pairs": len(subset),
                }
                result[axis][k][held] = test @ coef
                if k == "real":
                    result[axis]["reverse"][held] = rev @ coef
    m = save(out / "ranker.json", fitted)
    h = save(
        out / "predictions.json",
        {a: {k: v.tolist() for k, v in d.items()} for a, d in result.items()},
    )
    raw = read(out / "predictions.json", h)
    return save(
        out / "summary.json",
        {
            "contract": CONTRACT,
            "model": m,
            "outputs": h,
            "release": False,
            "axes": {a: compare(raw[a], p, rows) for a, p in pairs.items()},
        },
    )
