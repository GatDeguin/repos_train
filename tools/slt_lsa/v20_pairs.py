"""Evaluate all three partitions, not only preselected contrasting pairs."""

import functools
import itertools
import operator

import numpy as np
from scipy.spatial.distance import cdist

from .v19_model import apply, attributes, learn
from .v20_data import ROUTES, train_only
from .v20_model import shuffled, windows

METHODS = ("v20", "v19", "uniform", "posture", "duration", "coverage", "shuffle")
PARTITIONS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


def parts(x, y):
    a, b = windows(x), windows(y)
    # Each sample has four displacement and four gradient bins for 14 channels.
    d = cdist(a, b, metric="sqeuclidean")
    scores = []
    for u, v, m in ((a, b, d), (b, a, d.T)):
        j = m.argmin(1)
        ix = np.argsort(m.min(1), kind="stable")[:13]
        delta = (u[ix] - v[j[ix]]).reshape(len(ix), 2, 4, 14)
        scores.append(np.sqrt((delta**2).mean((0, 2))).ravel())
    return (scores[0] + scores[1]) * 0.5


def vectors(a, b):
    x, y = a["z"], b["z"]
    raw = attributes(x, y)
    s, t = shuffled(x), shuffled(y)
    return {
        "v19": raw,
        "uniform": raw,
        "posture": raw[:14],
        "duration": abs(a["duration"] - b["duration"]),
        "coverage": abs(a["coverage"] - b["coverage"]),
        "v20": np.r_[raw, parts(x, y)],
        "shuffle": np.r_[attributes(s, t), parts(s, t)],
    }


def edges(q):
    for a, b in itertools.combinations(range(4), 2):
        yield q[a], q[b], a // 2 == b // 2


def training(rows, plan, excluded):
    groups = {i: name for name, g in plan["formula"].items() for i in g}
    allowed = set(train_only(rows, groups, excluded))
    pairs = [
        (i, j, groups[i] == groups[j])
        for i, j in itertools.combinations(sorted(allowed), 2)
        if rows[i]["episode"] != rows[j]["episode"]
    ]
    for q in plan["quartets"]:
        if len(train_only(rows, q, excluded)) == 4:
            pairs.extend(edges(q))
    return pairs


def fit(bank, tr):
    v = [vectors(bank[a], bank[b]) for a, b, _ in tr]
    y = np.array([int(not s) for _, _, s in tr])
    return {
        "train": [list(item) for item in tr],
        "cards": {
            k: learn([d[k] for d in v], y, k == "uniform")
            for k in METHODS
            if k != "shuffle"
        },
    }


def pair(a, b, cards, methods=METHODS):
    if a is None or b is None:
        return None
    return {
        k: apply(v, cards["v20" if k == "shuffle" else k])
        for k, v in vectors(a, b).items()
        if k in methods
    }


def win(scores):
    if not scores or any(x is None or not np.isfinite(x) for x in scores):
        return False
    return bool(scores[0] + 1e-10 < min(scores[1:]))


def test_quartet(q, bank, cards, methods=METHODS):
    ps = {(i, j): pair(bank[i], bank[j], cards, methods) for i, j, _ in edges(q)}
    results = {}
    for name in methods:
        hits = [
            sum(
                ps[i, j] is not None and ps[i, j][name]["same"] == s
                for i, j, y in edges(q)
                if y == s
            )
            for s in [True, False]
        ]
        scores = []
        for p in PARTITIONS:
            vals = [ps[q[i], q[j]] for i, j in p]
            scores.append(sum(v[name]["distance"] for v in vals) if all(vals) else None)
        results[name] = {"hits": hits, "sums": scores, "correct": win(scores)}
    return {
        "pairs": [
            {"a": i, "b": j, "same": y, "result": ps[i, j]} for i, j, y in edges(q)
        ],
        "results": results,
    }


def topics(plan, bank, cards):
    cases = plan["topics"]
    ps = [[pair(bank[a], bank[b], cards) for _, b in cases] for a, _ in cases]
    result = {}
    for name in METHODS:
        scores = []
        for perm in itertools.permutations(range(3)):
            chosen = [ps[i][j] for i, j in enumerate(perm)]
            scores.append(
                sum(v[name]["distance"] for v in chosen) if all(chosen) else None
            )
        result[name] = {"sums": scores, "correct": win(scores)}
    return {"pairs": ps, "results": result}


def run(rows, plan, banks):
    records = []
    cards = []
    for i, q in enumerate(
        plan["quartets"] + [functools.reduce(operator.iadd, plan["topics"], [])]
    ):
        fitset = training(rows, plan, q)
        model = fit(banks["archive"], fitset)
        cards.append(model)
        rec = {"ids": q}
        for tag, bank in banks.items():
            rec[tag] = (
                test_quartet(q, bank, model["cards"])
                if i < len(plan["quartets"])
                else topics(plan, bank, model["cards"])
            )
        records.append(rec)
    return cards, records


def report(records):
    stats = {}
    gates = {}
    for tag in ROUTES:
        panel = {}
        for method in METHODS:
            ds = [r[tag]["results"][method] for r in records[:-1]]
            good = [d["correct"] for d in ds]
            early = sum(x["hits"][0] for x in ds)
            late = sum(x["hits"][1] for x in ds)
            panel[method] = {
                "group": good,
                "same": early,
                "changes": late,
                "balanced": (early / 12 + late / 24) / 2,
                "topic": records[-1][tag]["results"][method]["correct"],
            }
        m = panel["v20"]
        gates[tag] = {
            "local": all(m["group"][:3]),
            "dev": m["group"][-1],
            "rates": min(m["same"] / 12, m["changes"] / 24) >= 0.70,
            "controls": all(
                sum(m["group"]) > sum(panel[k]["group"]) for k in METHODS if k != "v20"
            ),
        }
        stats[tag] = panel
    stats["gates"] = gates
    stats["passed"] = all(all(g.values()) for g in gates.values())
    return stats
