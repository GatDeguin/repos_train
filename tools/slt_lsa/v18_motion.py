"""Exploratory additive evidence for visible planar direction changes, not glosses."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v13_train import configure
from .v14_local import windows
from .v17_features import measure
from .v17_train import FEATURE, PLAN, cohort, part, window_weights
from .v18_infer import inputs
from .v18_score import fixed, inside, stats
from .v18_train import RULE

STAMP = "f0f26b6d0610ef4751c02a81a66bd3a1539ec4ef553f606922964e72e83103fc"
LABELS = (
    "nose_x",
    "nose_y",
    "eye_axis_tilt",
    "brow_gap",
    "brow_gap_inner",
    "lid_gap",
    "mouth_height",
    "mouth_width",
    "wrist_x",
    "wrist_y",
    "index_x",
    "index_y",
    "index_extension",
    "index_middle_gap",
    "index_thumb_gap",
    "finger_reach",
)
HEAD = np.array([0, 4, 6, 7, 8, 10, 11, 12])
HAND = np.array([0, 1, 2, 3, 5, 6, 7, 8])


def select(x, block):
    if block not in ("reversal", "speed") or x.ndim != 2 or x.shape[1] != 432:
        raise ValueError("feature bank")
    i = 4 if block == "reversal" else 2
    a = x[:, i * 72 : (i + 1) * 72].astype(float)
    return np.column_stack([a[:, HEAD], np.maximum(a[:, 14 + HAND], a[:, 43 + HAND])])


def normalize(x, card):
    return np.clip((x - card["center"]) / card["scale"], -4, 4)


def delta(x, q):
    grid = windows(q["samples"])
    if len(x) != len(grid):
        raise ValueError("interval clock")
    return (window_weights(grid, q["target"]) - window_weights(grid, q["control"])) @ x


def positive_weights(by_group):
    if not by_group:
        raise ValueError("no training groups")
    mean = np.mean([np.mean(v, 0) for v in by_group.values()], axis=0)
    w = mean.clip(0)
    return w / w.sum() if w.any() else w


def fit(bank, rows, plan, j, block):
    tr, _, _ = part(rows, j)
    fit_keys = {rows[i]["key"] for i in tr}
    train = {k: select(bank[k]["archive"]["real"], block) for k in sorted(fit_keys)}
    x = np.vstack(list(train.values()))
    card = {"center": x.mean(0).tolist(), "scale": x.std(0).clip(1e-5).tolist()}
    groups = {}
    for q in plan:
        p = q["placebo"]
        if p is None or q["key"] not in train:
            continue
        a, b = [delta(normalize(train[t["key"]], card), t) for t in (q, p)]
        groups.setdefault(q["group"], []).append(a - b)
    w = positive_weights(groups)
    card.update(
        weights=w.tolist(),
        candidate=LABELS[int(w.argmax())] if w.any() else None,
        groups=len(groups),
        pairs=sum(map(len, groups.values())),
    )
    return card


def evidence(mat, cards, block):
    contributions = []
    single = []
    for card in cards:
        z = normalize(select(mat, block), card)
        w = np.asarray(card["weights"])
        contributions.append(z * w)
        single.append(z[:, int(w.argmax())] if w.any() else np.zeros(len(z)))
    c = np.mean(contributions, axis=0)
    top = np.mean(single, axis=0)
    without = []
    for a, card in zip(contributions, cards, strict=True):
        without.append(a.sum(1) - a[:, np.argmax(card["weights"])])
    return {
        "contributions": c.tolist(),
        "total": c.sum(1).tolist(),
        "individual": top.tolist(),
        "without": np.mean(without, 0).tolist(),
    }


def predict(bank, folds, cards):
    out = {}
    for key, routes in bank.items():
        out[key] = {}
        for name, views in routes.items():
            out[key][name] = {}
            for block in ("speed", "reversal"):
                stack = [cards[block][j] for j in folds[key]]
                real = evidence(views["real"], stack, block)
                shuffled = evidence(views["shuffle"], stack, block)
                out[key][name][block] = {
                    **real,
                    "shuffle": shuffled["total"],
                    "shuffle_individual": shuffled["individual"],
                }
    return out


def contrast(data, plan, route, block, curve):
    def score(q):
        x = data[q["key"]][route][block][curve]
        g = windows(q["samples"])
        a = fixed(g, x, q)
        peak = g[int(np.argmax(x))]
        return a, int(inside(peak, q["target_span"]))

    hits = [score(q) for q in plan]
    pairs = [q for q in plan if q["placebo"]]
    dif = np.array([[score(q)[0], score(q["placebo"])[0]] for q in pairs])
    grp = [q["group"] for q in pairs]
    gap = dif[:, 0] - dif[:, 1]
    return {
        "within": stats([s[0] for s in hits], [q["group"] for q in plan]),
        "peak": sum(s[1] for s in hits),
        "matched": stats(dif[:, 0], grp),
        "background": stats(dif[:, 1], grp),
        "contrast": stats(gap, grp),
    }, gap


def report(data, plan, route):
    rows = {}
    values = {}
    for block in ("reversal", "speed"):
        for curve in (
            "total",
            "individual",
            "without",
            "shuffle",
            "shuffle_individual",
        ):
            key = block + "_" + curve
            rows[key], values[key] = contrast(data, plan, route, block, curve)
    g = [q["group"] for q in plan if q["placebo"]]
    for k in ("speed_total", "reversal_shuffle", "reversal_without"):
        rows["vs_" + k] = stats(values["reversal_total"] - values[k], g)
    return rows


def run(root, out):
    configure()
    if (
        digest(RULE.with_name("SLT_V18_MOTION.md")) != STAMP
        or digest(Path(__file__).with_name("v17_features.py")) != FEATURE
    ):
        raise ValueError("motion protocol changed")
    refs = verified_json(root / "refs17/plan.json", PLAN)
    panels = {}
    cards = None
    for tag in ("train", "dev"):
        bank = {}
        folds = {}
        for key, fs, routes in inputs(root, tag == "dev"):
            folds[key] = fs
            bank[key] = {
                r: {
                    "real": measure(a),
                    "shuffle": measure(
                        np.random.default_rng(17020 + len(a)).permutation(a)
                    ),
                }
                for r, a in routes.items()
            }
        if tag == "train":
            rows = cohort(root)["clips"]
            cards = {
                block: [
                    fit(bank, rows, refs["train"]["neg"], j, block) for j in range(5)
                ]
                for block in ("reversal", "speed")
            }
            save(
                out / "motion_weights.json",
                {
                    "protocol": STAMP,
                    "labels": list(LABELS),
                    "cards": cards,
                    "code": digest(Path(__file__)),
                },
            )
        pred = predict(bank, folds, cards)
        save(out / (tag + "_motion.json"), pred)
        for r in ["archive", "mp4"] if tag == "dev" else ["archive"]:
            panels[tag + "_" + r] = report(pred, refs[tag]["neg"], r)
    leaders = [c["candidate"] for c in cards["reversal"]]
    common = Counter(leaders).most_common(1)[0]
    gates = {"consistent": common[0] is not None and common[1] >= 4}
    for k, panel in panels.items():
        z = panel["reversal_individual"]["contrast"]
        gates[k + "_majority"] = z["wins"] * 2 > z["n"]
        if k == "train_archive":
            gates["lower"] = z["ci"][0] > 0
        for mode in ("vs_speed_total", "vs_reversal_shuffle"):
            v = panel[mode]
            gates[k + "_" + mode] = (
                v["ci"][0] if k == "train_archive" else v["mean"]
            ) > 0
    print(leaders, gates, flush=True)
    save(
        out / "motion.json",
        {
            "leaders": leaders,
            "panels": panels,
            "checks": gates,
            "passed": all(gates.values()),
            "release": False,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
