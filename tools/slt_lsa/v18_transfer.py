"""Transfer of the two prespecified direction changes to disjoint whole-clip pairs."""

import argparse
from pathlib import Path

import numpy as np

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v13_train import configure
from .v17_features import measure
from .v17_train import FEATURE, PLAN, cohort
from .v18_infer import inputs
from .v18_motion import select
from .v18_score import stats
from .v18_train import RULE

STAMP = "e086d2e2b731aafa4de6c3b07ac825f2bbb1dbd6f3a3b0f2d54b7e32562305bc"
NAMES = ("nose_x", "wrist_x")


def panel(ds, plan):
    rows = ds["clips"]
    excluded = {v["key"] for q in plan for v in (q, q["placebo"]) if v}
    result = {}
    for j, k in enumerate(("neg", "question")):
        result[k] = []
        seen = set()
        for i, t in ds["pairs"][k]:
            a, b = rows[i], rows[t]
            if (
                {a["key"], b["key"]} & excluded
                or a["y"][1 - j] != 0
                or b["y"][1 - j] != 0
            ):
                continue
            if (
                a["episode"] != b["episode"]
                or a["group"] != b["group"]
                or (a["y"][j], b["y"][j]) != (1, 0)
                or {i, t} & seen
            ):
                raise ValueError("invalid pair")
            seen.update((i, t))
            result[k].append((a["key"], b["key"], a["group"]))
    return result


def amounts(a):
    x = measure(a)
    shuf = measure(np.random.default_rng(17020 + len(a)).permutation(a))
    return np.column_stack(
        [
            np.quantile(select(z, b)[:, [0, 8]], 0.9, axis=0, method="linear")
            for z, b in ((x, "reversal"), (x, "speed"), (shuf, "reversal"))
        ]
    )


def cross_axis(neg, questions):
    data = (neg, questions)
    keys = np.unique([g for _, groups in data for g in groups])
    draws = np.random.default_rng(18018).integers(len(keys), size=(5000, len(keys)))
    samples = []
    for values, groups in data:
        idx = np.searchsorted(keys, groups)
        totals = np.bincount(idx, weights=values, minlength=len(keys))
        counts = np.bincount(idx, minlength=len(keys))
        numer = totals[draws].sum(1)
        denom = counts[draws].sum(1)
        samples.append(
            np.divide(numer, denom, out=np.full(len(numer), np.nan), where=denom > 0)
        )
    v = samples[0] - samples[1]
    return {
        "mean": float(np.mean(neg[0]) - np.mean(questions[0])),
        "valid": int(np.isfinite(v).sum()),
        "ci": np.nanquantile(v, [0.025, 0.975]).tolist(),
    }


def compare(pairs, bank, i):
    report = {}
    common = []
    for k, rows in pairs.items():
        groups = [g for _, _, g in rows]
        scores = np.array(
            [0.5 + 0.5 * np.sign(bank[a][i] - bank[b][i]) for a, b, _ in rows]
        )
        real, speed, shuffle = scores.T
        common.append((real, groups))
        report[k] = {
            field: stats(v, groups)
            for field, v in zip(
                ("real", "speed", "shuffle", "vs_speed", "vs_shuffle"),
                (real, speed, shuffle, real - speed, real - shuffle),
                strict=True,
            )
        }
    report["vs_question"] = cross_axis(*common)
    return report


def decision(panels, k):
    gates = {}
    for tag, models in panels.items():
        d = models[k]
        for metric in ("real", "vs_speed", "vs_shuffle", "vs_question"):
            z = d[metric] if metric == "vs_question" else d["neg"][metric]
            gates[tag + "_" + metric] = (
                z["ci"][0] if tag == "train_archive" else z["mean"]
            ) > (0.5 if metric == "real" else 0)
    return {"checks": gates, "selective": all(gates.values())}


def run(root, out):
    configure()
    if (
        digest(RULE.with_name("SLT_V18_TRANSFER.md")) != STAMP
        or digest(Path(__file__).with_name("v17_features.py")) != FEATURE
    ):
        raise ValueError("changed design")
    refs = verified_json(root / "refs17/plan.json", PLAN)
    panels = {}
    for tag in ("train", "dev"):
        dev = tag == "dev"
        pairs = panel(cohort(root, dev), refs[tag]["neg"])
        if list(map(len, pairs.values())) != ([12, 9] if dev else [45, 48]):
            raise ValueError("changed support")
        keys = {s for rows in pairs.values() for a, b, _ in rows for s in (a, b)}
        tracks = {
            k: {r: amounts(a) for r, a in x.items()}
            for k, _, x in inputs(root, dev)
            if k in keys
        }
        if set(tracks) != keys:
            raise ValueError("missing observations")
        save(
            out / (tag + "_transfer.json"),
            {
                "pairs": {k: [list(t) for t in v] for k, v in pairs.items()},
                "scores": {
                    k: {r: x.tolist() for r, x in v.items()} for k, v in tracks.items()
                },
            },
        )
        for route in ["archive", "mp4"] if dev else ["archive"]:
            bank = {k: v[route] for k, v in tracks.items()}
            panels[tag + "_" + route] = {
                k: compare(pairs, bank, i) for i, k in enumerate(NAMES)
            }
    decision_map = {k: decision(panels, k) for k in NAMES}
    print(decision_map)
    save(
        out / "transfer.json",
        {
            "decision": decision_map,
            "panels": panels,
            "protocol": STAMP,
            "code": digest(Path(__file__)),
            "release": False,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
