"""Post-seal scoring. Single-signer archive only. No linguistic release switch."""

import numpy as np

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v22_data import data
from .v23 import ALERT, CLOCK, NATIVE, PROTOCOL, REVIEW, ROUTES, TASK


def iou(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0])) / (
        max(a[1], b[1]) - min(a[0], b[0])
    )


def margins(r, k, y):
    a = np.array(r[k]["logits"])
    return a[:, y] - np.delete(a, y, axis=1).max(1)


def check_location(d, cls):
    a, b = [d[k] for k in ROUTES]
    overlap = iou(a["window"], b["window"])
    per_seed = [iou(u, v) for u, v in zip(a["locations"], b["locations"], strict=True)]
    ok = min([overlap, *per_seed]) >= 0.5
    views = {}
    for k in ROUTES:
        r = d[k]
        base = margins(r, "real", cls)
        selected = base - margins(r, "selected", cls)
        matched = base - margins(r, "matched", cls)
        bridge = base - margins(r, "selected_bridge", cls)
        bridge_control = base - margins(r, "matched_bridge", cls)
        local = bool(
            (base > 0).all() and (selected > 0).all() and (selected > matched).all()
        )
        views[k] = {
            "base": base.tolist(),
            "reversal_drop": selected.tolist(),
            "matched_drop": matched.tolist(),
            "bridge_drop": bridge.tolist(),
            "matched_bridge_drop": bridge_control.tolist(),
            "correct_both_seeds": bool((base > 0).all()),
            "larger_positive_drop": local,
        }
        ok = ok and local
    return {
        "overlap": overlap,
        "seed_overlap": per_seed,
        "views": views,
        "passes_numerical": ok,
        "admissible": ok and not d["alert"],
    }


def prediction(r, name):
    return r["baselines"][name] if name in r["baselines"] else r[name]["choice"]


def aggregate(rows, d, labels, route):
    methods = [
        "real",
        "v17",
        "duration",
        "posture",
        "edges",
        "masks",
        "energy",
        "shuffle",
        "reverse",
        "static",
        "blank",
    ]
    ids = [i for i in labels if i not in ALERT]
    groups = sorted({rows[i]["group"] for i in ids})
    results = {}
    summary = {}
    for m in methods:
        y = {i: int(prediction(d[i][route], m) == labels[i]) for i in ids}
        by_group = np.array(
            [np.mean([y[i] for i in ids if rows[i]["group"] == g]) for g in groups]
        )
        results[m] = by_group
        per_class = [
            [sum(y[i] for i in ids if labels[i] == c), sum(labels[i] == c for i in ids)]
            for c in range(3)
        ]
        summary[m] = {
            "correct": sum(y.values()),
            "class_counts": per_class,
            "macro_class": float(np.mean([a / b for a, b in per_class])),
            "macro_group": float(by_group.mean()),
        }
    results["chance"] = np.full(len(groups), 1 / 3)
    boot = np.random.default_rng(2303).integers(len(groups), size=(10000, len(groups)))
    delta = {
        k: np.quantile((results["real"] - v)[boot].mean(1), [0.025, 0.975]).tolist()
        for k, v in results.items()
        if k != "real"
    }
    ok = all(
        delta[k][0] > 0
        for k in [
            "chance",
            "duration",
            "posture",
            "edges",
            "masks",
            "energy",
            "shuffle",
        ]
    )
    return {
        "n": len(ids),
        "groups": len(groups),
        "summary": summary,
        "intervals": delta,
        "superior": ok,
    }


def verified(root, out):
    rows, _ = data(root)
    s = read(out / "seal.json", digest(out / "seal.json"))
    expected = {
        "protocol": PROTOCOL,
        "review": REVIEW,
        "task": TASK,
        "native": NATIVE,
        "clock": CLOCK,
        "release": False,
    }
    if any(s[k] != v for k, v in expected.items()):
        raise ValueError("invalid contract")
    task = read(root / "lab23/task.json", TASK)
    labels = {i: c for c, ix in enumerate(task["intents"]) for i in ix}
    allowed = set(labels) - ALERT
    d = {int(i): r for i, r in read(out / "blind.json", s["blind"]).items()}
    if (
        set(d) != set(labels) | set(task["outside"])
        or {i for i, r in d.items() if r["alert"]} != ALERT
    ):
        raise ValueError("altered cohort")
    fit = read(out / "fit.json", s["fit"])
    if set(fit) != {str(rows[i]["group"]) for i in d}:
        raise ValueError("partial evaluation")
    for g, info in fit.items():
        if (
            set(info["train"]) != {i for i in allowed if rows[i]["group"] != int(g)}
            or set(info["held"]) != {i for i in d if rows[i]["group"] == int(g)}
            or info["model"] != digest(out / "models" / f"g{g}.safetensors")
        ):
            raise ValueError("group contamination or altered parameters")
    return rows, task, labels, d


def evaluate(root, out):
    rows, task, labels, d = verified(root, out)
    stats = {k: aggregate(rows, d, labels, k) for k in ROUTES}
    locations = {i: check_location(d[i], labels[i]) for i in labels}
    counts = {
        tag: sum(item[tag] for item in locations.values())
        for tag in ["admissible", "passes_numerical"]
    }
    brief = {
        k: sum(prediction(d[i][k], "real") == labels[i] for i in task["brief"])
        for k in ROUTES
    }
    admitted = all(i not in ALERT for i in task["pair"])
    clean = all(stats[r]["superior"] for r in ROUTES)
    eligible = (
        admitted
        and clean
        and all(locations[i]["admissible"] for i in task["pair"] + [task["paraphrase"]])
    )
    print(counts, brief, eligible, flush=True)
    return save(
        out / "summary.json",
        {
            "stats": stats,
            "seal": digest(out / "seal.json"),
            "locations": locations,
            "counts": counts,
            "short": brief,
            "pair_admitted": admitted,
            "advance": eligible,
            "release": False,
        },
    )
