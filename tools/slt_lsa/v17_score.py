"""Join closed predictions to interval references. A subtitle is a weak label."""

import argparse
from pathlib import Path

import numpy as np

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v13_score import binary, both
from .v17_features import REGIONS, WIDTH
from .v17_infer import WEIGHTS, approved_views
from .v17_train import PLAN, cohort, window_weights

CHECKSUMS = {
    "dev": {
        "seal": "b768c126322b10bf3ea691a130db10d6de0d06a9c52fbf132118c10a3b22663c",
        "stability": "b78a232c0955d7374810f8a65325188738bc139da3a35a29d2d9e044d31a6bc1",
        "attribution": "80320e1a45b7072a2e217fb2cef19c994b4ebf11f8fa1decdef176c597137372",
    },
    "train": {
        "seal": "163790a4408294a4ddcb571fbe7f739786eb9edda74abfd8790df16f33339a01",
        "stability": "3a26a3f51c244b090056f1e379a102321690b1e0f59ea6fd126c305b9321f251",
        "attribution": "a1eab1f2ba189d727c868a9bc1a71303e8b38a29093bfae960017498717daf32",
    },
}


def stats(vals, groups, equal=False):
    vals = np.asarray(vals, float)
    if len(vals) != len(groups) or not len(vals) or not np.isfinite(vals).all():
        raise ValueError("invalid observations")
    labels, inv = np.unique(groups, return_inverse=True)
    count = np.bincount(inv)
    total = np.bincount(inv, weights=vals)
    if equal:
        total = total / count
        count = np.ones_like(count)
    rate = float(total.sum() / count.sum())
    d = {
        "n": len(vals),
        "groups": len(labels),
        "mean": rate,
        "interval": None,
        "min_leave_one": None,
    }
    if len(labels) >= 2:
        ix = np.random.default_rng(17017).integers(
            len(labels), size=(5000, len(labels))
        )
        rates = total[ix].sum(1) / count[ix].sum(1)
        d.update(
            interval=np.quantile(rates, [0.025, 0.975]).tolist(),
            min_leave_one=float(((total.sum() - total) / (count.sum() - count)).min()),
        )
    return d


def credit(x):
    return 1.0 if x > 1.0e-6 else 0.0 if x < -1.0e-6 else 0.5


def compare(r, q, axis, route, mode):
    grid = r["starts"]
    packet = r[route][mode]
    z = np.array(packet["curve"])[:, axis]
    if not np.isfinite(z).all() or len(z) != len(grid):
        raise ValueError("bad curve")
    delta = (window_weights(grid, q["target"]) - window_weights(grid, q["control"])) @ z
    t = grid[int(np.argmax(z))] + WIDTH // 2
    a, b = q["target_span"]
    hit = a <= t < b
    return {
        "credit": credit(delta),
        "delta": float(delta),
        "peak": t,
        "hit": bool(hit),
        "positive": bool(packet["margin"][axis] > 0),
        "before": q["target"][0] < q["control"][0],
    }


def temporal(pred, plan, j, route, mode):
    rows = [compare(pred[q["key"]], q, j, route, mode) for q in plan]
    groups = [q["group"] for q in plan]
    val = [r["credit"] for r in rows]
    t = stats(val, groups)
    t.update(
        wins=val.count(1.0),
        ties=val.count(0.5),
        peak=sum(r["hit"] for r in rows),
        both=sum(r["hit"] and r["positive"] for r in rows),
        positive=sum(r["positive"] for r in rows),
    )
    for before, tag in [(True, "first"), (False, "last")]:
        scores = [r["credit"] for r in rows if r["before"] == before]
        t[tag] = [float(sum(scores)), len(scores)]
    if route == "archive":
        i = [i for i, q in enumerate(plan) if q["placebo"] is not None]
        if i:
            placebo = [plan[k]["placebo"] for k in i]
            z = [compare(pred[q["key"]], q, j, route, mode)["credit"] for q in placebo]
            t["matched"] = float(sum(val[k] for k in i))
            t["placebo"] = float(sum(z))
            t["difference"] = stats(
                [val[k] - a for k, a in zip(i, z, strict=True)], [groups[k] for k in i]
            )
    return t, val


def rank(pred, plan, j):
    g = [q["group"] for q in plan]
    result = {}
    vals = {}
    for mode in pred[plan[0]["key"]]["archive"]:
        result[mode], vals[mode] = temporal(pred, plan, j, "archive", mode)
        if mode != "stable":
            result[mode]["stable_minus"] = stats(
                np.subtract(vals["stable"], vals[mode]), g
            )
    if all("mp4" in pred[c["key"]] for c in plan):
        for mode in ("stable", "raw"):
            result["mp4_" + mode], _ = temporal(pred, plan, j, "mp4", mode)
    s = result["stable"]
    ready = (
        s["n"] >= 50
        and s["groups"] >= 10
        and s["mean"] >= 0.60
        and s["interval"][0] > 0.50
        and s["min_leave_one"] > 0.50
        and all(s[k][0] > s[k][1] * 0.5 for k in ("first", "last"))
        and all(
            result[k]["stable_minus"]["mean"] >= 0.05
            and result[k]["stable_minus"]["interval"][0] > 0
            for k in ("shuffle", "static")
        )
        and result["permuted"]["stable_minus"]["mean"] > 0
        and s["difference"]["mean"] > 0
    )
    return {"modes": result, "weak_ranking_pass": bool(ready)}


def stability(saved, rows):
    group = {c["key"]: c["group"] for c in rows}
    paired = [k for k, v in saved.items() if all(q is not None for q in v.values())]
    g = [group[k] for k in paired]
    res = {"total": len(saved), "paired": len(paired)}
    for name in ("stable", "raw", "v16t"):
        res[name] = {
            metric: stats([saved[k][name][metric] for k in paired], g, True)
            for metric in ("aligned", "shifted", "ratio", "nearest", "win")
        }
    for mode in ("raw", "v16t"):
        for field in ("ratio", "win", "nearest"):
            res[mode]["stable_minus_" + field] = stats(
                [saved[k]["stable"][field] - saved[k][mode][field] for k in paired],
                g,
                True,
            )
    a, b = res["stable"], res["raw"]
    res["relative_reduction"] = 1 - a["ratio"]["mean"] / b["ratio"]["mean"]
    res["passes"] = bool(
        len(saved) == len(paired)
        and res["relative_reduction"] >= 0.10
        and b["stable_minus_ratio"]["interval"][1] < 0
        and a["win"]["mean"] >= 0.75
        and b["stable_minus_win"]["mean"] >= -0.02
    )
    return res


def intervention(attr, plan, j):
    items = [(q, attr[q["key"]][j]) for q in plan]
    valid = [(q, r) for q, r in items if r["control"] is not None]
    d = {"total": len(items), "available": len(valid)}
    if not valid:
        return d
    g = [q["group"] for q, r in valid]
    d["peak_in_target"] = sum(
        q["target_span"][0] <= r["start"] + 12 < q["target_span"][1] for q, r in valid
    )
    for region in REGIONS:
        a, b = np.array([r["effect"][region] for q, r in valid]).T
        d[region] = {
            "peak_drop": float(a.mean()),
            "control_drop": float(b.mean()),
            "effect": stats(a - b, g),
            "greater": int((a > b + 1e-6).sum()),
            "opposite": int((a < -1e-6).sum()),
            "loses_positive": sum(
                r["base"] > 0 and r["base"] - float(v) <= 0
                for (_, r), v in zip(valid, a, strict=True)
            ),
        }
    return d


def main(root, out, dev):
    tag = "dev" if dev else "train"
    s = verified_json(out / (tag + "_seal.json"), CHECKSUMS[tag]["seal"])
    if (
        s["release"]
        or s["weights"] != WEIGHTS
        or s["code"] != digest(Path(__file__).with_name("v17_infer.py"))
    ):
        raise ValueError("bad prediction seal")
    pred = verified_json(out / (tag + ".json"), s["pred"])
    data = cohort(root, dev)
    plan = verified_json(root / "refs17/plan.json", PLAN)[tag]
    prior = verified_json(out / (tag + "_stability.json"), CHECKSUMS[tag]["stability"])
    attr = verified_json(
        out / (tag + "_attribution.json"), CHECKSUMS[tag]["attribution"]
    )
    if (
        attr["weights"] != WEIGHTS
        or attr["code"] != digest(Path(__file__).with_name("v17_attribute.py"))
        or attr["release"]
    ):
        raise ValueError("intervention drift")
    rows = data["clips"]
    view = approved_views(root, dev)
    if (
        set(prior) != set(view)
        or set(pred) != {r["key"] for r in rows}
        or set(pred) != set(attr["entries"])
    ):
        raise ValueError("cohort drift")
    result = {
        "panel": tag,
        "seal": digest(out / (tag + "_seal.json")),
        "stability": stability(prior, rows),
        "axes": {},
        "release": False,
        "semantic_confirmation": False,
    }
    for j, axis in enumerate(("neg", "question")):
        y = np.array([r["y"][j] for r in rows])
        a = rank(pred, plan[axis], j)
        a["intervention"] = intervention(attr["entries"], plan[axis], j)
        a["detection"] = {}
        for route in ["archive", "mp4"] if dev else ["archive"]:
            for mode in pred[rows[0]["key"]][route]:
                z = np.array([pred[c["key"]][route][mode]["margin"][j] for c in rows])
                a["detection"][route + "_" + mode] = {
                    "binary": binary(y, z > 0),
                    "pair": both(z > 0, np.array(data["pairs"][axis])),
                }
        a["changes"] = sum(
            (pred[k]["archive"]["stable"]["margin"][j] > 0)
            != (pred[k]["mp4"]["stable"]["margin"][j] > 0)
            for k in view
        )
        result["axes"][axis] = a
        print(tag, axis, a["weak_ranking_pass"], a["modes"]["stable"], a["changes"])
    save(out / (tag + "_metrics.json"), result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--dev", action="store_true")
    main(**vars(p.parse_args()))
