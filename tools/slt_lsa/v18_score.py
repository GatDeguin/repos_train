"""Apply the V18 decision to sealed out-of-fold predictions."""

import argparse
from pathlib import Path

import numpy as np

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v13_score import binary, both
from .v17_features import WIDTH
from .v17_train import PLAN, cohort, window_weights
from .v18_infer import BASELINE, METHODS, REGIMES, WEIGHTS
from .v18_train import RULE, STAMP

SEAL = "a148c48ae318dd31ae472d01bacbaf574e188c2b8873912ab96bb63dc388e5d5"


def stats(v, g):
    a = np.asarray(v, float)
    if not a.size or a.ndim != 1 or len(a) != len(g) or not np.isfinite(a).all():
        raise ValueError("unpaired or empty values")
    keys, ix = np.unique(g, return_inverse=True)
    n = np.bincount(ix)
    total = np.bincount(ix, weights=a)
    resample = np.random.default_rng(18018).integers(len(n), size=(5000, len(n)))
    z = total[resample].sum(1) / n[resample].sum(1)
    return {
        "mean": float(a.mean()),
        "groups": len(keys),
        "n": len(a),
        "wins": int((a > 0).sum()),
        "ties": int((a == 0).sum()),
        "ci": np.quantile(z, [0.025, 0.975]).tolist() if len(n) > 1 else None,
        "group_mean": float((total / n).mean()),
    }


def fixed(start, z, q):
    return float(
        (window_weights(start, q["target"]) - window_weights(start, q["control"])) @ z
    )


def inside(s, span):
    return span[0] <= s + WIDTH // 2 < span[1]


def localization(data, plan, route, m):
    counts = {
        "n": len(plan),
        "peak": 0,
        "both": 0,
        "marked": 0,
        "rank": 0,
        "shuffled_rank": 0,
    }
    for q in plan:
        item = data[q["key"]]
        grid = item["starts"]
        d = item[route][m]
        peak = grid[int(np.argmax(d["ensemble"]))]
        hit = inside(peak, q["target_span"])
        counts["peak"] += hit
        counts["marked"] += d["margin"] > 0
        counts["both"] += hit and d["margin"] > 0
        for k, metric in (("ensemble", "rank"), ("shuffle", "shuffled_rank")):
            x = fixed(grid, d[k], q)
            counts[metric] += 1 if x > 1e-6 else 0 if x < -1e-6 else 0.5
    return counts


def one(data, q, route, m, reverse):
    item = data[q["key"]]
    d = item[route][m]
    r = d["reverse_seeds"] if reverse else d
    if r["control"] is None:
        return None
    if abs(r["start"] - r["control"]) < WIDTH:
        raise ValueError("overlapping interventions")
    v = {k: fixed(item["starts"], d[k], q) for k in ("ensemble", "shuffle")}
    for k in REGIMES:
        p, c = r["soft"] if k == "soft" else r["effect"][k]
        v[k] = p - c
    p, c = r["effect"]["all"]
    v["selected"] = p
    v["control"] = c
    v["switch"] = int(0 < r["base"] <= p and r["base"] > c)
    v["located_switch"] = int(
        v["switch"]
        and inside(r["start"], q["target_span"])
        and not inside(r["control"], q["target_span"])
    )
    return v


def pair_panel(data, plan, route, reverse):
    panel = [q for q in plan if q["placebo"]]
    result = {"eligible": len(panel), "missing": []}
    rows = []
    for q in panel:
        values = {
            m: [one(data, t, route, m, reverse) for t in (q, q["placebo"])]
            for m in METHODS
        }
        if any(None in v for v in values.values()):
            result["missing"].append(q["index"])
            continue
        rows.append((q, values))
    groups = [q["group"] for q, _ in rows]
    if not groups:
        raise ValueError("no common support")
    contrasts = {}
    for m in METHODS:
        result[m] = {}
        for k in rows[0][1][m][0]:
            pos, bg = np.array(
                [[a[k], b[k]] for _, items in rows for a, b in [items[m]]]
            ).T
            result[m][k] = {
                "positive": stats(pos, groups),
                "unmarked": stats(bg, groups),
                "delta": stats(pos - bg, groups),
            }
            if k == "all":
                contrasts[m] = pos - bg
    result["advantages"] = {
        m: stats(contrasts["v18"] - contrasts[m], groups) for m in ("v17", "sham")
    }
    return result


def decision(reports):
    tr = reports["train_archive"]
    primary = tr["forward"]
    x = primary["v18"]["all"]["delta"]
    gates = {
        "support": all(
            not t[k]["missing"]
            for t in reports.values()
            for k in ("forward", "reverse")
        ),
        "train_lower": x["ci"][0] > 0,
        "beats_v17": primary["advantages"]["v17"]["ci"][0] > 0,
        "beats_sham": primary["advantages"]["sham"]["ci"][0] > 0,
        "majority": 2 * x["wins"] > x["n"],
        "train_reverse": tr["reverse"]["v18"]["all"]["delta"]["mean"] > 0,
        "train_soft": primary["v18"]["soft"]["delta"]["mean"] > 0,
    }
    for k, t in reports.items():
        gates[k + "_joint"] = (
            t["localization"]["v18"]["both"] >= t["localization"]["v17"]["both"]
        )
        if k.startswith("dev_"):
            for v in ("all", "soft"):
                gates[k + "_" + v] = t["forward"]["v18"][v]["delta"]["mean"] > 0
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "meaning_verified": False,
        "release": False,
    }


def run(root, out):
    seal = verified_json(out / "seal.json", SEAL)
    if (
        seal["weights"] != WEIGHTS
        or seal["baseline"] != BASELINE
        or seal["code"] != digest(Path(__file__).with_name("v18_infer.py"))
        or seal["release"]
        or digest(RULE) != STAMP
        or digest(out / "weights.json") != WEIGHTS
        or any(digest(out / f) != v for f, v in seal["files"].items())
    ):
        raise ValueError("unverified outputs")
    plan = verified_json(root / "refs17/plan.json", PLAN)
    result = {}
    for tag in ("train", "dev"):
        f = tag + ".json"
        pred = verified_json(out / f, seal["files"][f])
        ds = cohort(root, tag == "dev")
        rows = ds["clips"]
        if set(pred) != {r["key"] for r in rows}:
            raise ValueError("incomplete panel")
        panel = plan[tag]["neg"]
        for route in ["archive", "mp4"] if tag == "dev" else ["archive"]:
            detection = {}
            for j, name in enumerate(("neg", "question")):
                y = np.array([r["y"][j] for r in rows])
                detection[name] = {}
                for m in METHODS:
                    field = "question" if j else "margin"
                    p = np.asarray([pred[r["key"]][route][m][field] > 0 for r in rows])
                    detection[name][m] = {
                        "binary": binary(y, p),
                        "pair": both(p, np.array(ds["pairs"][name])),
                    }
            result[tag + "_" + route] = {
                "detection": detection,
                "localization": {
                    m: localization(pred, panel, route, m) for m in METHODS
                },
                "forward": pair_panel(pred, panel, route, False),
                "reverse": pair_panel(pred, panel, route, True),
            }
    verdict = decision(result)
    print(verdict)
    save(
        out / "metrics.json",
        {
            "panels": result,
            "decision": verdict,
            "seal": SEAL,
            "source": digest(Path(__file__)),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
