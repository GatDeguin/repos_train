"""Compare complete frozen predictions, with resampling at recording-group level."""

import argparse
from pathlib import Path

import numpy as np

from .transfer import digest
from .v9_data import save
from .v13_data import AXES, verified_json
from .v13_score import binary, boot, both, rank
from .v14_data import load_pose, read
from .v14_score import bin_boot
from .v15_model import extract, predict
from .v15_train import PLAN, PROTOCOL, SOURCE, get_nets

LOCAL = "54d042eddb28365128b3fab7c18b2fbcccdd4446988efc6bab490b6e9566fc93"
EPS = 1e-8


def credit(diff):
    return np.where(np.abs(diff) <= EPS, 0.5, (diff > 0).astype(float))


def peaks(ticks, scores, interval):
    at = (np.array(ticks) + 12) / 16
    top = np.asarray(scores) >= max(scores) - EPS
    a, b = interval
    return float(np.mean(((at >= a) & (at < b))[top]))


def measure(data, pred, j, dev):
    rows = data["clips"]
    keys = [c["key"] for c in rows]
    if len(keys) != len(pred) or set(keys) != set(pred):
        raise ValueError("cohort mismatch")
    by = np.array([c["episode" if dev else "group"] for c in rows])
    y = np.array([c["y"] for c in rows])
    pairs = np.array(data["pairs"][AXES[j]], int).reshape(-1, 2)
    p, n = pairs.T
    if (
        len(set(pairs.ravel())) != pairs.size
        or (by[p] != by[n]).any()
        or (y[p, j] != 1).any()
        or (y[n, j] != 0).any()
        or (y[p, 1 - j] != y[n, 1 - j]).any()
        or (y[p, 1 - j] < 0).any()
    ):
        raise ValueError("bad pairs")
    y = y[:, j]
    scores = {
        name: np.array([pred[k]["scores"][name][j] for k in keys])
        for name in pred[keys[0]]["scores"]
    }
    z = {name: v > 0 for name, v in scores.items()}
    w = {name: credit(v[p] - v[n]) for name, v in scores.items()}
    m = {name: (a[p] & ~a[n]).astype(float) for name, a in z.items()}
    stats = {
        name: {
            "binary": binary(y, z[name]),
            "rank": rank(w[name]),
            "pair": both(z[name], pairs),
        }
        for name in z
    }
    delta = {}
    for name in ("v14", "v14d", "mean", "shuffle", "availability", "permuted"):
        ci = (
            boot(by[p], {"rank": w["v15"] - w[name], "both": m["v15"] - m[name]})
            if len(p)
            else {}
        )
        delta[name] = {
            "ba": bin_boot(y, z["v15"], z[name], by)["interval"],
            **{k: ci[k]["interval"] if k in ci else None for k in ("rank", "both")},
        }
    a = stats["v15"]["binary"]
    gates = {"support": len(pairs) >= 100 and len(set(by[p])) >= 10}
    for name in ("v14", "v14d"):
        b = stats[name]["binary"]
        gates[name] = bool(
            a["ba"] is not None
            and a["ba"] >= b["ba"] + 0.02
            and delta[name]["ba"]
            and delta[name]["ba"][0] > 0
            and a["sensitivity"] >= b["sensitivity"]
            and a["fp"] <= b["fp"]
            and stats["v15"]["pair"]["both"] > stats[name]["pair"]["both"]
        )
    out = {
        "metrics": stats,
        "vs": delta,
        "gates": gates,
        "pair_groups": len(set(by[p])),
    }
    if dev:
        for label, mask in [
            ("five", np.array([not c["history"] for c in rows])),
            (
                "seven",
                np.array([not c["history"] and not c["prior_plans"] for c in rows]),
            ),
        ]:
            out[label] = {k: binary(y[mask], z[k][mask]) for k in z}
    return out


def localization(root, out, pred, stamp):
    plan = verified_json(root / "timing14/plan.json", PLAN)["items"]
    old = verified_json(root / "local14/pred.json", LOCAL)
    ids = sorted(k for k, a in plan.items() if a["status"] == "positive")
    if len(ids) != 56:
        raise ValueError("timing plan")
    net = [get_nets(out, j, stamp)["v15"] for j in range(5)]
    byclip = {}
    for k in ids:
        v = plan[k]
        r = pred[k]
        ticks = r["starts"]
        if ticks != old[k]["starts"]:
            raise ValueError("different windows")
        seg = v["segments"][v["pair"][3]]
        if not seg[2]:
            raise ValueError("bad interval")
        scores = {mode: np.asarray(a)[:, 0] for mode, a in r["scan"].items()}
        scores.update(
            {
                "v14": old[k]["scan"]["v14"],
                "v14l": old[k]["scan"]["local"],
                "uniform": np.zeros(len(ticks)),
            }
        )
        hits = {mode: peaks(ticks, z, seg[:2]) for mode, z in scores.items()}
        rec = {"hit": hits}

        def given(idx):
            c = plan[idx]
            x = load_pose(root / "work/x" / (idx + ".npz"), idx, c["x_sha"])
            i, j, length = c["pair"][:3]
            margins = []
            for a in [i, j]:
                mats, _ = extract(x[a : a + length], ("v15",))
                margins.append(float(predict(net[c["fold"]], mats["v15"])[0][0]))
            return margins

        rec["given"] = given(k)
        if "control" in v:
            q = v["control"]
            if plan[q]["group"] != v["group"] or plan[q]["target"] != 0:
                raise ValueError("bad position control")
            rec["placebo"] = given(q)
        byclip[k] = rec
    save(out / "timing.json", byclip)
    scores = {
        tag: np.array([byclip[k]["hit"][tag] for k in ids])
        for tag in byclip[ids[0]]["hit"]
    }
    group = np.array([plan[k]["group"] for k in ids])
    main = boot(group, scores)
    diff = boot(
        group, {name: scores["v15"] - v for name, v in scores.items() if name != "v15"}
    )

    def rate(keys, mode):
        pairs = np.array([byclip[k][mode] for k in keys])
        return credit(pairs[:, 0] - pairs[:, 1])

    matched = [k for k in ids if "placebo" in byclip[k]]
    g = np.array([plan[k]["group"] for k in matched])
    real = rate(matched, "given")
    control = rate(matched, "placebo")
    pos = boot(g, {"target": real, "control": control, "delta": real - control})
    passing = (
        all(
            diff[t]["interval"][0] > 0
            for t in ("uniform", "v14", "v14l", "shuffle", "mean", "permuted")
        )
        and pos["delta"]["interval"][0] > 0
    )
    return {
        "clips": len(ids),
        "groups": len(set(group)),
        "main": main,
        "vs": diff,
        "position": pos,
        "given": boot(group, {"v15": rate(ids, "given")}),
        "position_n": len(matched),
        "pass": bool(passing),
    }


def run(root, out, dev):
    stamp = read(out / "seal.json")
    if (
        stamp["protocol"] != digest(PROTOCOL)
        or stamp["data"] != SOURCE
        or stamp["release"]
    ):
        raise ValueError("bad experiment")
    if dev:
        seal = read(out / "dev_seal.json")
        if seal["fit"] != digest(out / "seal.json") or seal["release"]:
            raise ValueError("wrong fit")
        ds = verified_json(root / "held15/data.json", seal["data"])
        pred = verified_json(out / "dev.json", seal["pred"])
    else:
        ds = verified_json(root / "r14/data.json", SOURCE)
        pred = verified_json(out / "pred.json", stamp["pred"])
    result = {axis: measure(ds, pred, j, dev) for j, axis in enumerate(AXES)}
    if not dev:
        result["localization"] = localization(root, out, pred, stamp)
    result.update({"release": False, "translation": None})
    save(out / ("dev_metrics.json" if dev else "metrics.json"), result)
    print("panel", len(ds["clips"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--dev", action="store_true")
    run(**vars(p.parse_args()))
