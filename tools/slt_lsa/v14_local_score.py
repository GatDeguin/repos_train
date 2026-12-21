"""Score V14-L only after all five folds have been sealed."""

import argparse
from pathlib import Path

import numpy as np

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v14_data import read
from .v14_local import BASE, MEASURED, PLAN, PROTOCOL, windows

TOL = 1e-10


def award(a):
    d = a[0] - a[1]
    return 0.5 if abs(d) <= TOL else float(d > 0)


def peak_credit(start, stop, ticks, scores):
    hit = (np.array(ticks) + 12) / 16
    peak = max(scores) - np.asarray(scores) <= TOL
    return ((hit[peak] >= start) & (hit[peak] < stop)).mean()


def estimate(groups, y):
    u, idx = np.unique(groups, return_inverse=True)
    n = np.bincount(idx)
    pos = np.bincount(idx, weights=y)
    draws = np.random.default_rng(14014).integers(len(u), size=(5000, len(u)))
    ci = np.quantile(pos[draws].sum(1) / n[draws].sum(1), [0.025, 0.975])
    worst = ((pos.sum() - pos) / (n.sum() - n)).min()
    return {
        "n": len(y),
        "groups": len(u),
        "mean": float(np.mean(y)),
        "ci": ci.tolist(),
        "drop_group_min": float(worst),
    }


def evaluate(root, out):
    seal = read(out / "seal.json")
    if (
        seal["protocol"] != digest(PROTOCOL)
        or seal["plan"] != PLAN
        or seal["baseline"] != BASE
        or seal["release"]
    ):
        raise ValueError("bad protocol")
    gold = verified_json(root / "timing14/plan.json", PLAN)["items"]
    before = verified_json(root / "timing14/measured.json", MEASURED)["rows"]
    source = verified_json(root / "r14/seal.json", BASE)
    data = verified_json(root / "r14/data.json", source["data"])
    pred = verified_json(out / "pred.json", seal["pred"])
    if set(pred) != set(gold):
        raise ValueError("cohort changed")
    for k, r in pred.items():
        if r["starts"] != windows(gold[k]["samples"]) or not all(
            len(v) == len(r["starts"]) and np.isfinite(v).all()
            for v in r["scan"].values()
        ):
            raise ValueError("invalid scan")
    yes = sorted(k for k, x in gold.items() if x["status"] == "positive")
    matched = [k for k in yes if "control" in gold[k]]
    if (len(yes), len(matched)) != (56, 42):
        raise ValueError("missing data")

    def summary(keys, fn):
        return estimate([gold[k]["group"] for k in keys], [fn(k) for k in keys])

    def fixed(k, m):
        if m == "v14":
            return award(before[k]["0"]["v14"])
        if m == "placebo":
            return fixed(gold[k]["control"], "local")
        return award(pred[k]["fixed"][m])

    def scan(k, m):
        start, end, flag = gold[k]["segments"][gold[k]["pair"][3]]
        if not flag:
            raise ValueError("wrong target")
        r = pred[k]
        return peak_credit(
            start,
            end,
            r["starts"],
            np.zeros(len(r["starts"])) if m == "uniform" else r["scan"][m],
        )

    f = {
        m: summary(yes, lambda k, m=m: fixed(k, m))
        for m in ["local", "random", "v14", "shuffle", "static", "blank"]
    }
    f["matched"] = summary(matched, lambda k: fixed(k, "local"))
    f["placebo"] = summary(matched, lambda k: fixed(k, "placebo"))
    for label, order in [("first", True), ("last", False)]:
        ks = [k for k in yes if (gold[k]["pair"][0] < gold[k]["pair"][1]) == order]
        f[label] = summary(ks, lambda k: fixed(k, "local"))
    df = {
        m: summary(
            matched if m == "placebo" else yes,
            lambda k, m=m: fixed(k, "local") - fixed(k, m),
        )
        for m in ["v14", "random", "shuffle", "placebo"]
    }
    s = {
        m: summary(yes, lambda k, m=m: scan(k, m))
        for m in ["local", "v14", "shuffle", "uniform"]
    }
    ds = {
        m: summary(yes, lambda k, m=m: scan(k, "local") - scan(k, m))
        for m in ["v14", "shuffle", "uniform"]
    }
    ks = [c["key"] for c in data["clips"]]
    other = {ks[i]: ks[j] for i, j in data["pairs"]["neg"]}

    def compare(k, m):
        return award([max(pred[i]["scan"][m]) for i in (k, other[k])])

    t = {
        m: summary(list(other), lambda k, m=m: compare(k, m))
        for m in ["local", "v14", "shuffle"]
    }
    passes = bool(
        f["local"]["mean"] >= 0.60
        and all(x["ci"][0] > 0 for x in df.values())
        and min(f[m]["mean"] for m in ["first", "last"]) > 0.50
        and all(fixed(k, m) == 0.5 for k in yes for m in ("blank", "static"))
    )
    return {
        "fixed": f,
        "delta_fixed": df,
        "scan": s,
        "delta_scan": ds,
        "transfer": t,
        "pass_fixed": passes,
        "pass_scan": passes and all(x["ci"][0] > 0 for x in ds.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    save(a.out / "metrics.json", evaluate(a.root, a.out))
