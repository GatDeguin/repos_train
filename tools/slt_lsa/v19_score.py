"""Score a paired binary classifier with episode-clustered uncertainty."""

import argparse
import re
from pathlib import Path

import numpy as np

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v19 import WEIGHTS, code_digest, training
from .v19_base import inventory
from .v19_model import METHODS

SEAL = "76e10d32a791fc42e4f8195cfe3b58258038b4cdcd6bda38e6a61221448a44a2"
CONTROLS = ("v17", "v18", "duration", "coverage", "posture", "shuffle")


def confusion(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    if not len(y) or y.shape != p.shape:
        raise ValueError("support mismatch")
    a, b = int(y.sum()), int((~y).sum())
    c, d = int((y & p).sum()), int((~y & ~p).sum())
    return {
        "same": c,
        "changes": d,
        "positives": a,
        "negatives": b,
        "balanced": 0.5 * (c / a + d / b) if a and b else None,
    }


def weights(groups):
    a = np.asarray(groups)
    eps, ix = np.unique(a, return_inverse=True)
    ix = ix.reshape(a.shape)
    if len(eps) != 7 or np.any(ix[:, 0] == ix[:, 1]):
        raise ValueError("invalid episode pair")
    draws = np.random.default_rng(19019).integers(len(eps), size=(5000, len(eps)))
    counts = (draws[:, :, None] == np.arange(len(eps))).sum(1)
    w = counts[:, ix[:, 0]] * counts[:, ix[:, 1]]
    minus = (np.arange(len(eps))[:, None, None] != ix[None]).all(2)
    return w, minus


def accuracy(y, p, w):
    ok = y == p
    a = w[:, y].sum(1)
    b = w[:, ~y].sum(1)
    valid = (a > 0) & (b > 0)
    return 0.5 * (
        (w[:, y] @ ok[y].astype(float))[valid] / a[valid]
        + (w[:, ~y] @ ok[~y].astype(float))[valid] / b[valid]
    )


def summarize(records, rows):
    main = [r for r in records if r["panel"] == "main"]
    extra = [r for r in records if r["panel"] == "topic"]
    y = np.array([r["same"] for r in main])
    pairs = [[rows[r[key]] for key in ("a", "b")] for r in main]
    dev = np.array([any(c["split"] == "dev" for c in pair) for pair in pairs])
    exact = np.array(
        [
            re.findall(r"\w+", a["text"].casefold())
            == re.findall(r"\w+", b["text"].casefold())
            for a, b in pairs
        ]
    )
    w, minus = weights([[a["ep"], b["ep"]] for a, b in pairs])
    stats = {}
    boot = {}
    loo = {}
    for name in METHODS:
        if any(
            r[name]["same"] != (r[name]["distance"] <= r[name]["threshold"])
            for r in records
        ):
            raise ValueError("threshold inconsistency")
        p = np.array([r[name]["same"] for r in main])
        boot[name] = accuracy(y, p, w)
        loo[name] = accuracy(y, p, minus)
        stats[name] = {
            "main": confusion(y, p),
            "train": confusion(y[~dev], p[~dev]),
            "dev": confusion(y[dev], p[dev]),
            "exact": confusion(y[y & exact], p[y & exact]),
            "near": confusion(y[y & ~exact], p[y & ~exact]),
            "topic": [not r[name]["same"] for r in extra],
            "interval": np.quantile(boot[name], [0.025, 0.975]).tolist(),
            "loo_range": [float(min(loo[name])), float(max(loo[name]))],
        }
    gains = {}
    for name in METHODS:
        if name == "v19":
            continue
        delta = boot["v19"] - boot[name]
        take = loo["v19"] - loo[name]
        gains[name] = {
            "gain": stats["v19"]["main"]["balanced"] - stats[name]["main"]["balanced"],
            "interval": np.quantile(delta, [0.025, 0.975]).tolist(),
            "valid": len(delta),
            "loo_range": [float(min(take)), float(max(take))],
        }
    return {"scores": stats, "advantages": gains}


def triads(items, methods):
    out = {}
    for m in methods:
        scores = [
            float(r["close"][m]["distance"] < r["other"][m]["distance"])
            + 0.5 * float(r["close"][m]["distance"] == r["other"][m]["distance"])
            for r in items
        ]
        out[m] = {"wins": scores, "train": sum(scores[:8]), "dev": sum(scores[8:])}
    return out


def verdict(routes, trios):
    gates = {}
    content = {}
    for name in ("pairs", "native"):
        p = routes[name]
        same = p["scores"]["v19"]["main"]
        gates[name + "_balanced"] = same["balanced"] >= 0.75
        gates[name + "_each"] = (
            same["same"] / same["positives"] >= 0.70
            and same["changes"] / same["negatives"] >= 0.70
        )
        for k in CONTROLS:
            gates[name + "_vs_" + k] = p["advantages"][k]["gain"] >= 0.05
        tests = p["scores"]["v19"]["topic"]
        content[name + "_topic"] = sum(tests) >= 6 and all(tests[:2])
    for k in ("v17", "v18"):
        gates["interval_" + k] = routes["pairs"]["advantages"][k]["interval"][0] > 0
    content["dev"] = trios["v19"]["dev"] == 3
    return {
        "representation": gates,
        "content": content,
        "improved": all(gates.values()),
        "transfer": all(gates.values()) and all(content.values()),
        "release": False,
    }


def run(root):
    out = root / "r19"
    clips, plan, _ = inventory(root)
    rows = {r["idx"]: r for r in clips}
    seal = verified_json(out / "seal.json", SEAL)
    f = seal["files"]
    w = verified_json(out / "weights.json", WEIGHTS)
    if (
        f["weights"] != WEIGHTS
        or w["model"] != digest(Path(__file__).with_name("v19_model.py"))
        or w["code"] != code_digest()
    ):
        raise ValueError("weights")
    results = {}
    predictions = {}
    for k in ("pairs", "native", "clock", "native_clock"):
        data = verified_json(out / (k + ".json"), f[k])
        for p, r in zip(plan, data, strict=True):
            ex = {rows[p[t]]["episode"] for t in ("a", "b")}
            if any(p[t] != r[t] for t in p) or w["folds"][r["fold"]][
                "train"
            ] != training(plan, rows, ex):
                raise ValueError("mismatched split")
        results[k] = summarize(data, rows)
        predictions[k] = data
    trios = triads(verified_json(out / "triads.json", f["triads"]), METHODS)
    drift = {
        k: {
            m: sum(
                x[m]["same"] != y[m]["same"]
                for x, y in zip(predictions["pairs"], predictions[k], strict=True)
            )
            for m in METHODS
        }
        for k in ("native", "clock", "native_clock")
    }
    v = verdict(results, trios)
    save(
        out / "metrics.json",
        {
            "panels": results,
            "transfer": trios,
            "drift": drift,
            "decision": v,
            "seal": SEAL,
            "code": digest(Path(__file__)),
        },
    )
    print(v)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
