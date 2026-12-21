"""Frozen V13 gates for weak operator discrimination and region sensitivity."""

import argparse
from pathlib import Path

import numpy as np

from .transfer import digest
from .v6_score import load
from .v9_data import save
from .v13_data import AXES, codes, verified_json
from .v13_train import data_for, split

BASELINE = "a1c9aff97f4ebd985f1ac8cee57137683b530fdce2fada2cb3bba9a23239b2c8"
PANEL = "6724c1e56286f63a4b019b2d761c87c4f7b54cab2fdcca0be7fa6aa77142e226"
MASKS = "f6e618bf769a73da8eb7a623a3884411ef617060238cbf3d16dc800dd0ff34d2"
CONTROLS = ("availability", "permuted", "static", "shuffle")


def binary(y, pred):
    sel = y >= 0
    y, p = (q[sel].astype(bool) for q in (y, pred))
    tp, fp, tn, fn = (int(u.sum()) for u in [p & y, p & ~y, ~p & ~y, ~p & y])
    tpr = tp / max(1, tp + fn)
    tnr = tn / max(1, tn + fp)
    return {
        "n": len(y),
        "unknown": int((~sel).sum()),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "sensitivity": tpr,
        "specificity": tnr,
        "precision": tp / max(tp + fp, 1),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "ba": 0.5 * (tpr + tnr) if min(tp + fn, tn + fp) > 0 else None,
    }


def both(p, idx):
    pos, neg = p[idx].T
    return {
        "n": len(pos),
        "both": int((pos & ~neg).sum()),
        "swapped": int((neg & ~pos).sum()),
        "same": int((neg == pos).sum()),
    }


def win(z, idx):
    a, b = z[idx].T
    return (a > b) + 0.5 * (a == b)


def rank(v):
    return {
        "n": len(v),
        "wins": int((v == 1).sum()),
        "ties": int((v == 0.5).sum()),
        "rate": float(v.mean()) if len(v) else None,
    }


def boot(g, measures):
    u, i = np.unique(g, return_inverse=True)
    n = np.bincount(i)
    draws = np.random.default_rng(13000).integers(0, len(u), (5000, len(u)))
    den = n[draws].sum(1)
    result = {}
    for k, v in measures.items():
        num = np.bincount(i, weights=v)
        obs = num[draws].sum(1) / den
        result[k] = {
            "estimate": float(v.mean()),
            "interval": np.quantile(obs, [0.025, 0.975]).tolist(),
            "min_leave_one": float(np.min((num.sum() - num) / (len(v) - n)))
            if len(u) > 1
            else None,
        }
    return result


def checks(r, metrics, unc):
    scores = {k: v["rate"] for k, v in r.items()}
    return {
        "rank": scores["real"] >= 0.60,
        "margin": scores["real"] - max(scores[k] for k in CONTROLS) >= 0.05,
        "positive": all(unc[k]["interval"][0] > 0 for k in CONTROLS),
        "replicas": min(scores["seed1301"], scores["seed1302"]) > 0.5,
        "robust": unc["real"]["min_leave_one"] > 0.5,
        "blank": scores["blank"] == 0.5,
        "ba": metrics["real"]["ba"] - metrics["v11"]["ba"] >= 0.02,
        "fp": metrics["real"]["fp"] <= metrics["v11"]["fp"],
    }


def cover(row):
    n, h, f, lh, lf = row
    return h * 8 >= 42 * n and f * 2 >= 42 * n and max(lh, lf) <= 16


def occluded(rows, y, g):
    out = {}
    for name, code in [("positive", 1), ("negative", 0)]:
        ids = [i for i, v in enumerate(rows) if v and y[i] == code]
        if not ids:
            out[name] = {"n": 0}
            continue
        a = np.asarray([rows[i] for i in ids])
        peak, matched = a[:, -2:].T
        out[name] = {
            "n": len(ids),
            "peak_drop": float(peak.mean()),
            "matched_drop": float(matched.mean()),
            "greater": int((peak > matched).sum()),
            "mean_gap": boot(g[ids], {"effect": peak - matched})["effect"],
        }
    return out


def evaluate(data, y, axis, raw, answers, occ, quality):
    g = np.asarray(data["groups"])
    ep = np.asarray(data["episodes"])
    pairs = np.asarray(data["pairs"][AXES[axis]], int)
    a, b = pairs.T
    if not (
        np.all(g[a] == g[b])
        and np.all(ep[a] == ep[b])
        and np.all(y[a] == 1)
        and np.all(y[b] == 0)
        and len(np.unique(pairs)) == pairs.size
    ):
        raise ValueError("pair leak")
    clean = np.asarray(data["clean"], bool)
    z = {k: v[:, axis] for k, v in raw.items()}
    predicted = {k: v[:, axis] for k, v in answers.items()}
    hits = {k: win(v, pairs) for k, v in z.items()}
    summary = {k: rank(v) for k, v in hits.items()}
    metrics = {k: binary(y, p) for k, p in predicted.items()}
    paired = {k: both(p, pairs) for k, p in predicted.items()}
    unc = boot(
        g[a], {"real": hits["real"], **{k: hits["real"] - hits[k] for k in CONTROLS}}
    )
    gate = checks(summary, metrics, unc)
    sub = {}
    for name, t in [
        ("clean", clean),
        ("quality", quality),
        ("clean_quality", quality & clean),
    ]:
        sub[name] = {
            "clips": {k: binary(y[t], p[t]) for k, p in predicted.items()},
            "pairs": {k: rank(v[t[a] & t[b]]) for k, v in hits.items()},
        }
    episodes = {
        s: {
            "clips": binary(y[ep == s], predicted["real"][ep == s]),
            "pairs": rank(hits["real"][ep[a] == s]),
        }
        for s in sorted(set(ep))
    }
    return {
        "groups": len(set(g[a])),
        "pairs": summary,
        "decisions": paired,
        "binary": metrics,
        "bootstrap": unc,
        "subsets": sub,
        "occlusion": occluded(occ, y, g),
        "by_episode": episodes,
        "checks": gate,
        "diagnostic_pass": all(gate.values()),
    }


def external(panel, transfer, prior):
    if transfer["keys"] != panel["keys"]:
        raise ValueError("panel keys")
    labels = np.array(panel["y"])
    oldroot = prior / "r12/transfer"
    seals = verified_json(
        oldroot / "seals.json",
        "d7694a61827c4b96db6431087dc054fe515a65051aa17dc172fc2e2c47cb91a7",
    )
    q = np.asarray(panel["usable"])
    out = {}
    for i, axis in enumerate(AXES):
        y = labels[:, i]
        idx = np.array(
            [[k, k ^ 1] for k in range(len(y)) if y[k] == 1 and y[k ^ 1] == 0], int
        )
        ids = q[idx].all(1)
        res = {}
        decisions = []
        for k in ("archive", "mp4"):
            old = verified_json(oldroot / (k + ".json"), seals[k])
            if old["keys"] != panel["keys"]:
                raise ValueError("incompatible V11")
            z = np.array(transfer[k]["scores"]["real"])[:, i]
            p = z > transfer[k]["cut"][i]
            decisions.append(p)
            state = {
                "rank": rank(win(z, idx)),
                "binary": binary(y, p),
                "pairs": both(p, idx),
                "usable_pairs": both(p, idx[ids]),
                "usable_rank": rank(win(z, idx[ids])),
            }
            for name in ("v11", "real"):
                pred = np.array([codes(v) for v in old["modes"][name]], bool)[:, i]
                state["v11" if name == "v11" else "v12a"] = {
                    "binary": binary(y, pred),
                    "pairs": both(pred, idx),
                }
            res[k] = state
        res["unchanged"] = int((decisions[0] == decisions[1]).sum())
        out[axis] = res
    return out


def score(prior, out):
    data = data_for(out)
    n = len(data["keys"])
    mask = verified_json(prior / "pares13_masks.json", MASKS)
    quality = np.array([cover(mask[k]) for k in data["keys"]])
    seals = load(out / "seals.json")
    baseline = verified_json(prior / "r121/seals.json", BASELINE)
    occ = [[None] * n for i in range(2)]
    raw = {}
    answers = {
        k: np.zeros((n, 2), bool)
        for k in ("v11", "v12c", "real", "seed1301", "seed1302")
    }
    expected = None
    for j in range(5):
        root = out / f"fold-{j}"
        _, _, idx = split(data, j)
        path = f"fold-{j}/pred.json"
        p = verified_json(out / path, seals[path])
        fields = set(p["scores"])
        if expected is not None and fields != expected:
            raise ValueError("mode drift")
        expected = fields
        if (
            p["keys"] != [data["keys"][k] for k in idx]
            or p["model"] != digest(root / "model.json")
            or p["cut"] != load(root / "model.json")["cut"]
        ):
            raise ValueError("prediction contract")
        for d in (0, 1):
            for i, r in zip(idx, p["occlusion"][d], strict=True):
                occ[d][i] = r
        for name, seq in p["scores"].items():
            if not np.isfinite(seq).all() or np.shape(seq) != (len(idx), 2):
                raise ValueError("missing scores")
            raw.setdefault(name, np.zeros((n, 2)))[idx] = seq
            if name in answers:
                answers[name][idx] = np.asarray(seq) > np.asarray(p["cut"])
        for name, q, m in [("v11", "main", "v11"), ("v12c", "agreement", "real")]:
            old = verified_json(
                prior / f"r121/fold-{j}" / (q + ".json"), baseline[f"{j}-{q}"]
            )
            if old["keys"] != p["keys"]:
                raise ValueError("order mismatch")
            answers[name][idx] = np.asarray([codes(v) for v in old["modes"][m]])
    for k in ("v11", "v12c"):
        raw[k] = answers[k].astype(float)
    y = np.asarray(data["y"])
    reports = {
        k: evaluate(data, y[:, i], i, raw, answers, occ[i], quality)
        for i, k in enumerate(AXES)
    }
    panel = verified_json(out / "panel.json", PANEL)
    transfer = verified_json(out / "transfer.json", seals["transfer.json"])
    test = external(panel, transfer, prior)
    return {
        "seals": digest(out / "seals.json"),
        "axes": reports,
        "historical": test,
        "both_diagnostic": all(d["diagnostic_pass"] for d in reports.values()),
        "translation_validated": False,
        "release": False,
        "human_validation": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    summary = score(a.prior, a.out)
    path = a.out / "report.json"
    if a.check and not path.exists():
        raise ValueError("report missing")
    save(path, summary)
    for k, d in summary["axes"].items():
        print(k, d["pairs"]["real"], d["checks"], d["binary"]["real"])


if __name__ == "__main__":
    main()
