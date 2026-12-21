"""Compare sealed single-signer experiments. Historical scores never enter V14 fitting."""

import argparse
from pathlib import Path

import numpy as np

from .transfer import digest
from .v9_data import save
from .v13_data import AXES, verified_json
from .v13_score import CONTROLS, binary, boot, both, rank, win
from .v14_data import CAT, RULE, read, table

PREVIOUS = "ddfa3e2744e03908d960719ec7b40bd6d5fc7ed71f98cd494efaa59d16e5480c"


def join(prior, out):
    seal = read(out / "seal.json")
    data = verified_json(out / "data.json", seal["data"])
    if seal["release"] is not False or data["protocol"] != digest(RULE):
        raise ValueError("protocol drift")
    old = verified_json(prior / "r13/seals.json", PREVIOUS)
    clips = data["clips"]
    covered = set()
    for fold in range(5):
        name = f"fold-{fold}/pred.json"
        spec = f"fold-{fold}/model.json"
        card = verified_json(out / spec, seal["outputs"][spec])
        p = verified_json(out / name, seal["outputs"][name])
        v13 = verified_json(prior / "r13" / name, old[name])
        lookup = {
            key: row
            for key, row in zip(v13["keys"], v13["scores"]["real"], strict=True)
        }
        idx = [i for i, x in enumerate(clips) if x["fold"] == fold]
        if card["eval"] != idx or p["keys"] != [clips[i]["key"] for i in idx]:
            raise ValueError("different held group")
        for j, i in enumerate(idx):
            r = clips[i]
            sc = {k: a[j] for k, a in p["scores"].items()}
            sc["v13"] = (np.array(lookup[r["key"]]) - v13["cut"]).tolist()
            if not np.isfinite(list(sc.values())).all() or any(
                len(a) != 2 for a in sc.values()
            ):
                raise ValueError("bad scores")
            r["scores"] = sc
            covered.add(i)
    if covered != set(range(len(clips))):
        raise ValueError("unscored clips")
    return data


def bin_boot(y, p, b, groups):
    """Resample paired predictions by recording component, never by frame."""
    ok = y >= 0
    y, p, b, g = y[ok], p[ok], b[ok], groups[ok]
    units, inv = np.unique(g, return_inverse=True)
    draw = np.random.default_rng(13000).integers(0, len(units), (5000, len(units)))
    rate = []
    for cls in (0, 1):
        sel = y == cls
        weight = (p == cls).astype(float) - (b == cls).astype(float)
        a = np.bincount(inv, weights=weight * sel)
        n = np.bincount(inv, weights=sel)
        den = n[draw].sum(1)
        rate.append(a[draw].sum(1) / np.where(den > 0, den, np.nan))
    delta = (rate[0] + rate[1]) / 2
    good = delta[np.isfinite(delta)]
    return {
        "replicates": len(good),
        "interval": np.quantile(good, [0.025, 0.975]).tolist() if len(good) else None,
    }


def evaluate(data):
    clips = data["clips"]
    raw = {k: np.array([r["scores"][k] for r in clips]) for k in clips[0]["scores"]}
    y = np.array([r["y"] for r in clips])
    fold = np.array([r["fold"] for r in clips])
    group = np.array([r["group"] for r in clips])
    axes = {}
    for j, name in enumerate(AXES):
        pairs = np.array(data["pairs"][name], dtype=int).reshape(-1, 2)
        pos, neg = pairs.T
        if len(set(pairs.ravel())) != pairs.size or not (
            np.all(y[pos, j] == 1)
            and np.all(y[neg, j] == 0)
            and np.array_equal(y[pos, 1 - j], y[neg, 1 - j])
            and np.all(y[pos, 1 - j] >= 0)
            and np.array_equal(group[pos], group[neg])
            and np.array_equal(fold[pos], fold[neg])
        ):
            raise ValueError("pair leakage")
        if not len(pairs):
            raise ValueError("no pairs to score")
        z = {k: v[:, j] for k, v in raw.items()}
        pred = {k: v > 0 for k, v in z.items()}
        w = {k: win(v, pairs) for k, v in z.items()}
        metric = {
            k: {
                "binary": binary(y[:, j], pred[k]),
                "pair": both(pred[k], pairs),
                "rank": rank(w[k]),
            }
            for k in z
        }
        byfold = {}
        for f in range(5):
            subset = fold == f
            mask = fold[pos] == f
            byfold[str(f)] = {
                k: {
                    "binary": binary(y[subset, j], pred[k][subset]),
                    "pair": both(pred[k], pairs[mask]),
                    "rank": rank(w[k][mask]),
                }
                for k in ("v13", "refit", "v14")
            }
        u = boot(
            group[pos],
            {"v14": w["v14"], **{k: w["v14"] - w[k] for k in w if k != "v14"}},
        )
        ba = {
            k: bin_boot(y[:, j], pred["v14"], pred[k], group) for k in ("v13", "refit")
        }
        groups = len(np.unique(group[pos]))
        new, old = (metric[k]["binary"] for k in ("v14", "v13"))
        gates = {
            "support": len(pairs) >= 100 and groups >= 10,
            "rank": w["v14"].mean() >= 0.60,
            "advantage": min(u[k]["estimate"] for k in CONTROLS) >= 0.05,
            "positive": min(u[k]["interval"][0] for k in CONTROLS) > 0.0,
            "robust": groups > 1 and u["v14"]["min_leave_one"] > 0.50,
            "blank": w["blank"].mean() == 0.50,
            "balanced": new["ba"] - old["ba"] >= 0.02,
            "sensitive": new["sensitivity"] >= old["sensitivity"],
            "false_positives": new["fp"] <= old["fp"],
            "both": metric["v14"]["pair"]["both"] > metric["v13"]["pair"]["both"],
        }
        axes[name] = {
            "groups": groups,
            "metrics": metric,
            "by_fold": byfold,
            "rank_boot": u,
            "delta_ba": ba,
            "gates": {k: bool(v) for k, v in gates.items()},
        }
    return {
        "axes": axes,
        "passes_diagnostic": all(all(a["gates"].values()) for a in axes.values()),
        "translation": None,
        "release": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("prior", "out", "catalog", "report"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    data = join(a.prior, a.out)
    audit = evaluate(data)
    save(a.out / "metrics.json", audit)
    rows = table(a.catalog, CAT)
    for r in data["clips"]:
        r["text"] = rows[r["key"]]["text"]
    save(a.report, {**data, **audit})
    print("diagnostic", audit["passes_diagnostic"], "release", audit["release"])


if __name__ == "__main__":
    main()
