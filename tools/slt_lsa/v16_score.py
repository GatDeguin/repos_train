"""Evaluate sealed lexical scores and weak polarity and question marks offline."""

import argparse
from pathlib import Path

import numpy as np

from .transfer import digest
from .v9_data import save
from .v13_data import AXES, verified_json
from .v13_score import binary, both, rank
from .v14_data import read
from .v14_score import bin_boot
from .v15_score import credit
from .v15_train import SOURCE
from .v16_infer import get_card
from .v16_model import MODES, terms
from .v16_train import DEV, RULE, STAMP

PREVIOUS = ("v14", "v14d", "v15")
OLD = {
    "train": (
        "r15/pred.json",
        "27d374c6c87684074bd8480edcb9b2077120e15c61cf7599d6bc3903c331370e",
    ),
    "dev": (
        "r15/dev.json",
        "1b8c4674b5dd38e4a50e79a1a10d4f7c991e3ee466120ee3eb3add7f760598ac",
    ),
}
SUPPORT = "cebfabb525c3c7353cf47e9e68836366cccdb0282597ed2208a8132e5ed7d2a1"
PREVAUDIT = "e6c0860b43af4fca311d61b170bafee3f59de189fd2c0d2c960a00571da932f5"
REFS = "129769a09c74bb44b20edafec40550abeb9e40380c0e518b5693fc795c2b2eaa"
CONTROLS = (
    "frame",
    "availability",
    "permuted",
    "shuffle",
    "reverse",
    "static",
    "blank",
    "prior_mean",
    "prior_local",
)


def marker(data, hyp, hist, j):
    rows = data["clips"]
    pairs = np.array(data["pairs"][AXES[j]], int)
    p, n = pairs.T
    y = np.array([r["y"][j] for r in rows])
    other = np.array([r["y"][1 - j] for r in rows])
    groups = np.array([r["group"] for r in rows])
    if not (
        len(np.unique(pairs)) == pairs.size
        and (y[p] == 1).all()
        and (y[n] == 0).all()
        and (other[p] >= 0).all()
        and (other[p] == other[n]).all()
        and (groups[p] == groups[n]).all()
    ):
        raise ValueError("invalid operator pairs")
    z = {m: np.array([item[m]["marks"][j] for item in hyp]) for m in MODES}
    z.update(
        {m: np.array([hist[r["key"]]["scores"][m][j] for r in rows]) for m in PREVIOUS}
    )
    if not all(np.isfinite(v).all() for v in z.values()):
        raise ValueError("nonfinite margin")
    summary = {
        m: {
            "binary": binary(y, v > 0),
            "rank": rank(credit(v[p] - v[n])),
            "pair": both(v > 0, pairs),
        }
        for m, v in z.items()
    }
    c = summary["real"]
    results = {}
    for m in PREVIOUS:
        b = summary[m]
        ci = bin_boot(y, z["real"] > 0, z[m] > 0, groups)["interval"]
        delta = c["binary"]["ba"] - b["binary"]["ba"]
        passes = bool(
            delta >= 0.02
            and ci
            and ci[0] > 0
            and c["binary"]["tp"] >= b["binary"]["tp"]
            and c["binary"]["fp"] <= b["binary"]["fp"]
            and c["pair"]["both"] > b["pair"]["both"]
        )
        results[m] = {"delta": delta, "interval": ci, "pass": passes}
    return summary, {
        "vs": results,
        "pass": all(v["pass"] for v in results.values()),
        "pair_support": len(p) >= 100 and len(set(groups[p])) >= 10,
    }


def compare_groups(v, draws):
    n = len(v)
    return {
        "estimate": float(v.mean()),
        "interval": np.quantile(v[draws].mean(1), [0.025, 0.975]).tolist(),
        "min_leave_one": float((v.sum() - v.max()) / (n - 1)) if n > 1 else None,
    }


def aggregate(events, values):
    if not events:
        raise ValueError("no lexical events")
    groups, ix = np.unique([e["group"] for e in events], return_inverse=True)
    count = np.bincount(ix)
    draws = np.random.default_rng(15503).integers(len(groups), size=(5000, len(groups)))
    matrix = {}
    for mode, vec in values.items():
        a = np.array(vec)
        if (
            a.shape != ix.shape
            or not np.isfinite(a).all()
            or a.min() < 0
            or a.max() > 1
        ):
            raise ValueError("invalid lexical credit")
        matrix[mode] = np.bincount(ix, weights=a) / count
    rates = {m: compare_groups(a, draws) for m, a in matrix.items()}
    delta = {
        m: compare_groups(matrix["real"] - a, draws)
        for m, a in matrix.items()
        if m != "real"
    }
    return {
        "rates": rates,
        "delta": delta,
        "groups": len(groups),
        "events": len(ix),
        "terms": len({e["unit"] for e in events}),
        "clips": len({e["i"] for e in events}),
        "comparisons": sum(len(e["controls"]) for e in events),
    }


def gate(result):
    z = result["rates"]
    a = z["real"]
    return (
        result["groups"] >= 10
        and a["estimate"] >= 0.55
        and a["min_leave_one"] > 0.5
        and min(z[k]["estimate"] for k in ["seed1601", "seed1602"]) > 0.5
        and all(
            result["delta"][m]["estimate"] >= 0.02
            and result["delta"][m]["interval"][0] > 0
            for m in CONTROLS
        )
    )


def dev_events(rows, refs, words):
    if set(refs) != {r["key"] for r in rows}:
        raise ValueError("references")
    labels = [terms(refs[r["key"]]) & set(words) for r in rows]
    events = []
    for i, r in enumerate(rows):
        for w in sorted(labels[i]):
            controls = [
                j
                for j, c in enumerate(rows)
                if c["episode"] == r["episode"]
                and w not in labels[j]
                and max(r["samples"], c["samples"]) * 4
                <= 5 * min(r["samples"], c["samples"])
            ]
            if controls:
                events.append(
                    {"i": i, "unit": w, "controls": controls, "group": r["group"]}
                )
    return events


def lexical(root, rows, hyp, dev):
    if dev:
        events = dev_events(
            rows,
            verified_json(root / "held15/refs.json", REFS),
            hyp[0]["real"]["terms"],
        )
    else:
        events = verified_json(root / "audit15/support15.json", SUPPORT)["alpha4"][
            "events"
        ]
    gains = {m: [] for m in MODES}
    for e in events:
        i, w = e["i"], e["unit"]
        if (
            e["group"] != rows[i]["group"]
            or not e["controls"]
            or i in e["controls"]
            or any(rows[i]["episode"] != rows[j]["episode"] for j in e["controls"])
        ):
            raise ValueError("invalid match")
        for m in MODES:
            score = hyp[i][m]["terms"][w]
            controls = np.array([hyp[k][m]["terms"][w] for k in e["controls"]])
            if not np.isfinite(score) or not np.isfinite(controls).all():
                raise ValueError("nonfinite term")
            gains[m].append(float(credit(score - controls).mean()))
    if not dev:
        baseline = verified_json(root / "lexical15/resultados.json", PREVAUDIT)
        for tag in ("local", "mean"):
            gains["prior_" + tag] = np.asarray(baseline["events"])[
                :, baseline["modes"].index(tag)
            ]
    report = aggregate(events, gains)
    report["pass"] = False if dev else gate(report)
    report["diagnostic_only"] = dev
    return report


def run(root, out, dev):
    panel = "dev" if dev else "train"
    seal = read(out / (panel + "_seal.json"))
    manifest = DEV if dev else SOURCE
    if (
        digest(RULE) != STAMP
        or seal["data"] != manifest
        or seal["protocol"] != STAMP
        or seal["release"]
        or seal["cards"] != [digest(out / f"fold{j}/card.json") for j in range(5)]
    ):
        raise ValueError("broken seal")
    pred = verified_json(out / (panel + ".json"), seal["pred"])
    data = verified_json(
        root / ("held15/data.json" if dev else "r14/data.json"), manifest
    )
    rows = data["clips"]
    train = verified_json(root / "r14/data.json", SOURCE)["clips"]
    vocabs = [set(get_card(out / f"fold{j}", train, j)["vocab"]) for j in range(5)]
    path, stamp = OLD[panel]
    hist = verified_json(root / path, stamp)
    if set(hist) != set(pred) or set(pred) != {r["key"] for r in rows}:
        raise ValueError("key mismatch")
    hyp = [pred[r["key"]] for r in rows]
    common = set.intersection(*vocabs)
    for c, item in zip(rows, hyp, strict=True):
        wanted = common if dev else vocabs[c["fold"]]
        if set(item) != set(MODES) or any(
            len(d["marks"]) != 2 or set(d["terms"]) != wanted for d in item.values()
        ):
            raise ValueError("missing outputs")
    marks = {}
    decision = {}
    for j, name in enumerate(AXES):
        marks[name], decision[name] = marker(data, hyp, hist, j)
    result = {
        "panel": panel,
        "marks": marks,
        "decision": decision,
        "lexical": lexical(root, rows, hyp, dev),
        "seal": digest(out / (panel + "_seal.json")),
        "release": False,
        "human_evaluation": False,
    }
    save(out / (panel + "_metrics.json"), result)
    print(
        panel,
        result["lexical"]["events"],
        result["lexical"]["rates"]["real"],
        result["lexical"]["pass"],
    )
    for name in AXES:
        print(name, marks[name]["real"], decision[name]["pass"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--dev", action="store_true")
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
