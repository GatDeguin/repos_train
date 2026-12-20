"""Post hoc analysis of pose-only and inverted inputs after the frozen benchmark."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .assessment import lexical_f1, preference
from .evidence import difference
from .localization import load
from .train import tokens, write


def contrast(rows, common):
    n = len(rows)
    if (
        not n
        or n % 2
        or any(x["episode"] != rows[i ^ 1]["episode"] for i, x in enumerate(rows))
    ):
        raise ValueError("bad pairing")
    real = []
    swap = []
    by = defaultdict(list)
    shared = Counter()
    hits = []
    for i, r in enumerate(rows):
        ref = r["reference"]
        own = r["hypothesis"]
        other = rows[i ^ 1]["hypothesis"]
        real.append(lexical_f1(ref, own, common))
        swap.append(lexical_f1(ref, other, common))
        by[r["episode"]].append(real[-1] - swap[-1])
        match = Counter(tokens(ref)) & Counter(tokens(own))
        shared.update({w: v for w, v in match.items() if w not in common})
        if real[-1] > 0:
            hits.append(i)
    a, b = np.array(real), np.array(swap)
    grouped = {k: float(np.mean(v)) for k, v in by.items()}
    return {
        "f1": float(a.mean()),
        "exchanged": float(b.mean()),
        "clips_with_hits": len(hits),
        "matched": shared.most_common(20),
        "pairs": preference((a - b).reshape(-1, 2).sum(1)),
        "recordings": difference(grouped, {k: 0 for k in grouped}),
    }


def analyze(folder):
    frozen = load(folder / "summary.json")
    out = {}
    for model in frozen["models"]:
        scored = load(folder / model / "scored.json")
        out[model] = {}
        for mode in ["real", "no_rgb", "reverse", "static"]:
            result = contrast(scored[mode], set(frozen["common"]))
            if (
                abs(result["f1"] - frozen["models"][model]["content"]["means"][mode])
                > 1.0e-9
            ):
                raise ValueError("incorrect base metric")
            out[model][mode] = result
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    a = p.parse_args()
    result = {n: analyze(a.root / n) for n in ["round5", "round5dev"]}
    write(a.root / "ablation.json", result)


if __name__ == "__main__":
    main()
