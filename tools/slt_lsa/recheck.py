"""Post-hoc replication on the first extension. No further model adjustment."""

import argparse
from collections import defaultdict
from pathlib import Path

from .corpus import catalog, key
from .paircheck import controls, evaluate_pairs
from .reserve import extension


def adjacent(items):
    # Use all twelve clips in each episode once. No 10% cutoff on the second panel.
    by = defaultdict(list)
    for r in items:
        by[r["video_ref"]].append(r)
    if any(len(v) != 12 for v in by.values()):
        raise ValueError("episode size")
    return [
        r
        for ep in sorted(by)
        for r in sorted(
            by[ep], key=lambda r: (int(r["n_frames"]) / float(r["fps"]), key(r))
        )
    ]


def main():
    p = argparse.ArgumentParser()
    for name in ("csv", "root", "weights", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("models", type=Path, nargs="+")
    a = p.parse_args()
    rows = adjacent(extension(catalog(a.csv))[0])
    controls(a.root, rows, a.weights)
    for model in a.models:
        evaluate_pairs(model, a.out / model.name / "recheck", a.root, rows)


if __name__ == "__main__":
    main()
