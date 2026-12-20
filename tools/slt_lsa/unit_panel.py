"""New video panel with duration-matched contrasts in each episode."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .corpus import catalog, key, sha
from .enrich import prepare
from .expand import selection
from .heldout import panel
from .paircheck import matched
from .reserve import extension, seen_water
from .temporal_panel import heldout


def fresh(rows, base):
    skip = {
        key(r)
        for r in panel(rows)
        + extension(rows)[0]
        + [r for p in matched(rows) for r in p]
        + selection(rows, base, 1536)["test"]
        + heldout(rows, base)
    }
    pool = defaultdict(list)
    for r in rows.values():
        if r["split"] == "test" and key(r) not in skip and not seen_water(r):
            pool[r["video_ref"]].append(r)
    result = []
    for ep, values in sorted(pool.items()):
        n = {321: 74, 60: 32, 12: 8, 6: 4, 2: 2}[len(values)]
        sub = sorted(values, key=lambda r: sha(("units5/" + r["id"]).encode()))[:n]
        result += sorted(
            sub, key=lambda r: (int(r["n_frames"]) / float(r["fps"]), key(r))
        )
    if len(result) != len({key(r) for r in result}) or len(result) != 120:
        raise ValueError("incomplete panel")
    return result


def main():
    p = argparse.ArgumentParser()
    for k in ["csv", "base", "root", "weights"]:
        p.add_argument(k, type=Path)
    p.add_argument("--jobs", type=int, default=5)
    a = p.parse_args()
    rows = fresh(catalog(a.csv), json.loads(a.base.read_bytes()))
    print(len(rows), sha("".join(map(key, rows)).encode()), flush=True)
    prepare(a.root, a.weights, rows, a.jobs)


if __name__ == "__main__":
    main()
