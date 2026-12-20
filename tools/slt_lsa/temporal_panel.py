"""Fourth panel. Fixed hashes, contiguous duration ranks within each recording."""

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


def heldout(rows, base):
    previous = (
        panel(rows)
        + extension(rows)[0]
        + [r for p in matched(rows) for r in p]
        + selection(rows, base, 1536)["test"]
    )
    skip = {key(r) for r in previous}
    by = defaultdict(list)
    for r in rows.values():
        if r["split"] == "test" and key(r) not in skip and not seen_water(r):
            by[r["video_ref"]].append(r)
    result = []
    for ep, items in sorted(by.items()):
        n = {353: 32, 86: 26, 34: 22, 22: 16, 6: 4}[len(items)]
        subset = sorted(items, key=lambda r: sha(("local4/" + r["id"]).encode()))[:n]
        result += sorted(
            subset, key=lambda r: (int(r["n_frames"]) / float(r["fps"]), key(r))
        )
    if len(result) != 100 or len({key(r) for r in result}) != 100:
        raise ValueError("incomplete panel")
    return result


def replication(rows, base):
    from .corpus import cohort

    skip = {key(r) for r in cohort(rows) + selection(rows, base, 1536)["dev"]}
    by = defaultdict(list)
    for r in rows.values():
        if (
            r["split"] == "dev"
            and key(r) not in skip
            and not seen_water(r)
            and int(r["n_frames"]) / float(r["fps"]) > 1.2
        ):
            by[r["video_ref"]].append(r)
    result = []
    for ep, items in sorted(by.items()):
        sub = sorted(items, key=lambda r: sha(("replicate4/" + r["id"]).encode()))[:14]
        if len(sub) != 14:
            raise ValueError("insufficient replication cases")
        result += sorted(
            sub, key=lambda r: (int(r["n_frames"]) / float(r["fps"]), key(r))
        )
    if len(result) != 98:
        raise ValueError("unexpected replication size")
    return result


def main():
    p = argparse.ArgumentParser()
    for k in ["csv", "base", "root", "weights"]:
        p.add_argument(k, type=Path)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--replication", action="store_true")
    a = p.parse_args()
    rows = (replication if a.replication else heldout)(
        catalog(a.csv), json.loads(a.base.read_bytes())
    )
    print("panel", len(rows), sha("".join(key(r) for r in rows).encode()), flush=True)
    prepare(a.root, a.weights, rows, a.jobs)


if __name__ == "__main__":
    main()
