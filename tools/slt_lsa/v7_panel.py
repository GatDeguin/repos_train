"""Additional clips for a prospective replication of the V6 / V7 comparison."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .corpus import catalog, key, sha, fetch
from .train import tokens
from .v6_data import build, historical, labels, seconds, seen_water


def fresh(rows, prior, groups):
    used = historical(rows, json.loads((prior / "fusion/training.json").read_bytes()))
    used.update(key(r) for group in groups.values() for r in group)
    # Keep both sides novel relative to all TRAIN captions, including the V5 encoder.
    past = {
        tuple(tokens(r["text"]))
        for r in rows.values()
        if key(r) in used or r["split"] == "train"
    }
    panels = {}
    for split in ("dev", "test"):
        pool = [
            r
            for r in rows.values()
            if r["split"] == split
            and key(r) not in used
            and not seen_water(r)
            and 1.2 <= seconds(r) <= 32
            and len(tokens(r["text"])) >= 2
            and tuple(tokens(r["text"])) not in past
        ]
        controls = {key(r): r for r in pool if labels(r["text"]) == [0, 0]}
        positives = [r for r in pool if any(labels(r["text"]))]
        # Prioritize scarce questions, then shorten the longest duration gaps.
        order = sorted(
            positives, key=lambda r: (-labels(r["text"])[1], -seconds(r), key(r))
        )
        chosen = []
        for a in order:
            cand = [r for r in controls.values() if a["video_ref"] == r["video_ref"]]
            if not cand:
                continue
            b = min(cand, key=lambda r: (abs(seconds(r) - seconds(a)), key(r)))
            del controls[key(b)]
            chosen += sorted([a, b], key=lambda r: sha(("v7side/" + r["id"]).encode()))
        panels["fresh_" + split] = chosen
    return panels


def main():
    p = argparse.ArgumentParser()
    for arg in ("csv", "prior", "root"):
        p.add_argument(arg, type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--jobs", default=6, type=int)
    a = p.parse_args()
    rows = catalog(a.csv)
    panels = fresh(rows, a.prior, build(rows, a.prior))
    for s, rs in panels.items():
        print(
            s,
            len(rs),
            [
                sum(labels(r["text"]) == mark for r in rs)
                for mark in ([1, 0], [0, 1], [1, 1])
            ],
            len(set(r["video_ref"] for r in rs)),
            round(sum(map(seconds, rs))),
            sha("".join(map(key, rs)).encode()),
            flush=True,
        )
    for name in ["pose", "rgb", "features"]:
        (a.root / name).mkdir(parents=True, exist_ok=True)
    path = a.root / "plan.json"
    plan = {s: [r["id"] for r in rs] for s, rs in panels.items()}
    if path.exists() and plan != json.loads(path.read_bytes()):
        raise ValueError("do not overwrite a different panel")
    path.write_text(json.dumps(plan, indent=2))
    if a.fetch:
        queue = [
            (a.root, r, k)
            for rs in panels.values()
            for r in rs
            for k in ("pose", "video")
        ]
        with ThreadPoolExecutor(a.jobs) as pool:
            if False in list(pool.map(fetch, queue)):
                raise RuntimeError("missing inputs")


if __name__ == "__main__":
    main()
