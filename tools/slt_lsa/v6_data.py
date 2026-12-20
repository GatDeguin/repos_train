"""Fixed LSA-T comparison pairs for the V6 experiments."""

import argparse
import functools
import json
import operator
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .corpus import catalog, cohort, fetch, key, sha
from .expand import selection
from .heldout import panel
from .paircheck import matched
from .reserve import extension, seen_water
from .temporal_panel import heldout, replication
from .unit_panel import fresh

NEG = frozenset(
    ["no", "nunca", "tampoco", "jamás", "ningún", "ninguna", "nadie", "sin"]
)


def labels(text):
    return [
        int(bool(NEG.intersection(re.findall(r"\w+", text.lower())))),
        int(bool(re.search("[¿?]", text))),
    ]


def seconds(r):
    return int(r["n_frames"]) / float(r["fps"])


def historical(rows, base):
    s = selection(rows, base, 1536)
    return {
        key(r)
        for r in panel(rows)
        + extension(rows)[0]
        + [r for p in matched(rows) for r in p]
        + s["test"]
        + heldout(rows, base)
        + fresh(rows, base)
        + cohort(rows)
        + s["dev"]
        + replication(rows, base)
        if r["split"] != "train"
    }


def build(rows, prior):
    base = json.loads((prior / "fusion/training.json").read_bytes())
    train = {
        t["key"] for t in json.loads((prior / "units5/training.json").read_bytes())
    }
    excluded = historical(rows, base)
    groups = {}
    for s, limit, n in [("train", 6.5, 90), ("dev", 9, 24), ("test", 14, 999)]:
        pool = [
            r
            for r in rows.values()
            if r["split"] == s
            and (
                key(r) in train
                if s == "train"
                else key(r) not in excluded and not seen_water(r)
            )
            and 1.2 <= seconds(r) <= limit
            and len(r["text"].split()) >= 2
        ]
        controls = {key(r): r for r in pool if labels(r["text"]) == [0, 0]}
        positives = []
        for i in [0, 1]:
            wanted = [1 - i, i]
            candidates = [r for r in pool if labels(r["text"]) == wanted]
            positives += sorted(
                candidates, key=lambda r: sha(("v6grp/" + r["id"]).encode())
            )[:n]
        out = []
        for a in sorted(positives, key=lambda r: sha(("v6pair/" + r["id"]).encode())):
            cand = [r for r in controls.values() if r["video_ref"] == a["video_ref"]]
            if not cand:
                continue
            b = min(cand, key=lambda r: (abs(seconds(a) - seconds(r)), key(r)))
            del controls[key(b)]
            out += sorted([a, b], key=lambda r: sha(("v6side/" + r["id"]).encode()))
        groups[s] = out
    flat = functools.reduce(operator.iadd, groups.values(), [])
    if len(flat) != len(set(map(key, flat))) or any(key(r) in excluded for r in flat):
        raise ValueError("overlap")
    return groups


def run():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("prior", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    groups = build(catalog(a.csv), a.prior)
    for f in ["pose", "rgb", "features"]:
        (a.root / f).mkdir(parents=True, exist_ok=True)
    for name, rs in groups.items():
        print(
            name,
            len(rs),
            len({r["video_ref"] for r in rs}),
            [sum(labels(r["text"])[i] for r in rs) for i in [0, 1]],
            round(sum(map(seconds, rs))),
            sha("".join(map(key, rs)).encode()),
            flush=True,
        )
    plan = {s: [r["id"] for r in rs] for s, rs in groups.items()}
    (a.root / "plan.json").write_text(json.dumps(plan, indent=2))
    if a.fetch:
        queue = [
            (a.root, r, k)
            for rs in groups.values()
            for r in rs
            for k in ("pose", "video")
        ]
        with ThreadPoolExecutor(a.jobs) as pool:
            if False in list(pool.map(fetch, queue)):
                raise RuntimeError("retry missing files")


if __name__ == "__main__":
    run()
