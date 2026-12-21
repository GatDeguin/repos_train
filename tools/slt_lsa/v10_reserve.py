"""Exhaust the remaining V9-disjoint TEST keys, accepting all durations.

This is a clip-level reserve within previously examined TEST recordings.
Adjacent segments may share boundary frames. Use for a single evaluation only.
No training function, model prediction or caption-dependent variant is read.
"""

import argparse
import json
import ssl
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from .corpus import catalog, key, sha
from .encode import read
from .transfer import digest
from .v6_base import prepare
from .v6_data import labels, seconds, seen_water
from .v7_folds import grams
from .v8_reserve import position
from .v9_data import inputs, save
from .v9_fetch import REV, one
from .v9_reserve import PROSPECT_SHA, _conflict, _overlap, _past, _tokens

RESERVE_SHA = "a79beb86f7db8224e5bf10089bdcba9ae458c474e738ebf08c21d3f09ac7da2f"
MEDIA_SHA = "b5c9ee2df03cac2c363ad6ef429486f549cb0bf834488900104fd21e31ee5995"


def select(rows, past):
    prior_keys = {key(r) for r in past}
    texts = {
        _tokens(r)
        for r in rows.values()
        if key(r) in prior_keys or r["split"] == "train"
    }
    spans = {g for t in texts for g in grams(t)}
    test = [r for r in rows.values() if r["split"] == "test"]
    remaining = [r for r in test if key(r) not in prior_keys]
    permitted = [
        r
        for r in remaining
        if not seen_water(r)
        and not (r["video_ref"].endswith("04042021") and 259 <= position(r) <= 369)
    ]
    novel = [
        r
        for r in permitted
        if _tokens(r) not in texts
        and not grams(_tokens(r)) & spans
        and not any(_overlap(r, q) for q in past)
    ]
    if any(_conflict(x, y) for x, y in combinations(novel, 2)):
        raise ValueError("overlap within new reserve")
    return sorted(novel, key=key), {
        "test": len(test),
        "outside_history": len(remaining),
        "after_water_and_rebroadcast_filter": len(permitted),
        "after_text_and_interval_filter": len(novel),
        "within_v8_duration_limits": sum(1.2 <= seconds(r) <= 14 for r in novel),
    }


def plan(csv, v8, root):
    rows = catalog(csv)
    receipt = Path(root) / "prospect.json"
    if digest(receipt) != PROSPECT_SHA:
        raise ValueError("V9 prospect receipt")
    index = {key(r): r for r in rows.values()}
    past = _past(rows, Path(v8)) + [
        index[d["key"]] for d in json.loads(receipt.read_bytes())
    ]
    selected, flow = select(rows, past)
    if len(selected) != 39 or sha("".join(map(key, selected)).encode()) != RESERVE_SHA:
        raise ValueError("changed reserve membership")
    return selected, flow, past


def reserve(csv, v8, root):
    return plan(csv, v8, root)[0]


def gap(r, past):
    return min(
        max(float(r["start"]) - float(q["end"]), float(q["start"]) - float(r["end"]))
        for q in past
        if r["video_ref"] == q["video_ref"]
    )


def sources(selected, meta, root, offline):
    if meta["sha"] != REV:
        raise ValueError("expected pinned media metadata")
    files = {m["rfilename"]: m for m in meta["siblings"]}
    occurrences = Counter(
        row["lfs"].get("sha256") or row["lfs"].get("oid")
        for row in files.values()
        if row.get("lfs")
    )
    tls = ssl.create_default_context()
    records = []
    tasks = []
    for r in selected:
        k = key(r)
        d = {"key": k, "episode": sha(r["video_ref"].encode())}
        for kind, folder, ext in [("video", "rgb", ".mp4"), ("pose", "pose", ".pose")]:
            f = files[r[kind + "_file"]]
            h = f["lfs"].get("sha256") or f["lfs"]["oid"]
            if not h or len(h) != 64 or r["revision"] != REV or occurrences[h] != 1:
                raise ValueError("wrong revision or hash")
            d[kind] = h
            tasks.append(
                (
                    root / folder / (k + ext),
                    r[kind + "_url"],
                    tls,
                    h,
                    f["size"],
                    offline,
                )
            )
        records.append(d)
    if sha(json.dumps(records, indent=2).encode()) != MEDIA_SHA:
        raise ValueError("unexpected source hashes")
    return records, tasks


def audit(root, out, selected, records, flow, past, total):
    _, verified = inputs(selected, root, {d["key"]: d for d in records})
    stats = []
    for r, d in zip(selected, verified, strict=True):
        f = read(root / "features" / (d["key"] + ".npz"))
        t = f["times"]
        hands = float(f["mask"][:, 17:59].mean())
        good = len(t) >= 12 and hands >= 0.125 and np.quantile(np.diff(t), 0.9) < 0.2
        stats.append(
            {
                "key": d["key"],
                "episode": d["episode"],
                "seconds": seconds(r),
                "samples": len(t),
                "frames": int(r["n_frames"]),
                "nearest_historical_gap_seconds": round(gap(r, past), 4),
                "hands": hands,
                "camera_eligible": bool(good),
            }
        )
    counts = Counter(d["episode"] for d in stats)
    summary = {
        "revision": REV,
        "key_sha": RESERVE_SHA,
        "media_sha": MEDIA_SHA,
        "bytes": total,
        "unique_lfs_files": 2 * len(records),
        "filters": flow,
        "episodes": dict(counts),
        "seconds": sum(d["seconds"] for d in stats),
        "max_seconds": max(d["seconds"] for d in stats),
        "negative_question": [
            sum(labels(r["text"])[i] for r in selected) for i in range(2)
        ],
        "near_history_0.1s": sum(
            d["nearest_historical_gap_seconds"] < 0.1 for d in stats
        ),
        "camera_eligible": sum(d["camera_eligible"] for d in stats),
    }
    save(out / "reserve_audit.json", {**summary, "measurements": stats})
    save(out / "reserve.json", verified)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    print("reserve.json", digest(out / "reserve.json"), flush=True)


def main():
    p = argparse.ArgumentParser()
    for field in ("csv", "v8", "root", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--jobs", type=int, choices=range(1, 17), default=7)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--fetch", action="store_true")
    mode.add_argument("--offline", action="store_true")
    p.add_argument("--weights", type=Path, help="prepare missing V6 caches")
    a = p.parse_args()
    torch.set_num_threads(2)
    selected, flow, past = plan(a.csv, a.v8, a.root)
    records, tasks = sources(
        selected, json.loads(a.metadata.read_bytes()), a.root, not a.fetch
    )
    for folder in ("rgb", "pose", "features"):
        (a.root / folder).mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.jobs) as pool:
        futures = [pool.submit(one, *task) for task in tasks]
        retries = sum(max(f.result() - 1, 0) for f in futures)
    total = sum(t[4] for t in tasks)
    print(
        "verified", len(tasks), "files", total, "bytes", "retries", retries, flush=True
    )
    if a.weights:
        prepare(a.root, selected, a.weights, 0)
    audit(a.root, a.out, selected, records, flow, past, total)


if __name__ == "__main__":
    main()
