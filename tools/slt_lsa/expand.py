"""Sample by duration and stable hash. Decode poses directly to compact caches."""

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import lsat_pose_bridge
import numpy as np

from .corpus import catalog, cohort, hub, key, sha
from .heldout import panel
from .paircheck import matched
from .reserve import extension, seen_water
from .visual import extract


def selection(rows, training, n):
    keys = {t["key"] for t in training}
    if (
        sha(json.dumps(sorted(keys), separators=(",", ":")).encode())
        != "053792073bb718555818ef500ff85430d47af86c14ace0f1dde1e8aac98e411e"
    ):
        raise ValueError("original 938-clip cohort required")
    episodes = {
        sha(r["video_ref"].encode())
        for r in rows.values()
        if r["split"] == "train" and key(r) in keys
    }
    if episodes != {t["episode"] for t in training} or len(episodes) != 50:
        raise ValueError("bad original episodes")
    skip = keys | {
        key(r)
        for r in cohort(rows)
        + panel(rows)
        + extension(rows)[0]
        + [x for p in matched(rows) for x in p]
    }
    by = defaultdict(list)
    for r in rows.values():
        if key(r) in skip or seen_water(r):
            continue
        if r["split"] == "train" and sha(r["video_ref"].encode()) not in episodes:
            continue
        by[r["split"], r["video_ref"]].append(r)
    extra = []
    dev = []
    test = []
    for split, ep in sorted(by):
        ordered = sorted(
            by[split, ep], key=lambda r: sha(("motion3/" + r["id"]).encode())
        )
        if split == "dev":
            dev += ordered[:12]
        elif split == "test":
            test += ordered[:20]
        else:
            extra += ordered
    short = [r for r in extra if int(r["n_frames"]) / float(r["fps"]) <= 6.5]
    other = [r for r in extra if int(r["n_frames"]) / float(r["fps"]) > 6.5]

    def order(r):
        return sha(("extend3/" + r["id"]).encode())

    train = [
        r
        for pair in zip(sorted(short, key=order), sorted(other, key=order))
        for r in pair
    ][:n]
    if len(train) != n or len(test) != 100 or len(dev) != 85:
        raise ValueError("insufficient rows")
    return {"train": train, "dev": dev, "test": test}


def retrieve(root, r):
    dest = root / r["split"] / (key(r) + ".npz")
    if dest.exists():
        return 0
    raw = hub.get(r["pose_url"])
    hub.check_data(r, "pose", raw)
    d = lsat_pose_bridge.decode(raw)
    if len(d["xy"]) != int(r["n_frames"]) or abs(float(r["fps"]) - d["fps"]) > 0.01:
        raise ValueError("source clock")
    z = extract(d)
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            pos=z["pos"].astype("f2"),
            mask=z["mask"],
            body=z["body"].astype("f2"),
            pose_sha=sha(raw),
            key=key(r),
        )
    tmp.replace(dest)
    return len(raw)


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "training", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--add", type=int, default=1536)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    s = selection(catalog(a.csv), json.loads(a.training.read_bytes()), a.add)
    for split, seq in s.items():
        (a.root / split).mkdir(parents=True, exist_ok=True)
        print(
            split,
            len(seq),
            len({r["video_ref"] for r in seq}),
            sha("".join(key(r) for r in seq).encode()),
            flush=True,
        )
    seq = s["test"] + s["dev"] + s["train"]
    total = 0
    errors = 0
    start = time.monotonic()
    with ThreadPoolExecutor(a.jobs) as pool:
        jobs = {pool.submit(retrieve, a.root, r): r for r in seq}
        for i, f in enumerate(as_completed(jobs), 1):
            try:
                total += f.result()
            except (OSError, TimeoutError, ValueError, RuntimeError) as exc:
                print("failed", key(jobs[f]), str(exc)[:100], flush=True)
                errors += 1
            if i % 25 == 0 or i == len(seq):
                print(i, total, errors, round(time.monotonic() - start, 1), flush=True)
    if errors:
        raise RuntimeError("Incomplete cache. Rerun this command to retry.")


if __name__ == "__main__":
    main()
