"""Extend the training episodes with their remaining aligned poses, keeping the historical reserve."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .corpus import catalog, key, sha
from .expand import retrieve
from .reserve import extension


def remaining(rows, train):
    known = {r["key"] for r in train}
    eps = {t["episode"] for t in train}
    skip = {key(r) for r in extension(rows)[1]}
    pool = {
        key(r): r for r in rows.values() if r["split"] == "train" and key(r) not in skip
    }
    if (
        len(known) != len(train)
        or len(train) != 2474
        or not known <= pool.keys()
        or len(pool) != 6744
        or {sha(r["video_ref"].encode()) for r in pool.values()} != eps
        or len(eps) != 50
    ):
        raise ValueError("unexpected train set")
    return sorted(
        (r for k, r in pool.items() if k not in known),
        key=lambda r: sha(("units5/" + r["id"]).encode()),
    )


def main():
    p = argparse.ArgumentParser()
    for k in ["csv", "manifest", "root"]:
        p.add_argument(k, type=Path)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--limit", type=int, default=4270)
    a = p.parse_args()
    rows = remaining(catalog(a.csv), json.loads(a.manifest.read_bytes()))[: a.limit]
    (a.root / "train").mkdir(exist_ok=True, parents=True)
    print(len(rows), sha("".join(map(key, rows)).encode()), flush=True)
    total = errors = 0
    start = time.monotonic()
    with ThreadPoolExecutor(a.jobs) as executor:
        work = {executor.submit(retrieve, a.root, r): r for r in rows}
        for n, f in enumerate(as_completed(work), 1):
            try:
                total += f.result()
            except (ValueError, RuntimeError, OSError) as e:
                print("Failed", key(work[f]), str(e)[:80], flush=True)
                errors += 1
            if n % 50 == 0 or n == len(rows):
                print(n, total, errors, round(time.monotonic() - start, 1), flush=True)
    if errors:
        raise RuntimeError("incomplete cache")


if __name__ == "__main__":
    main()
