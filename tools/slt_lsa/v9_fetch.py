"""Recover unique historical media and natural training contrasts by GloSL LFS hash."""

import argparse
import json
import ssl
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from pathlib import Path

from .corpus import catalog, key, save, sha

REV = "2d50746aac2d6640a5d955e26264424b93401a28"
MEDIA_SHA = "0412b344ce27175a6e15a2bc49004a6f2850b750998a00a5ae016578c0eb5a0e"
EXTRAS = (
    "09052021_85",
    "09052021_86",
    "16052021_407",
    "16052021_408",
    "17012021_228",
    "17012021_257",
    "10012021_178",
    "10012021_181",
    "10012021_186",
    "10012021_208",
)
COUNTS = {
    "train": 360,
    "dev": 96,
    "test": 104,
    "fresh_dev": 186,
    "fresh_test": 28,
    "unseen": 64,
}


def plan(csv, v8):
    by_key = {key(r): r for r in catalog(csv).values()}
    records = {}
    panels = {"extras": []}
    for group, n in COUNTS.items():
        path = (
            v8 / "run7" / "training.json"
            if group == "train"
            else v8 / "run8" / group / "audit.json"
        )
        entries = json.loads(path.read_bytes())
        if len(entries) != n:
            raise ValueError("panel size")
        panels[group] = []
        split = "test" if group == "unseen" else group.removeprefix("fresh_")
        for d in entries:
            k = d["key"]
            r = by_key[k]
            if (
                k in records
                or r["split"] != split
                or sha(r["video_ref"].encode()) != d["episode"]
            ):
                raise ValueError("panel drift")
            records[k] = d
            panels[group].append(r["id"])
    order = []
    for suffix in EXTRAS:
        (r,) = [r for r in by_key.values() if r["id"].endswith(suffix)]
        if r["split"] != "train":
            raise ValueError("non-training contrast")
        if key(r) not in records:
            panels["extras"].append(r["id"])
        order.append(key(r))
    if len(panels["extras"]) != 8:
        raise ValueError("changed overlap")
    order.extend(
        key({"id": name})
        for g in ("train", "test", "unseen", "dev", "fresh_test", "fresh_dev")
        for name in panels[g]
    )
    return panels, records, [by_key[k] for k in dict.fromkeys(order)]


def read(url, tls, size):
    if not url.startswith("https://"):
        raise ValueError("unexpected scheme")
    req = urllib.request.Request(
        url, headers={"User-Agent": "repos_train/1.0 (research data access)"}
    )
    with urllib.request.urlopen(req, timeout=60, context=tls) as response:
        if (
            not response.geturl().startswith("https://")
            or int(response.headers.get("Content-Length") or 0) > size
        ):
            raise ValueError("unexpected response")
        return response.read(size + 1)


def one(path, url, tls, digest, size, offline):
    if path.exists():
        if sha(path.read_bytes()) != digest:
            raise ValueError("existing media mismatch")
        return 0
    if offline:
        raise FileNotFoundError(path)
    for attempt in range(5):
        try:
            raw = read(url, tls, size)
            if len(raw) != size or sha(raw) != digest:
                raise ValueError("media mismatch")
            save(path, raw)
            return attempt + 1
        except (HTTPException, OSError, ValueError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "v8", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--jobs", type=int, default=12, choices=range(1, 17))
    p.add_argument("--metadata", type=Path)
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    for folder in ("rgb", "pose", "features"):
        (a.root / folder).mkdir(exist_ok=True, parents=True)
    panels, records, rows = plan(a.csv, a.v8)
    planfile = a.root / "plan.json"
    if planfile.exists() and json.loads(planfile.read_bytes()) != panels:
        raise ValueError("different media plan")
    save(planfile, json.dumps(panels, indent=2).encode())
    tls = ssl.create_default_context()
    if a.offline and not a.metadata:
        p.error("provide --metadata for offline verification")
    meta = json.loads(
        a.metadata.read_bytes()
        if a.metadata
        else read(
            "https://huggingface.co/api/datasets/pedroodb/glosl-lsat/revision/"
            + REV
            + "?blobs=true",
            tls,
            32000000,
        )
    )
    if meta["sha"] != REV:
        raise ValueError("changed revision")
    files = {r["rfilename"]: r for r in meta["siblings"]}
    jobs = []
    evidence = []
    for r in rows:
        k = key(r)
        d = {"key": k, "episode": sha(r["video_ref"].encode())}
        for kind, folder, ext in (("pose", "pose", ".pose"), ("video", "rgb", ".mp4")):
            f = files[r[kind + "_file"]]
            h = f["lfs"].get("sha256") or f["lfs"]["oid"]
            if (
                len(h) != 64
                or (k in records and records[k][kind] != h)
                or r["revision"] != REV
            ):
                raise ValueError("different source hash")
            d[kind] = h
            jobs.append(
                (
                    a.root / folder / (k + ext),
                    r[kind + "_url"],
                    tls,
                    h,
                    f["size"],
                    a.offline,
                )
            )
        evidence.append(d)
    receipt = json.dumps(evidence, indent=2).encode()
    if sha(receipt) != MEDIA_SHA:
        raise ValueError("panel ordering or source media changed")
    print("jobs", len(jobs), "bytes", sum(j[4] for j in jobs), flush=True)
    start = time.monotonic()
    failures = []
    retries = 0
    with ThreadPoolExecutor(a.jobs) as pool:
        tasks = {pool.submit(one, *j): j[0] for j in jobs}
        for i, t in enumerate(as_completed(tasks), 1):
            try:
                retries += max(0, t.result() - 1)
            except (HTTPException, OSError, ValueError) as e:
                failures.append(tasks[t].name)
                print("failed", failures[-1], type(e).__name__, flush=True)
            if i % 50 == 0 or i == len(jobs):
                print(
                    i,
                    "retries",
                    retries,
                    "failed",
                    len(failures),
                    "seconds",
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
    if failures:
        raise RuntimeError("missing files, resume with same arguments")
    save(a.root / "media.json", receipt)


if __name__ == "__main__":
    main()
