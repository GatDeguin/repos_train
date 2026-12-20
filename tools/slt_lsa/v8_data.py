"""TRAIN-only acquisition and validation of V5 pose trajectories for V8.

Use the fixed V5 byte digests, decode compact poses without decoding video,
and commit complete ordered blocks atomically. No caption is used for selection.
"""

import argparse
import json
import ssl
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from pathlib import Path

import lsat_pose_bridge
import numpy as np

from .corpus import catalog, hub, key, sha
from .visual import extract, indices

MANIFEST = "7922b07026e02c4c612320df54606b8c46c19ad4a00cfc9dd8cc6bcf86486018"
BLOCK = 500
LIMIT = 32 * 1024 * 1024


def jobs(csv, training):
    b = training.read_bytes()
    if sha(b) != MANIFEST:
        raise ValueError("expected the V5 manifest")
    samples = sorted(json.loads(b), key=lambda row: row["key"])
    rows = {key(r): r for r in catalog(csv).values() if r["split"] == "train"}
    keys = [s["key"] for s in samples]
    if len(samples) != 6744 or len(set(keys)) != 6744 or keys != sorted(keys):
        raise ValueError("invalid order")
    out = []
    for s in samples:
        r = rows[s["key"]]
        if s["episode"] != sha(r["video_ref"].encode()) or len(s["pose"]) != 64:
            raise ValueError("mismatched V5 recording")
        out.append((r, s["pose"]))
    return out


def compact(raw, r, h):
    if r["split"] != "train" or sha(raw) != h:
        raise ValueError("unverified training input")
    hub.check_data(r, "pose", raw)
    d = lsat_pose_bridge.decode(raw)
    if len(d["xy"]) != int(r["n_frames"]) or abs(d["fps"] - float(r["fps"])) > 0.01:
        raise ValueError("clock mismatch")
    z = extract(d)
    n = len(z["pos"])
    # Equivalent to encode.pack(z, None)[:,:508] for a pose-only stream.
    x = np.zeros((n, 508), np.float16)
    x[:, :202] = z["pos"].reshape(n, -1)
    x[:, 202:404] = 2 * z["motion"].reshape(n, -1)
    x[:, 404:505] = z["mask"]
    return x, d["fps"]


def fetch(url, tls):
    if not url.startswith("https://"):
        raise ValueError("expected HTTPS")
    request = urllib.request.Request(
        url, headers={"User-Agent": "repos_train/1.0 (research data access)"}
    )
    with urllib.request.urlopen(request, timeout=45, context=tls) as response:
        if (
            not response.geturl().startswith("https://")
            or int(response.headers.get("Content-Length") or 0) > LIMIT
        ):
            raise ValueError("unexpected source")
        raw = response.read(LIMIT + 1)
        if not raw or len(raw) > LIMIT:
            raise ValueError("unexpected file size")
        return raw


def verified(path, r, h):
    with np.load(path, allow_pickle=False) as a:
        x = a["x"]
        fps = float(a["fps"])
        n = int(a["frames"])
        if (
            r["split"] != "train"
            or key(r) != a["key"].item()
            or h != a["pose_sha"].item()
            or n != int(r["n_frames"])
            or abs(float(r["fps"]) - fps) > 0.01
            or x.shape != (len(indices(n, fps)), 508)
            or x.dtype != np.float16
            or not np.isfinite(x).all()
            or x[:, 505:].any()
            or sha(x.tobytes()) != a["x_sha"].item()
        ):
            raise ValueError("compact TRAIN input failed integrity check")
        return x


def acquire(args, job, tls, decode_limit):
    r, h = job
    k = key(r)
    dest = args.root / "train" / (k + ".npz")
    source = "cache"
    size, retries = 0, 0
    if not dest.exists():
        file = next(
            (
                base / (k + ".pose")
                for base in args.poses
                if (base / (k + ".pose")).is_file()
            ),
            None,
        )
        if file:
            source = "local"
            raw = file.read_bytes()
        else:
            source = "remote"
            for attempt in range(4):
                try:
                    raw = fetch(r["pose_url"], tls)
                    if sha(raw) != h:
                        raise ValueError("pose byte digest, retry")
                    break
                except (OSError, TimeoutError, HTTPException, ValueError) as e:
                    if attempt == 3:
                        raise
                    retries += 1
                    print("retry", k, retries, type(e).__name__, flush=True)
                    time.sleep(1 + attempt * 2)
        size = len(raw)
        with decode_limit:
            x, fps = compact(raw, r, h)
            del raw
            tmp = dest.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez_compressed(
                    f,
                    x=x,
                    key=k,
                    pose_sha=h,
                    x_sha=sha(x.tobytes()),
                    fps=fps,
                    frames=int(r["n_frames"]),
                )
            tmp.replace(dest)
    x = verified(dest, r, h)
    return (
        {
            "key": k,
            "episode": sha(r["video_ref"].encode()),
            "pose": h,
            "x_sha": sha(x.tobytes()),
            "samples": len(x),
            "frames": int(r["n_frames"]),
        },
        source,
        size,
        retries,
    )


def save(path, records):
    t = path.with_suffix(".part")
    t.write_text(json.dumps(records, indent=2) + "\n")
    t.replace(path)


def main():
    p = argparse.ArgumentParser()
    for name in ("csv", "training", "root"):
        p.add_argument(name, type=Path)
    p.add_argument("--poses", type=Path, action="append", default=[])
    p.add_argument("--jobs", type=int, default=16)
    a = p.parse_args()
    tasks = jobs(a.csv, a.training)
    (a.root / "train").mkdir(parents=True, exist_ok=True)
    tls = ssl.create_default_context()
    limit = threading.BoundedSemaphore(4)
    results = {}
    totals = {"local": 0, "remote": 0, "cache": 0, "retries": 0, "bytes": 0}
    start = time.monotonic()
    with ThreadPoolExecutor(a.jobs) as pool:
        todo = {pool.submit(acquire, a, j, tls, limit): j for j in tasks}
        errors = []
        end = min(BLOCK, len(tasks))
        offset = 0
        ordered = [key(r) for r, _ in tasks]
        for f in as_completed(todo):
            try:
                rec, source, size, retries = f.result()
            except (
                OSError,
                TimeoutError,
                HTTPException,
                ValueError,
                RuntimeError,
            ) as exc:
                errors.append(key(todo[f][0]))
                print("failed", errors[-1], repr(exc)[:140], flush=True)
                continue
            totals[source] += 1
            totals["bytes"] += size
            totals["retries"] += retries
            results[rec["key"]] = rec
            if len(results) % 50 == 0:
                print(
                    "progress",
                    len(results),
                    totals,
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            while offset < end and all(k in results for k in ordered[offset:end]):
                records = [results[k] for k in ordered[:end]]
                save(a.root / f"through-{end:04}.json", records)
                print(
                    "verified",
                    end,
                    totals,
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
                offset = end
                end = min(offset + BLOCK, len(tasks))
        if errors:
            raise RuntimeError(f"{len(errors)} missing TRAIN files, rerun to resume")
    save(a.root / "training.json", records)


if __name__ == "__main__":
    main()
