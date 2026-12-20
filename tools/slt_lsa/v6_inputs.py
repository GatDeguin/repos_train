"""Aligned, hash-checked evidence from frozen extractors. Do not pass text to prediction."""

import json
import time

import numpy as np

from .corpus import catalog, key, sha
from .encode import read
from .transfer import digest
from .v6 import assemble
from .v6_data import build
from .v6_gnm import HASHES
from .visual import indices


def plan(csv, root, prior):
    rows = catalog(csv)
    groups = build(rows, prior)
    expected = {s: [r["id"] for r in rs] for s, rs in groups.items()}
    if expected != json.loads((root / "plan.json").read_bytes()):
        raise ValueError("changed plan")
    return groups


def load_one(root, r, wait=0):
    k = key(r)
    name = k + ".npz"
    feature = root / "features" / name
    pack = root / "packed" / name
    dense = root / "glr" / name
    deadline = time.monotonic() + wait
    while not (pack.exists() and dense.exists()) and time.monotonic() < deadline:
        time.sleep(1)
    f = read(feature)
    p = read(pack)
    g = read(dense)
    if (
        p["source"].item() != digest(feature)
        or g["model"].item() != HASHES["model.tflite"]
    ):
        raise ValueError("stale extractors")
    for field in ["pose", "video"]:
        h = g[field].item()
        if f[field + "_sha"].item() != h or len(h) != 64:
            raise ValueError("inconsistent media")
    n = int(r["n_frames"])
    fps = float(r["fps"])
    ix = indices(n, fps)
    if (
        not np.array_equal(ix[::2], g["frames"])
        or not np.allclose(f["times"], ix / fps, atol=0.0001)
        or len(p["x"]) != len(ix)
    ):
        raise ValueError("time mismatch")
    info = {
        "key": k,
        "episode": sha(r["video_ref"].encode()),
        "pose": g["pose"].item(),
        "video": g["video"].item(),
        "source": digest(feature),
        "glr": digest(dense),
        "packed": digest(pack),
        "frames": len(ix),
        "samples": len(g["box"]),
        "observed": int((g["box"][:, 2] > 0).sum()),
        "seconds": n / fps,
    }
    return assemble(p["x"], g["raw"], g["box"]), info


def check_groups(groups, *, prior=False):
    for field in ("pose", "video", "key", "episode"):
        seen = set()
        for i, rows in enumerate(groups):
            entries = [
                r[field]
                for r in rows
                if not (prior and i == 0 and field == "video" and not r[field])
            ]
            vs = set(entries)
            if (
                not vs
                or "" in vs
                or seen & vs
                or (field != "episode" and len(entries) != len(vs))
            ):
                raise ValueError(f"overlap in {field}")
            seen.update(vs)
