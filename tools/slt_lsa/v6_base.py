"""Recompute the three shared RGB crops and frozen V5 representation."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .corpus import catalog, key
from .encode import pack, read
from .prepare import one
from .transfer import Temporal, digest
from .visual import Vision


def prepare(root, rows, weights, wait):
    cv2.setNumThreads(1)
    vision = Vision(weights)
    temp = Temporal(weights)
    dst = root / "packed"
    dst.mkdir(exist_ok=True)
    start = time.monotonic()
    for j, r in enumerate(rows):
        k = key(r)
        dest = dst / (k + ".npz")
        feat = root / "features" / dest.name
        deadline = time.monotonic() + wait
        video = root / "rgb" / (k + ".mp4")
        pose = root / "pose" / (k + ".pose")
        while not (video.exists() and pose.exists()) and time.monotonic() < deadline:
            time.sleep(1)
        if not (video.is_file() and pose.is_file()):
            raise FileNotFoundError(k)
        one(root, r, vision)
        if dest.exists() and read(dest)["source"].item() == digest(feat):
            continue
        d = read(feat)
        if d["video_sha"].item() != digest(video) or d["pose_sha"].item() != digest(
            pose
        ):
            raise ValueError("changed V5 source")
        x = pack(d, temp)
        tmp = dest.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez(f, x=x.astype("f2"), source=digest(feat))
        tmp.replace(dest)
        print(j + 1, round(time.monotonic() - start, 2), k, len(x), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--wait", type=int, default=0)
    a = p.parse_args()
    rows = catalog(a.csv)
    torch.set_num_threads(2)
    plan = json.loads((a.root / "plan.json").read_bytes())
    prepare(a.root, [rows[k] for seq in plan.values() for k in seq], a.weights, a.wait)


if __name__ == "__main__":
    main()
