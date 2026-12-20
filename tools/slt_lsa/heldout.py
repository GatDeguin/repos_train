"""Separate, explicitly requested TEST panel. Cannot be passed to fit."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .corpus import catalog, fetch, focus, key
from .encode import pack, read
from .prepare import one
from .transfer import Temporal, digest
from .visual import Vision


def panel(rows):
    test = [r for r in rows.values() if r["split"] == "test"]
    targeted = [r for r in test if focus(r)]
    other = sorted([r for r in test if not focus(r)], key=key)[:48]
    return targeted + other


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    acquire(panel(catalog(a.csv)), a.root, a.weights, a.device, a.jobs)


def acquire(selected, root, weights, device, jobs):
    cv2.setNumThreads(1)
    for sub in ["pose", "rgb", "features", "packed"]:
        (root / sub).mkdir(exist_ok=True, parents=True)
    if {q.stem for q in (root / "pose").glob("*.pose")} - {key(r) for r in selected}:
        raise ValueError("separate test folder required")

    def pair(r):
        for kind in ["pose", "video"]:
            if fetch((root, r, kind)) is False:
                raise RuntimeError("incomplete test input")
        return r

    model = Vision(weights, device)
    temp = Temporal(weights, device)
    with ThreadPoolExecutor(jobs) as workers:
        for r in workers.map(pair, selected):
            k = key(r)
            one(root, r, model)
            path = root / "features" / (k + ".npz")
            d = read(path)
            if not d["video_sha"].item():
                raise ValueError("missing rgb")
            x = pack(d, temp)
            np.savez(root / "packed" / path.name, x=x.astype("f2"), source=digest(path))
            print("encoded", k, len(x), flush=True)


if __name__ == "__main__":
    main()
