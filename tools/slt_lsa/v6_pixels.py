"""Second path: re-track MP4 pixels without any corpus .pose, as for webcam."""

import argparse
import functools
import gc
import operator
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .camera import capture, glr_sequence, sequence
from .corpus import key, sha
from .encode import pack, read
from .train import write
from .transfer import Temporal, digest
from .v6 import SEEDS, assemble
from .v6_data import labels
from .v6_gnm import GLR
from .v6_inputs import plan
from .v6_predict import predict
from .visual import Vision


def subset(groups):
    out = []
    for group in ("dev", "test"):
        rows = groups[group]
        pairs = [rows[i : i + 2] for i in range(0, len(rows), 2)]
        for kind in [0, 1]:
            candidates = [p for p in pairs if any(labels(r["text"])[kind] for r in p)]
            selected = sorted(
                candidates, key=lambda p: sha(("pixels6/" + key(p[0])).encode())
            )[:2]
            out += functools.reduce(operator.iadd, selected, [])
    return out


def main():
    p = argparse.ArgumentParser()
    for k in ["csv", "prior", "root", "weights", "glr", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--wait", type=int, default=0)
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="cache MP4 inputs without loading translators or writing predictions",
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    clips = subset(plan(a.csv, a.root, a.prior))
    dest = a.root / "pixels"
    dest.mkdir(exist_ok=True)
    tracker = GLR(a.glr)
    vision = Vision(a.weights)
    temp = Temporal(a.weights)
    audit = []
    items = []
    for r in clips:
        k = key(r)
        file = dest / (k + ".npz")
        video = a.root / "rgb" / (k + ".mp4")
        deadline = time.monotonic() + a.wait
        while not video.exists() and time.monotonic() < deadline:
            time.sleep(1)
        if not file.exists():
            (window,) = list(capture(video, seconds=None, glr=tracker))
            raw, box = glr_sequence(window)
            d = sequence(window, vision)
            x = pack(d, temp).astype("f2")
            with file.with_suffix(".part").open("wb") as f:
                np.savez(
                    f,
                    x=x,
                    raw=raw,
                    box=box,
                    hands=d["mask"][:, 17:59].mean(),
                    video=digest(video),
                    dt=np.quantile(np.diff(d["times"]), 0.9),
                )
            file.with_suffix(".part").replace(file)
        v = read(file)
        if v["video"].item() != digest(video):
            raise ValueError("video mismatch")
        n = len(v["x"])
        observed = int((v["box"][:, 2] > 0).sum())
        items.append(assemble(v["x"], v["raw"], v["box"]))
        audit.append(
            {
                "key": k,
                "episode": sha(r["video_ref"].encode()),
                "video": digest(video),
                "packed": digest(file),
                "frames": n,
                "samples": len(v["box"]),
                "observed": observed,
                "seconds": int(r["n_frames"]) / float(r["fps"]),
                "hands": float(v["hands"]),
                "supported": bool(n >= 12 and v["hands"] >= 0.125 and v["dt"] < 0.2),
            }
        )
        print(k, n, observed, flush=True)
    del temp, tracker, vision
    gc.collect()
    if a.prepare_only:
        return
    write(a.out / "pixel_ids.json", [key(r) for r in clips])
    deadline = time.monotonic() + a.wait
    while (
        not (a.out / f"C{SEEDS[-1]}" / "model.json").exists()
        and time.monotonic() < deadline
    ):
        time.sleep(1)
    predict(a.out, a.prior, items, audit, "pixels")


if __name__ == "__main__":
    main()
