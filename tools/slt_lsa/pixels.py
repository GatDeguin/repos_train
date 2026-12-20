"""Re-extract each historical contrast directly from video, without dataset landmarks."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .camera import capture, sequence
from .corpus import catalog, key
from .encode import pack, read
from .evaluate import acts, audit, run
from .heldout import panel
from .model import Predictor
from .train import write
from .transfer import Temporal, digest
from .visual import Vision


def extract(src, cache, weights):
    cv2.setNumThreads(1)
    v = Vision(weights)
    t = Temporal(weights)
    cache.mkdir(exist_ok=True, parents=True)
    for k, p in src.items():
        dest = cache / (k + ".npz")
        h = digest(p)
        if dest.exists() and read(dest)["video_sha"].item() == h:
            continue
        batches = list(capture(p, seconds=None))
        if len(batches) != 1:
            raise ValueError("expected one complete clip")
        d = sequence(batches[0], v)
        x = pack(d, t)
        np.savez(dest, x=x, video_sha=h, hands=d["mask"][:, 17:59].mean())
        print("encoded", k, len(x), flush=True)


def main():
    p = argparse.ArgumentParser()
    for k in ["csv", "root", "weights", "cache", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("models", nargs="+", type=Path)
    a = p.parse_args()
    selected = {key(r): r for r in panel(catalog(a.csv)) if len(acts(r["text"])) == 1}
    extract({k: a.root / "rgb" / (k + ".mp4") for k in selected}, a.cache, a.weights)
    arrays = {k: read(a.cache / (k + ".npz")) for k in selected}
    for model in a.models:
        train = json.loads((model / "training.json").read_text())
        check = audit(list(selected.values()), a.root, train, "test")
        for row in check:
            d = arrays[row["key"]]
            if row["video"] != d["video_sha"].item():
                raise ValueError("unexpected raw video")
            row["pixel_hand_support"] = float(d["hands"])
        out = a.out / model.name / "pixels"
        run(
            Predictor(model),
            out,
            selected,
            {k: d["x"] for k, d in arrays.items()},
            None,
        )
        write(out / "audit.json", check)


if __name__ == "__main__":
    main()
