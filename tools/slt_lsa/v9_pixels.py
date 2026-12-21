"""Re-track a small panel from MP4 only, using the camera path without sidecars."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from .camera import capture, sequence
from .encode import pack
from .transfer import Temporal, digest
from .v6 import SEEDS
from .v6_score import load
from .v9 import Translator
from .v9_data import save
from .v9_predict import models
from .visual import Vision


def main():
    p = argparse.ArgumentParser()
    for k in ("v8", "root", "weights", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--panel", choices=["focus", "prospect"], required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    vision = Vision(a.weights)
    temp = Temporal(a.weights)
    nets = dict(pair for seed in SEEDS for pair in models(a, seed))
    for seed in SEEDS:
        nets[f"D{seed}"] = Translator(a.out / "open" / f"D{seed}")
    result = []
    for r in load(a.out / a.panel / "audit.json"):
        path = a.root / "rgb" / (r["key"] + ".mp4")
        if digest(path) != r["video"]:
            raise ValueError("wrong video")
        (window,) = capture(path, seconds=None)
        d = sequence(window, vision)
        support = float(d["mask"][:, 17:59].mean())
        good = (
            len(window) >= 12
            and support >= 0.125
            and np.quantile(np.diff(d["times"]), 0.9) < 0.2
        )
        x = pack(d, temp).astype("f2") if good else None
        out = {k: m.infer(x) if good else None for k, m in nets.items()}
        result.append(
            {
                "key": r["key"],
                "video": r["video"],
                "frames": len(window),
                "hands": support,
                "good": bool(good),
                "outputs": out,
            }
        )
        print(r["key"], len(window), round(support, 3), bool(good), flush=True)
    save(a.out / ("pixels_" + a.panel + ".json"), result)


if __name__ == "__main__":
    main()
