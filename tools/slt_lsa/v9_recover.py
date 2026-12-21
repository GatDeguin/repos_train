"""Offline diagnostic for split screens in rejected clips, no target text or identity.

Never return a production subtitle. A higher hand coverage does not identify
the intended signer. Keep both observations and the unmodified baseline.
"""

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
    a = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    vision = Vision(a.weights)
    temp = Temporal(a.weights)
    nets = dict(pair for s in SEEDS for pair in models(a, s))
    for seed in SEEDS:
        nets[f"D{seed}"] = Translator(a.out / "open" / f"D{seed}")
    original = load(a.out / "pixels_prospect.json")
    audit = load(a.out / "prospect/audit.json")
    result = []
    for d, r in zip(original, audit, strict=True):
        if (d["key"], d["video"]) != (r["key"], r["video"]):
            raise ValueError("audit changed")
        if d["good"]:
            continue
        path = a.root / "rgb" / (r["key"] + ".mp4")
        if digest(path) != r["video"]:
            raise ValueError("video changed")
        panels = {}
        for side in ("left", "right"):
            (window,) = capture(path, seconds=None, side=side)
            if len(window) != d["frames"]:
                raise ValueError("clock changed")
            z = sequence(window, vision)
            support = float(z["mask"][:, 17:59].mean())
            good = (
                len(window) >= 12
                and support >= 0.125
                and np.quantile(np.diff(z["times"]), 0.9) < 0.2
            )
            panels[side] = (support, bool(good), z)
            print(r["key"], side, support, bool(good), flush=True)
        winner = max(panels, key=lambda s: panels[s][:2])
        _, good, z = panels[winner]
        x = pack(z, temp).astype("f2") if good else None
        result.append(
            {
                "key": r["key"],
                "video": r["video"],
                "full": d["hands"],
                "hands": {s: t[0] for s, t in panels.items()},
                "side": winner if good else None,
                "outputs": {k: m.infer(x) if good else None for k, m in nets.items()},
            }
        )
    save(a.out / "recovery.json", result)


if __name__ == "__main__":
    main()
