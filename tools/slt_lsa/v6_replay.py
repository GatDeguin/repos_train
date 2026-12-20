"""Rebuild held-out inputs, reverse the batch order and audit all normal predictions."""

import argparse
from pathlib import Path

import torch

from .corpus import key
from .encode import read
from .model import Predictor
from .transfer import digest
from .v6 import Translator, assemble
from .v6_inputs import load_one, plan
from .v6_pixels import subset
from .v6_predict import infer
from .v6_score import NAMES, load


def replay(root, prior, out, groups, panel):
    audit = load(out / panel / "audit.json")
    items = []
    rows = subset(groups) if panel == "pixels" else groups[panel]
    for r, a in zip(rows, audit, strict=True):
        k = key(r)
        if k != a["key"] or digest(root / "rgb" / (k + ".mp4")) != a["video"]:
            raise ValueError("media mismatch")
        if panel == "pixels":
            p = root / "pixels" / (k + ".npz")
            if digest(p) != a["packed"]:
                raise ValueError("changed pixel file")
            raw = read(p)
            x = assemble(raw["x"], raw["raw"], raw["box"])
        else:
            x, info = load_one(root, r)
            if info != a or digest(root / "pose" / (k + ".pose")) != a["pose"]:
                raise ValueError("feature drift")
        items.append(x)
    for name in NAMES:
        model = Predictor(prior / "units5") if name == "V5" else Translator(out / name)
        expected = load(out / panel / (name + ".json"))["outputs"]["real"]
        got = []
        for i in range(0, len(items), 7):
            got += infer(model, items[::-1][i : i + 7])
        diff = 0
        for a, b in zip(expected, got[::-1], strict=True):
            if a["text"] != b["text"] or a["terminated"] != b["terminated"]:
                raise ValueError("changed text")
            if "prob" in a:
                diff = max(
                    diff,
                    max(abs(x - y) for x, y in zip(a["prob"], b["prob"], strict=True)),
                )
        print(
            panel,
            name,
            len(got),
            "identical texts, max probability difference",
            diff,
            flush=True,
        )
        if diff > 1e-4:
            raise ValueError("probability drift")


def main():
    p = argparse.ArgumentParser()
    for arg in ["csv", "prior", "root", "out"]:
        p.add_argument(arg, type=Path)
    p.add_argument("--pixels", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    groups = plan(a.csv, a.root, a.prior)
    for panel in ["test", "dev"] + (["pixels"] if a.pixels else []):
        replay(a.root, a.prior, a.out, groups, panel)


if __name__ == "__main__":
    main()
