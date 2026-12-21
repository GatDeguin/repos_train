"""Replay unrounded seed evidence and verify held-out peaks without text."""

import argparse
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from .transfer import digest
from .v6_score import load
from .v9_data import save
from .v13_data import verified_json
from .v13_infer import checked, export, fold_models, windows
from .v13_train import configure, data_for, split, tensors


def replay(out, check):
    data = data_for(out)
    feats = tensors(out, "real", data)
    stamps = load(out / "seals.json")
    hashes = {}
    for j in range(5):
        p = f"fold-{j}/pred.json"
        pred = verified_json(out / p, stamps[p])
        _, _, ix = split(data, j)
        mods, _ = fold_models(out, j)
        state = {}
        for k, m in zip(("seed1301", "seed1302"), mods[:2], strict=True):
            z, curves = checked(m, feats["values"], feats["lengths"], ix, True)
            if pred["scores"][k] != export(z):
                raise ValueError("changed logits")
            state[k] = np.concatenate(curves)
            if k == "seed1301":
                for u, (i, curve) in enumerate(zip(ix, curves, strict=True)):
                    for axis in (0, 1):
                        win = windows(
                            feats["values"][i].numpy(), data["samples"][i], curve, axis
                        )
                        rec = pred["occlusion"][axis][u]
                        if win != (rec and rec[:4]):
                            raise ValueError("window mismatch")
        path = out / f"fold-{j}" / "local.safetensors"
        if not check and not path.exists():
            save_file(state, str(path))
        actual = load_file(str(path))
        if any(not np.array_equal(actual[k], state[k]) for k in state):
            raise ValueError("seed trace mismatch")
        hashes[str(j)] = digest(path)
        print("replayed", j, flush=True)
    save(out / "trace_seals.json", hashes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    configure()
    replay(a.out, a.check)


if __name__ == "__main__":
    main()
