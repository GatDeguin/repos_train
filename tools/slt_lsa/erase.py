"""Intervene on both streams before the contextual temporal network."""

import argparse
import json
from pathlib import Path

import numpy as np

from .corpus import catalog, key
from .encode import pack, read
from .temporal_panel import heldout, replication
from .transfer import Temporal, digest

MODES = (
    "real",
    "static",
    "reverse",
    "blank",
    "no_rgb",
    "erase0",
    "erase1",
    "erase2",
    "erase3",
)


def intervals(length):
    # Each of four equal windows is aligned to the 4-Hz RGB clock. Spread
    # unused frames over the gaps so the intervention never changes duration.
    w = (length // 16) * 4
    if w < 4:
        raise ValueError("clip too short for four RGB windows")
    return [
        (
            int(i * ((length - w) // 4) // 3) * 4,
            int(i * ((length - w) // 4) // 3) * 4 + w,
        )
        for i in range(4)
    ]


def erase(d, j):
    if j not in range(4):
        raise ValueError("bad segment")
    lo, hi = intervals(len(d["pos"]))[j]
    out = {k: v.copy() for k, v in d.items()}
    for k in ["pos", "mask", "body"]:
        out[k][lo:hi] = 0
    out["motion"][lo : hi + 1] = 0
    out["rgb"][lo // 4 : hi // 4] = 0
    return out


def controls(root, rows, weights):
    encoder = Temporal(weights)
    base = root / "rgb"
    dest = base / "erased"
    dest.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(rows):
        k = key(r)
        src = base / "features" / (k + ".npz")
        d = read(src)
        h = digest(src)
        for mode in MODES[1:]:
            path = dest / (k + "." + mode + ".npz")
            if path.exists() and read(path)["source"].item() == h:
                continue
            x = (
                pack(erase(d, int(mode[-1])), encoder)
                if mode.startswith("erase")
                else pack(d, encoder, mode)
            )
            with path.with_suffix(".part").open("wb") as f:
                np.savez(f, source=h, x=x.astype("f2"))
            path.with_suffix(".part").replace(path)
        if (i + 1) % 10 == 0:
            print(i + 1, flush=True)


def main():
    p = argparse.ArgumentParser()
    for k in ["csv", "base", "root", "weights"]:
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--replication", action="store_true")
    g.add_argument(
        "--units", action="store_true", help="120-clip unit evaluation panel"
    )
    a = p.parse_args()
    if a.units:
        from .unit_panel import fresh

        select = fresh
    else:
        select = replication if a.replication else heldout
    rows = select(catalog(a.csv), json.loads(a.base.read_bytes()))
    controls(a.root, rows, a.weights)


if __name__ == "__main__":
    main()
