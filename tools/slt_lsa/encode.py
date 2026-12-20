"""Consolidate visual streams for training and matched interventions."""

import argparse
import time
from pathlib import Path

import numpy as np

from .transfer import Temporal, digest


def read(p):
    with np.load(p, allow_pickle=False) as file:
        return {k: file[k] for k in file.files}


def transform(data, mode):
    d = {k: a.copy() for k, a in data.items()}
    if mode == "static":
        for k in ("pos", "mask", "body", "rgb"):
            d[k][:] = d[k][len(d[k]) // 2]
        d["motion"].fill(0)
    elif mode == "reverse":
        for k in ("pos", "mask", "body", "rgb"):
            d[k] = d[k][::-1].copy()
        d["motion"][1:] = -d["motion"][:0:-1].copy()
        d["motion"][0] = 0
    elif mode == "blank":
        for k in ("pos", "mask", "body", "rgb", "motion"):
            d[k].fill(0)
    elif mode == "mask":
        for k in ("pos", "body", "motion"):
            d[k].fill(0)
        d["rgb"] = (d["rgb"] != 0).any(-1, keepdims=True).astype("f") * np.ones(
            (1, 1, 384), "f"
        )
    elif mode == "no_rgb":
        d["rgb"].fill(0)
    elif mode == "no_geometry":
        for k in ("pos", "body", "motion", "mask"):
            d[k].fill(0)
    elif mode != "real":
        raise ValueError(mode)
    return d


def pack(d, encoder, mode="real"):
    d = transform(d, mode)
    n = len(d["pos"])
    emb = (
        encoder(d["rgb"], d["body"])
        if d["rgb"].any() and mode != "mask"
        else np.zeros((n, 768), "f")
    )
    seen = (d["rgb"] != 0).any(2).repeat(4, axis=0)[:n]
    if not np.isfinite(emb).all():
        raise ValueError("nonfinite")
    return np.concatenate(
        [d["pos"].reshape(n, -1), d["motion"].reshape(n, -1) * 2, d["mask"], seen, emb],
        axis=-1,
    ).astype("f")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    encoder = Temporal(a.weights, a.device)
    out = a.root / "packed"
    out.mkdir(exist_ok=True)
    seen = {}
    while True:
        for file in sorted((a.root / "features").glob("*.npz")):
            stamp = file.stat().st_mtime_ns
            if seen.get(file) == stamp:
                continue
            seen[file] = stamp
            dest = out / file.name
            h = digest(file)
            if dest.is_file() and read(dest)["source"] == h:
                continue
            d = read(file)
            x = pack(d, encoder)
            with dest.with_suffix(".part").open("wb") as f:
                np.savez(f, x=x.astype("f2"), source=h)
            dest.with_suffix(".part").replace(dest)
            print(file.stem, len(x), bool(d["video_sha"]), flush=True)
        if not a.watch or (a.root / "end").exists():
            break
        time.sleep(2)


if __name__ == "__main__":
    main()
