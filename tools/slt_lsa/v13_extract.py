"""Compute fixed 0.5 s temporal blocks from certified, unlabelled poses."""

import argparse
import time
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from .corpus import sha
from .transfer import digest
from .v6_score import load
from .v9_data import save
from .v10 import transform
from .v12_features import raw_path
from .v13_data import CAPTURE, TRACK, verified_json
from .v13_signal import DIMS, signal

MODES = ("real", "shuffle", "static", "reverse", "blank")
TRAIN_HASH = "593cb9860f6fdcca5d96fdc590ad45ec8cf6828f88db58331f2ec20f0dba9870"
WIDTH = 8
DEPTH = 2 * sum(DIMS.values())
REGIONS = {"no_head": (0, 24), "no_face": (24, 60), "no_hands": (60, 108)}


def blocks(x):
    parts = signal(x)
    z = np.column_stack([parts[k] for k in DIMS])
    last = (-len(z)) % WIDTH
    if last:
        z = np.concatenate((z, np.zeros((last, z.shape[1]), np.float32)))
    z = z.reshape(-1, WIDTH, z.shape[1])
    den = np.full((len(z), 1), WIDTH, dtype=np.float32)
    den[-1] -= last
    mu = z.sum(1) / den
    std = np.sqrt(np.maximum(0, (z * z).sum(1) / den - mu * mu))
    return np.column_stack((mu, std))


def nuisance(x):
    return np.r_[np.float32(np.log(len(x) / 16)), x[:, 404:505].astype("f").mean(0)]


def features(x, mode):
    if mode in REGIONS:
        b = blocks(x)
        return hide(b, mode)
    return blocks(transform(x, mode))


def hide(b, mode):
    a, d = REGIONS[mode]
    q = b.copy()
    q[..., a:d] = 0
    q[..., DEPTH // 2 + a : DEPTH // 2 + d] = 0
    return q


def load_pose(src, k, stamp, external=False):
    with np.load(src, allow_pickle=False) as f:
        x = f["x"]
        if not external and str(f["key"].item()) != k:
            raise ValueError("key drift")
    if external:
        x = x[:, :505].copy()
    if sha(x.tobytes()) != stamp:
        raise ValueError("pose drift")
    return x


def historical(prior, name):
    observations = verified_json(prior / "capture12/evidence.json", CAPTURE)[
        "observations"
    ]
    path = prior / "capture12" / {"archive": "archive", "mp4": "pixels11"}[name]
    return [
        load_pose(path / (q["key"] + ".npz"), q["key"], q[name + "_505_sha"], True)
        for q in observations
    ]


def read_cache(path, name, data):
    from safetensors.numpy import load_file

    f = path / (name + ".safetensors")
    card = load(path / (name + ".json"))
    if card["hash"] != digest(f) or card["mode"] != name or card["train"] != TRAIN_HASH:
        raise ValueError("feature seal")
    d = load_file(str(f))
    if not np.array_equal(
        d["lengths"], (np.array(data["samples"]) + WIDTH - 1) // WIDTH
    ):
        raise ValueError("wrong clock")
    return d


def run(a):
    m = a.mode
    start = time.monotonic()
    data = verified_json(a.out / "train.json", TRAIN_HASH)
    records = verified_json(a.prior / "pose12/through-reextracted-6744.json", TRACK)
    lengths = (np.array(data["samples"]) + WIDTH - 1) // WIDTH
    values = np.zeros((len(lengths), max(lengths), DEPTH), np.float32)
    control = np.zeros((len(lengths), 102), np.float32)
    for i, (k, q) in enumerate(zip(data["keys"], records, strict=True)):
        if k != q["key"]:
            raise ValueError("wrong order")
        x = load_pose(raw_path(a.poses, k), k, q["x_sha"])
        if len(x) != data["samples"][i]:
            raise ValueError("wrong duration")
        values[i, : lengths[i]] = features(x, m)
        if m == "real":
            control[i] = nuisance(x)
    root = a.out / "cache"
    root.mkdir(exist_ok=True, parents=True)
    path = root / (m + ".safetensors")
    payload = {"values": values, "lengths": lengths}
    if m == "real":
        payload["control"] = control
    if path.exists():
        old = read_cache(root, m, data)
        if not all(np.array_equal(old[k], v) for k, v in payload.items()):
            raise ValueError("cached data changed")
    else:
        save_file(payload, str(path))
    save(
        root / (m + ".json"),
        {
            "mode": m,
            "hash": digest(path),
            "train": TRAIN_HASH,
            "blocks": int(lengths.sum()),
        },
    )
    print(
        m,
        values.shape,
        int(lengths.sum()),
        round(time.monotonic() - start, 2),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    for k in ("prior", "poses", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--mode", choices=MODES, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
