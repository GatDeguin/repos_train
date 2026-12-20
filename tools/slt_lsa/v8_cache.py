"""Build aligned TRAIN bins and frozen V6-B contexts without held-out inputs."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from .corpus import sha
from .encode import read
from .train import write
from .transfer import digest
from .units import bins, collate
from .v6 import DENSE, SEEDS, Translator, ordered
from .v6_score import load
from .v7 import START
from .v8_data import jobs
from .v8_ssl import BLOCKS, batching, chunk


def compact(x):
    x = torch.as_tensor(x, dtype=torch.float32)
    if x.shape[1] == 508:
        x = torch.nn.functional.pad(x, (0, 768))
    return torch.cat([bins(x), ordered(x)], 1).half()


def atomic(path, data):
    tmp = path.with_suffix(".part")
    torch.save(data, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def contexts(net, items):
    out = [None] * len(items)
    for ids in batching(items, 24, 34):
        x, n = collate([items[i] for i in ids])
        h, c, lex, _valid = net.encode(torch.nn.functional.pad(x, (0, DENSE)), n)[0]
        for j, i in enumerate(ids):
            out[i] = (h[j, : n[j]].half(), c[j].half(), lex[j].half())
    return out


def main():
    p = argparse.ArgumentParser()
    for name in ("csv", "prior", "root", "data", "marks", "cache", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--wait", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.cache.mkdir(exist_ok=True, parents=True)
    a.out.mkdir(exist_ok=True, parents=True)
    selected = jobs(a.csv, a.prior / "units5/training.json")
    rgb = {d["key"]: d for d in load(a.marks / "training.json")}
    teachers = []
    for j, s in enumerate(SEEDS):
        model = Translator(a.marks / f"B{s}")
        if model.config["hashes"]["adapter.safetensors"] != START[j]:
            raise ValueError("V6-P mismatch")
        teachers.append(model)
    allrows = []
    for stop in BLOCKS:
        keys = []
        items = []
        for d, x in chunk(selected, a.root, stop, a.wait):
            k = d["key"]
            d["video"] = ""
            if k in rgb:
                f = a.data / "packed" / (k + ".npz")
                if (
                    digest(f) != rgb[k]["packed"]
                    or rgb[k]["pose"] != d["pose"]
                    or digest(a.data / "rgb" / (k + ".mp4")) != rgb[k]["video"]
                ):
                    raise ValueError("RGB alignment failure")
                src = read(f)["x"]
                if not np.array_equal(x[:, :505], src[:, :505]):
                    raise ValueError("geometry mismatch")
                x = src
                d["video"] = rgb[k]["video"]
            features = compact(x)
            d["bins_sha"] = sha(features.numpy().tobytes())
            items.append(features)
            keys.append(k)
            allrows.append(d)
        path = a.cache / f"input-{stop}.pt"
        atomic(path, {"keys": keys, "items": items})
        for j, seed in enumerate(SEEDS):
            atomic(
                a.cache / f"P{seed}-{stop}.pt",
                {
                    "keys": keys,
                    "source": digest(path),
                    "ctx": contexts(teachers[j].net, items),
                },
            )
        print(stop, len(keys), sum(len(x) for x in items), flush=True)
    if len(allrows) != 6744 or sum(bool(d["video"]) for d in allrows) != 360:
        raise ValueError("wrong support")
    write(a.out / "training.json", allrows)


if __name__ == "__main__":
    main()
