"""Train three frozen replicas within a fold. Never fit on calibration or evaluation groups."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .transfer import digest
from .v6_score import load
from .v9_data import save
from .v13_data import RULE, verified_json
from .v13_extract import TRAIN_HASH, WIDTH
from .v13_model import SEEDS, Detector, calibrate, fit, predict


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def data_for(out):
    d = verified_json(out / "train.json", TRAIN_HASH)
    if d["protocol"] != digest(RULE):
        raise ValueError("protocol changed")
    return d


def tensors(out, name, data):
    root = out / "cache"
    f = root / (name + ".safetensors")
    card = load(root / (name + ".json"))
    if card["hash"] != digest(f) or card["mode"] != name or card["train"] != TRAIN_HASH:
        raise ValueError("wrong extraction")
    a = load_file(str(f))
    if not np.array_equal(
        a["lengths"].numpy(), (np.array(data["samples"]) + WIDTH - 1) // WIDTH
    ):
        raise ValueError("wrong lengths")
    return a


def split(data, j):
    f = np.array(data["fold"])
    t, c, v = (
        np.flatnonzero((f != j) & (f != (j + 1) % 5)),
        np.flatnonzero(f == (j + 1) % 5),
        np.flatnonzero(f == j),
    )
    g = np.asarray(data["groups"])
    if not all([len(t), len(c), len(v)]) or any(
        set(g[a]) & set(g[b]) for a, b in [(t, c), (t, v), (c, v)]
    ):
        raise ValueError("component leak")
    return t, c, v


def restore(p, stamp):
    if digest(p) != stamp:
        raise ValueError("weight mismatch")
    m = Detector()
    m.load_state_dict(load_file(str(p)))
    return m.eval()


def run(out, j):
    start = time.perf_counter()
    data = data_for(out)
    t, c, v = split(data, j)
    root = out / f"fold-{j}"
    root.mkdir(exist_ok=True, parents=True)
    d = tensors(out, "real", data)
    x, n = d["values"], d["lengths"]
    y = np.asarray(data["y"])
    plan = {
        "fold": j,
        "train": TRAIN_HASH,
        "protocol": digest(RULE),
        "fit": t.tolist(),
        "cal": c.tolist(),
        "eval": v.tolist(),
        "seeds": list(SEEDS),
    }
    save(root / "plan.json", plan)
    results = []
    book = {}
    for name, seed, perm in (
        ("seed1301", 1301, False),
        ("seed1302", 1302, False),
        ("permuted", 1301, True),
    ):
        m, h = fit(x, n, t, y, data["episodes"], seed, perm)
        z, _ = predict(m, x, n, c)
        path = root / (name + ".safetensors")
        if not path.exists():
            save_file(m.state_dict(), str(path))
        stamp = digest(path)
        other = restore(path, stamp)
        if not all(
            torch.equal(w, other.state_dict()[k]) for k, w in m.state_dict().items()
        ):
            raise ValueError("weight drift")
        if not perm:
            results.append(z)
        book[name] = {"hash": stamp, "loss": h}
        print("fit", j, name, h, round(time.perf_counter() - start, 2), flush=True)
    cut = calibrate(np.mean(results, 0), y[c])
    save(
        root / "model.json",
        {
            "protocol": digest(RULE),
            "plan": digest(root / "plan.json"),
            "weights": book,
            "cut": cut.tolist(),
            "release": False,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--fold", type=int, choices=range(5), required=True)
    a = p.parse_args()
    configure()
    run(a.out, a.fold)


if __name__ == "__main__":
    main()
