"""Fit V16 from verified, reviewed TRAIN tracks only. No DEV or TEST inputs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v13_extract import nuisance
from .v13_train import configure, split
from .v14_data import load_pose
from .v15_train import ARCHIVE, PROTOCOL, SOURCE
from .v16_model import SEEDS, TRAINED, Trajectory, fit, geometry, infer, targets

RULE = PROTOCOL.with_name("SLT_V16_PROTOCOL.md")
STAMP = "d8569078ae3cf66fd52713c7544f93b257f696238e4027ef6a5844dab45c8d9f"
DEV = "d07bcea28e0e71019afda04abe680a477d09482292a3001bda349fef6ac05c3d"


def read_cohort(root, dev=False):
    area = root / ("held15" if dev else "work")
    ds = verified_json(
        root / ("held15/data.json" if dev else "r14/data.json"), DEV if dev else SOURCE
    )
    review = verified_json(
        area / "review.json", ds["inputs"]["review.json"] if dev else ds["review"]
    )
    rows = ds["clips"]
    if len(rows) != (134 if dev else 453) or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("cohort drift")
    poses = []
    q = []
    for r in rows:
        k = r["key"]
        if review[k]["ok"] is not True or not review[k]["reason"].strip():
            raise ValueError("unreviewed track")
        x = load_pose(area / "x" / (k + ".npz"), k, r["pose"])
        if len(x) != r["samples"]:
            raise ValueError("clock drift")
        poses.append(geometry(x))
        q.append(nuisance(x))
    return rows, poses, np.vstack(q).astype(float)


def part(rows, j):
    return split(
        {"fold": [r["fold"] for r in rows], "groups": [r["group"] for r in rows]}, j
    )


def cutoff(z, y):
    cuts = []
    for j, p in enumerate((0.75, 0.89)):
        v = z[y[:, j] == 0, j]
        if not len(v):
            raise ValueError("empty calibration")
        cuts.append(float(np.quantile(v, p)))
    return cuts


def availability(q, y):
    mu = q.mean(0)
    scale = q.std(0).clip(1e-5)
    x = ((q - mu) / scale).clip(-4, 4) / np.sqrt(q.shape[1])
    coef = []
    for v in y.T:
        ok = v >= 0
        if not ok.any():
            raise ValueError("no known label")
        a = x[ok]
        target = v[ok].astype(float)
        coef.append(
            np.linalg.solve(
                a.T @ a + np.eye(a.shape[1]), a.T @ (target - target.mean())
            )
        )
    return {"mu": mu, "scale": scale, "coef": np.stack(coef, 1)}


def quality_predict(q, model):
    return (
        ((q - model["mu"]) / model["scale"]).clip(-4, 4)
        @ model["coef"]
        / np.sqrt(q.shape[1])
    )


def trained(path, mode, w):
    obj = Trajectory(w, mode == "frame")
    obj.load_state_dict(load_file(path))
    return obj.eval()


def train_fold(rows, data, q, refs, j, out, check):
    t, c, v = part(rows, j)
    words, y = targets(rows, refs, t)
    width = len(words) + 2
    ep = np.array([rows[i]["episode"] for i in t])
    x = [data[i] for i in t]
    cal = [data[i] for i in c]
    labels = np.array([rows[i]["y"] for i in c])
    folder = out / f"fold{j}"
    if not check:
        folder.mkdir(parents=True, exist_ok=False)
    card = {
        "protocol": STAMP,
        "source": SOURCE,
        "references": ARCHIVE,
        "fit": t.tolist(),
        "cal": c.tolist(),
        "eval": v.tolist(),
        "vocab": words,
        "files": {},
        "loss": {},
        "cuts": {},
        "release": False,
    }
    file = folder / "availability.npz"
    side = availability(q[t], y)
    if not check:
        np.savez(file, **side)
    with np.load(file, allow_pickle=False) as b:
        if set(b) != set(side) or any(
            not np.array_equal(a, b[k]) for k, a in side.items()
        ):
            raise ValueError("availability drift")
    card["files"][file.name] = digest(file)
    card["cuts"]["availability"] = cutoff(quality_predict(q[c], side), labels)
    for mode in TRAINED:
        zs = []
        for seed in SEEDS:
            obj, history = fit(x, y, ep, mode, seed)
            file = folder / f"{mode}-{seed}.safetensors"
            if not check:
                save_file(obj.state_dict(), str(file))
            old = trained(file, mode, width)
            if any(
                not torch.equal(z, old.state_dict()[k])
                for k, z in obj.state_dict().items()
            ):
                raise ValueError("refit failed")
            scores = infer(old, cal)
            if mode == "real":
                card["cuts"][f"seed{seed}"] = cutoff(scores, labels)
            zs.append(scores)
            card["files"][file.name] = digest(file)
            card["loss"][file.name] = history
            print(j, mode, seed, history[0], history[-1], flush=True)
        card["cuts"][mode] = cutoff(np.mean(zs, axis=0), labels)
    save(folder / "card.json", card)
    print("sealed", j, digest(folder / "card.json"), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fold", type=int, choices=range(5))
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if digest(RULE) != STAMP:
        raise ValueError("protocol drift")
    configure()
    rows, data, q = read_cohort(a.root)
    refs = verified_json(a.root / "report14.json", ARCHIVE)["clips"]
    if [r["key"] for r in rows] != [r["key"] for r in refs]:
        raise ValueError("reference order")
    for j in range(5) if a.fold is None else [a.fold]:
        train_fold(rows, data, q, refs, j, a.out, a.check)


if __name__ == "__main__":
    main()
