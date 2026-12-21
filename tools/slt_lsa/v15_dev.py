"""Inference only on the individually reviewed historical development sources."""

import argparse
from pathlib import Path

import numpy as np

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v13_extract import nuisance
from .v13_train import configure
from .v14_data import load_pose, read
from .v14_direction import arrow
from .v14_model import features, score
from .v14_single import certified
from .v15_model import extract
from .v15_train import CANDIDATES, SOURCE, baseline, classify, get_nets, serial

METADATA = "59f35c64f3fedafbc9d5ebee096c4bfbcd803d5bcec722fa69ad9dd9638b7929"


def approved(root):
    folder = root / "held15"
    data = read(folder / "data.json")
    if (
        data["split"] != "dev"
        or data["eligible_for_fit"]
        or data["eligible_for_calibration"]
    ):
        raise ValueError("not the development cohort")
    keys = verified_json(folder / "keys.json", CANDIDATES)
    prior = verified_json(folder / "candidates.json", METADATA)
    info = {c["key"]: c for c in prior["clips"] + prior["other_historical"]}
    if sorted(info) != keys:
        raise ValueError("foreign candidates")
    reviews = verified_json(folder / "review.json", data["inputs"]["review.json"])
    train = verified_json(root / "r14/data.json", SOURCE)["clips"]
    ids = []
    for row in data["clips"]:
        key = row["key"]
        record = info[key]
        scan = read(folder / "scans" / (key + ".json"))
        receipt = read(folder / "poses" / (key + ".json"))
        if (
            record["episode"] != row["episode"]
            or scan["video"] != row["video"]
            or scan["key"] != key
            or receipt["tensor"] != row["pose"]
            or not receipt["ok"]
            or not certified(
                scan, reviews[key], 0, int(record["n_frames"]), float(record["fps"])
            )
        ):
            raise ValueError("not a verified single track")
        ids.append(key)
    if not ids or ids != sorted(p.stem for p in (folder / "x").glob("*.npz")):
        raise ValueError("incomplete sample")
    for field in ("key", "pose", "episode", "video"):
        if {c[field] for c in train}.intersection(r[field] for r in data["clips"]):
            raise ValueError("training overlap")
    return data["clips"]


def run(root, out):
    configure()
    stamp = read(out / "seal.json")
    models = [(get_nets(out, j, stamp), *baseline(root, j)) for j in range(5)]
    rows = approved(root)
    pred = {}
    for c in rows:
        k = c["key"]
        x = load_pose(root / "held15/x" / (k + ".npz"), k, c["pose"])
        if len(x) != c["samples"]:
            raise ValueError("clock mismatch")
        a, _ = extract(x)
        v = features(x)
        d = np.r_[v, arrow(x)]
        q = nuisance(x).astype(float)
        scores = []
        for nets, old, angled in models:
            margins, scan = classify(nets, a, q)
            margins.update(v14=score(old, v), v14d=score(angled, d))
            scores.append((margins, scan))
        pred[k] = serial(len(x), scores)
        if pred[k] != serial(len(x), scores[::-1]):
            raise ValueError("fold order affects predictions")
    save(out / "dev.json", pred)
    save(
        out / "dev_seal.json",
        {
            "fit": digest(out / "seal.json"),
            "data": digest(root / "held15/data.json"),
            "pred": digest(out / "dev.json"),
            "release": False,
        },
    )
    print("DEV predictions", len(pred), digest(out / "dev_seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
