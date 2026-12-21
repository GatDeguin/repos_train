"""Produce sealed local margins before joining weak subtitle timing."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v13_train import configure
from .v14_data import read
from .v14_local import windows
from .v17_features import measure, track
from .v17_train import (
    DEV,
    FEATURE,
    MODES,
    PLAN,
    RULE,
    SEEDS,
    SOURCE,
    STAMP,
    cohort,
    infer,
    part,
    pose,
    readnet,
)

VIEWS = "1104aaf68f225ad44c9ea8ceaad5544ba3b65636ca8b02cf9a0004e4772cc091"
PIXELS = "4dd2ea3e054c58ea15e891007eaa6c64700dfaf09d7b4654da3a75578921e2cd"
WEIGHTS = "f4380df43764369ba5342c1040e6738b2042a9549ef8703bc838771b803dba02"


def checked_weights(root, out):
    w = verified_json(out / "weights.json", WEIGHTS)
    if (
        w["protocol"] != STAMP
        or digest(RULE) != STAMP
        or w["train_code"] != digest(Path(__file__).with_name("v17_train.py"))
        or w["features"] != FEATURE
        or digest(Path(__file__).with_name("v17_features.py")) != FEATURE
        or w["source"] != SOURCE
        or w["plan"] != PLAN
        or w["release"]
        or len(w["cards"]) != 5
    ):
        raise ValueError("invalid weight manifest")
    rows = cohort(root)["clips"]
    for j, c in enumerate(w["cards"]):
        if c["fold"] != j or any(
            c[label] != ix.tolist()
            for label, ix in zip(["train", "cal", "eval"], part(rows, j), strict=True)
        ):
            raise ValueError("bad partition")
        for p, rec in c["models"].items():
            if digest(out / p) != rec["sha"]:
                raise ValueError("stale parameters")
    return w["cards"]


def local_pose(root, c, dev, approved):
    k = c["key"]
    if k not in approved:
        raise ValueError("unknown view")
    folder = root / ("replay16" if dev else "views17") / "x"
    p = folder / (k + ".npz")
    meta = read(p.with_suffix(".json"))
    if meta["key"] != k or meta["video"] != c["video"] or meta["hash"] != digest(p):
        raise ValueError("view receipt")
    with np.load(p, allow_pickle=False) as data:
        x = data["x"]
    if (
        x.dtype != np.float16
        or x.shape != (c["samples"], 505)
        or not np.isfinite(x).all()
    ):
        raise ValueError("bad local input")
    if dev:
        wanted = approved[k]["x"]
    else:
        if meta["manifest"] != VIEWS or approved[k]["video"] != c["video"]:
            raise ValueError("unregistered video")
        wanted = meta["x"]
    if wanted != hashlib.sha256(x.tobytes()).hexdigest():
        raise ValueError("invalid extraction")
    return x


def approved_views(root, dev):
    if dev:
        return verified_json(root / "replay16/pixel_pred.json", PIXELS)
    return {
        r["key"]: r
        for r in verified_json(root / "views17/manifest.json", VIEWS)["clips"]
    }


class Localizer:
    def __init__(self, root, out):
        configure()
        self.cards = checked_weights(root, out)
        self.out = out
        self.nets = {}

    def score(self, inputs, folds, mode="stable", seed=None):
        # The two logits are always ordered [negation, question].
        if mode not in MODES or seed is not None and mode != "stable":
            raise ValueError("unexpected head")
        vals = []
        for j in folds:
            card = self.cards[j]
            cut = card["cuts"][mode] if seed is None else card["seedcuts"][str(seed)]
            scores = []
            for s in SEEDS if seed is None else [seed]:
                name = f"{j}-{mode}-{s}.safetensors"
                if name not in self.nets:
                    self.nets[name] = readnet(self.out / name)
                scores.append(infer(self.nets[name], inputs))
            vals.append(
                [np.mean(block, 0) - cut for block in zip(*scores, strict=True)]
            )
        local, bag = (np.mean(block, 0) for block in zip(*vals, strict=True))
        if not np.isfinite(local).all() or not np.isfinite(bag).all():
            raise ValueError("nonfinite score")
        return np.split(local, np.cumsum(list(map(len, inputs)))[:-1]), bag


def variants(a, controls):
    stable = measure(a)
    bundle = {"stable": stable, "raw": measure(a, False)}
    if controls:
        bundle.update(
            {
                "permuted": stable,
                "global": stable,
                "shuffle": measure(
                    np.random.default_rng(17020 + len(a)).permutation(a)
                ),
                "static": measure(
                    np.repeat(a[len(a) // 2 : len(a) // 2 + 1], len(a), 0)
                ),
                "reverse": measure(a[::-1]),
                "blank": measure(np.full_like(a, np.nan)),
            }
        )
    return bundle


def predict(root, out, dev):
    predictor = Localizer(root, out)
    rows = cohort(root, dev)["clips"]
    accepted = approved_views(root, dev)
    results = {}
    for fold in [None] if dev else range(5):
        group = [r for r in rows if dev or r["fold"] == fold]
        folds = range(5) if dev else [fold]
        for local in (False, True):
            sel = [c for c in group if not local or c["key"] in accepted]
            route = "mp4" if local else "archive"
            entries = []
            for c in sel:
                x = local_pose(root, c, dev, accepted) if local else pose(root, c, dev)
                entries.append(variants(track(x), not local))
                results.setdefault(c["key"], {"starts": windows(len(x))})[route] = {}
            for mode in entries[0]:
                curves, bag = predictor.score(
                    [e[mode] for e in entries],
                    folds,
                    mode if mode in MODES else "stable",
                )
                for c, z, v in zip(sel, curves, bag, strict=True):
                    results[c["key"]][route][mode] = {
                        "curve": z.tolist(),
                        "margin": v.tolist(),
                    }
        print("predicted", fold, len(group), flush=True)
    if {k for k, r in results.items() if "mp4" in r} != set(accepted):
        raise ValueError("unmatched local views")
    label = "dev" if dev else "train"
    source = out / f"{label}.json"
    save(source, results)
    seal = {
        "manifest": DEV if dev else SOURCE,
        "weights": WEIGHTS,
        "code": digest(Path(__file__)),
        "pred": digest(source),
        "views": PIXELS if dev else VIEWS,
        "release": False,
    }
    save(out / f"{label}_seal.json", seal)
    print(label, seal["pred"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--dev", action="store_true")
    predict(**vars(p.parse_args()))
