"""Run a bounded alignment / generation / review loop. TRAIN exclusively."""

import argparse
from pathlib import Path

import numpy as np

from . import v22_text as text
from .transfer import digest
from .v15_text_score import read
from .v21_data import change, labels, pose, save
from .v21_select import MODES
from .v22_align import align, export, projection, vector
from .v22_data import PROTOCOL, data

VISUAL = "4da1325104333ee28164fef02e218731f63bf9c81e8146a5b7fed36ec7a449d3"
PREVIOUS = "b631ca3067b8f68d235792258f45c201b41dedaccf1c4d5cce437e78a8557064"
UNITS = ("word", "piece")
SEED = 2203
SEQUENCES = (
    "26fb10c4722813663f39dc02d47c1c5de5ab9e99564fc1e5dfe27996a70d1741",
    "3dae5661a47de50f79bd1dd84a6eba24cf3e40cd3b702c9f742143f3aa894271",
    "4e657ea0c653711d1c1269a23e8ae8df3798a85665217fed0755be37db337280",
    "5c82a12885f3a40fec44a4b4062e54e6a057cd420e733f80bb97ea386a9adbf9",
    "9f0971b2810369f9fdc7fc6c17259e88be37ed6b9a55b6182806c1501d4c8f60",
)


def frozen(out):
    report = read(out / "visual.json", VISUAL)
    if (
        not report["eligible"]
        or report["protocol"] != PROTOCOL
        or digest(out / "alignment.json") != report["alignment"]
    ):
        raise ValueError("stop before text")
    return read(out / "metric.json", report["model"])


def arrays(out, fold, rows):
    p = out / "seq" / f"{fold}.npz"
    if digest(p) != SEQUENCES[fold]:
        raise ValueError("unsealed sequence")
    with np.load(p, allow_pickle=False) as f:
        x = f["x"]
        offsets = f["offsets"]
    if (
        len(offsets) != len(rows) + 1
        or offsets[0] != 0
        or offsets[-1] != len(x)
        or min(np.diff(offsets)) < 1
    ):
        raise ValueError("window offsets")
    return np.split(x, offsets[1:-1])


def baseline(root, fold, keys):
    stamp = read(root / "review21/feedback.json", PREVIOUS)["seals"][str(fold)]
    record = read(root / f"review21/{fold}/blind.json", stamp)
    if record["keys"] != keys:
        raise ValueError("fold order differs")
    return record["outputs"]


def foldrun(root, out, fold, replay=False):
    rows, _ = data(root)
    model = frozen(out)[str(fold)]
    seq = arrays(out, fold, rows)
    ix = [i for i, r in enumerate(rows) if r["fold"] == fold]
    train = [i for i, r in enumerate(rows) if r["fold"] != fold]
    if not set(model["train"]) <= set(train):
        raise ValueError("metric leakage")
    keys = [rows[i]["key"] for i in ix]
    train_x = [seq[i] for i in train]
    train_y = labels(root, [rows[i] for i in train])
    tracks = [pose(root, rows[i]) for i in ix]
    proj = projection()
    variants = {}
    for mode in (*MODES, "reverse"):
        variants[mode] = [vector(change(x, mode), model, proj) for x in tracks]
    if any(
        not np.array_equal(x, seq[i]) for i, x in zip(ix, variants["real"], strict=True)
    ):
        raise ValueError("feature replay failed")
    for unit in UNITS:
        folder = out / unit / str(fold)
        path = folder / "model"
        if not replay and not (path / "config.json").exists():
            text.fit(train_x, train_y, SEED, path, unit=unit)
        decoder = text.load(path)
        if decoder.unit != unit:
            raise ValueError("unit mismatch")
        results = {k: decoder.predict(v) for k, v in variants.items()}
        if results["real"] != decoder.predict(variants["real"][::-1])[::-1]:
            raise ValueError("batch dependence")
        seal = save(
            folder / "blind.json",
            {
                "protocol": PROTOCOL,
                "visual": VISUAL,
                "fold": fold,
                "keys": keys,
                "outputs": results,
                "unit": unit,
                "model": digest(path / "config.json"),
            },
        )
        print(unit, fold, seal, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=[
            "loop",
            "direction",
            "align",
            "features",
            "train",
            "replay",
            "score",
            "diagnose",
        ],
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("r22"))
    parser.add_argument("--fold", type=int, choices=range(5))
    a = parser.parse_args()
    if a.fold is not None and a.phase not in ("train", "replay"):
        parser.error("--fold is only valid with train or replay")
    if a.phase == "loop":
        from .v22_loop import loop

        print(loop(a.root, a.out))
    elif a.phase == "direction":
        from .v22_direction import run

        print(run(a.root, a.out / "direction"))
    elif a.phase == "align":
        print(align(a.root, a.out))
    elif a.phase == "features":
        export(a.root, a.out, frozen(a.out))
    elif a.phase in ("train", "replay"):
        for f in range(5) if a.fold is None else [a.fold]:
            foldrun(a.root, a.out, f, a.phase == "replay")
    else:
        from .v22_check import review

        review(a.root, a.out, a.phase == "diagnose")


if __name__ == "__main__":
    main()
