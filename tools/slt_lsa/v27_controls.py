"""Post-selection counterchecks. No additional fitting and no release decision."""

import argparse
from pathlib import Path

import numpy as np

from .v15_text_score import read
from .v21_data import save
from .v26_data import ROUTES, verify
from .v27_welcome import CALIBRATION, Welcome
from .v27b import HELD, inputs, split


def equalize(x):
    """Set every visibility flag to one. Interpolate only within each clip."""
    y = x.copy()
    t = np.arange(len(y))
    for j in range(101):
        ok = x[:, 404 + j].astype(bool)
        for col in [2 * j, 2 * j + 1]:
            y[:, col] = np.interp(t, t[ok], x[ok, col]) if ok.any() else 0
    y[:, 404:] = 1
    return y


def edits(x):
    yield "real", x
    yield "dense", equalize(x)
    masks = x.copy()
    masks[:, :404] = 0
    yield "zero_positions", masks
    y = equalize(x)
    for name, ids in [
        ("late_still", np.repeat(24, 16)),
        ("late_reverse", np.arange(31, 15, -1)),
        ("late_shuffle", np.random.default_rng(2701).permutation(np.arange(16, 32))),
    ]:
        changed = y.copy()
        changed[16:] = y[ids]
        yield name, changed


def run(root, out):
    model = Welcome(out)
    cut = read(out / "welcome.json", CALIBRATION)["cut"]
    r, x, _ = inputs(root)
    _, keys = split(r, HELD)
    base = read(
        out / "welcome_dev.json",
        "d23715cb49b03b2404771781392d10293b67b3d27ca72bb0932464a35805df87",
    )
    other = read(
        out / "outside.json",
        "bbd20852dbc5c3490dbb4ba5498d95e51d79ab56a711cd80a00b4afae14bcea4",
    )
    more = read(
        root / "lab27/other.json",
        "481911dee19a0e15776a04f0c6eddcc92eb3bf51c4cf39f6838693efdde7bf25",
    )
    results = {}
    for k in [*keys, *more]:
        with np.load(root / f"tracks27/native/{k}.npz", allow_pickle=False) as f:
            raw = f["x"]
        z = np.rint(np.linspace(0, len(raw) - 1, 32)).astype(int)
        if k in more:
            with np.load(root / f"tracks27/fixed/{k}.npz", allow_pickle=False) as f:
                x["fixed"][k] = f["x"]
            x["native"][k] = raw[z]
        t = [dict(edits(x[tag][k])) for tag in ROUTES]
        result = {}
        for name in t[0]:
            views = [p[name] for p in t]
            result[name] = model.infer(views, cut)
            if name == "real":
                verify(result[name] == (base | other)[k])
            result[name]["names_without_gate"] = [model.read(v)["text"] for v in views]
        i = np.rint(np.linspace(0, 43, 32)).astype(int)
        result["head44"] = model.read(raw[i])
        result["tail44"] = model.read(raw[i + len(raw) - 44])
        results[k] = result
    print(save(out / "checks.json", results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("r27"))
    a = p.parse_args()
    run(a.root, a.out)
