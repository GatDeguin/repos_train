"""Falsification on pairs with identical weights, and isolated channels in previously selected windows."""

import argparse
import itertools
from pathlib import Path

import numpy as np

from . import v26_model as model
from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v25_train import write_arrays
from .v26_data import RESEARCH, ROUTES, inputs, verify

PROTOCOL = "1543f0e1f3dbf675f184be046f733471cc3c06bbcda07c7d55b550c2c235e01e"
SEAL = "201f71aae537aef41474d054a295e67202b469b3c28b4a77f260bd26c167199b"
REGIONS = {
    "digits": np.r_[18:38, 39:59],
    "wrists": np.r_[11, 12, 17, 38],
    "elbows": np.r_[9, 10],
    "face": np.r_[0:7, 59:101],
    "left_hand": np.r_[11, 17:38],
    "right_hand": np.r_[12, 38:59],
}


def mask(x, span, region):
    v = x.copy()
    idx = REGIONS[region]
    a, b = span
    v[a:b, np.r_[idx * 2, idx * 2 + 1, idx + 404]] = 0
    return v


def pairs(grid):
    for i, j in itertools.combinations(sorted(grid), 2):
        a = grid[i]["ref"].split()
        b = grid[j]["ref"].split()
        if a[-1] == b[-1]:
            yield i, j, "object"
        elif a[:-1] == b[:-1]:
            yield i, j, "size"


def run(root, out):
    verify(digest(RESEARCH / "SLT_V26_PAIR_CHECK.md") == PROTOCOL)
    seal = read(out / "seal.json", SEAL)
    rec = seal["records"]
    index = read(out / "localized.json", rec["localized"])
    trace = read(out / "trace.json", rec["trace"])
    t, views, lens = inputs(root)
    grid = t["grid"]
    x = views["fixed"]
    attrs = [(x[k], lens[k], v) for k, v in t["support"].items()]

    def classifier(ix):
        return model.Reader([(x[k], lens[k], grid[k]["ref"]) for k in ix], attrs)

    dest = out / "pairs"
    dest.mkdir(exist_ok=True, parents=True)
    pred = {}
    for i, j, axis in pairs(grid):
        ids = sorted(set(grid) - {i, j})
        verify(len(ids) == 7 and len(set(ids) & {i, j}) == 0)
        learner = classifier(ids)
        voc, arrays = learner.state()
        h = write_arrays(dest / (i + "_" + j + ".safetensors"), arrays)
        outputs = {k: {r: learner.predict(views[r][k]) for r in ROUTES} for k in (i, j)}
        for r in reversed(ROUTES):
            for k in (j, i):
                verify(learner.predict(views[r][k]) == outputs[k][r])
        pred[i + "_" + j] = {
            "axis": axis,
            "training": ids,
            "outputs": outputs,
            "vocab": voc,
            "weights": h,
        }
    verify(len(pred) == 18)
    attrs_model = model.Regression(
        [model.describe(a) for a, _, _ in attrs], [[w] for _, _, w in attrs]
    )
    extra = {}
    regions = {}
    for k, info in index.items():
        fold = grid[k]["fold"]
        main = classifier([i for i, v in grid.items() if v["fold"] != fold])
        regions[k] = {}
        extra[k] = {}
        for r, data in views.items():
            orig = data[k]
            verify(main.predict(orig) == trace[k][r]["base"]["motion"])

            def scores(z):
                return attrs_model.score(model.describe(z))[0]

            aux = {
                "real": scores(orig),
                **{op: scores(v) for op, v in model.probes(orig, info).items()},
            }
            verify(aux["real"] == trace[k][r]["transfer"]["motion"])
            aux.update(
                {
                    w: trace[k][r]["transfer"][w]
                    for w in ["unordered", "duration", "mask"]
                }
            )
            extra[k][r] = aux
            regions[k][r] = {
                where: {
                    region: main.predict(mask(orig, info[pos], region))
                    for region in REGIONS
                }
                for where, pos in [("active", "mask_span"), ("outside", "mask_control")]
            }
    files = {
        k: save(dest / (k + ".json"), v)
        for k, v in [("outputs", pred), ("transfer", extra), ("regions", regions)]
    }
    print(
        save(
            dest / "seal.json",
            {"files": files, "parent": SEAL, "protocol": PROTOCOL, "release": False},
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("r26"))
    a = p.parse_args()
    run(a.root, a.out)
