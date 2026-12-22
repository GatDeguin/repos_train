"""Audit the four-name model without telling it the swap or leaving an answer list."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .v15_text_score import read
from .v21_data import save
from .v26_data import verify
from .v29_data import STUDY, TEST, data
from .v29_discriminative import decide, restore_e
from .v29_observed import Viewed
from .v29_probe import change, intervene
from .v29_stress import FIT_E

OPEN_E = "cfc5ab099351390b55d78943a30a81062b49679742c409f4430fb26929eeb1fd"
SCAN_E = "df402aee297e21b70fd3089f40055f2acc13c2ab787d8c9e08574c2d2b98c84f"


def cross(root):
    bank = data(root, TEST + STUDY)
    fixed = read(root / "r29/open_e.json", OPEN_E)
    base = fixed["pred"]["E"]
    m = restore_e(root, FIT_E)
    out = {}
    for pair in combinations(bank, 2):
        rows = intervene(pair, bank, base, decide, m)
        for k, don in (pair, pair[::-1]):
            r = rows[k]
            if pair in (TEST, STUDY):
                verify(json.loads(json.dumps(r)) == fixed["probes"][k])
            out[f"{k}_{don}"] = r
    return save(root / "r29/cross.json", out)


def spatial(root):
    bank = data(root, TEST + STUDY)
    base = read(root / "r29/open_e.json", OPEN_E)["pred"]["E"]
    m = restore_e(root, FIT_E)
    out = {}
    for k, p in bank.items():
        counts = []
        for i, t in enumerate(p):
            x = Viewed(t[:75])
            a, b = base[k + "_first"][1 - i]["span"]
            u = x.hands[1][0][a:b, :2]
            f = x.hands[1][1][a:b, 12:14]
            mask = x.hands[1][2][a:b]
            ints = []
            for j in range(len(x) - (b - a) + 1):
                y = change(x, [j, j + b - a], x, [a, b], "reverse")
                rec = decide(*m, y)
                ints.append(
                    {
                        "start": j,
                        "overlap": max(0, min(b, j + b - a) - max(a, j)),
                        "said": rec["said"],
                    }
                )
            counts.append(
                {
                    "start": a,
                    "end": b,
                    "side": i,
                    "observed": mask.tolist(),
                    "path": u.tolist(),
                    "index": f.tolist(),
                    "dx": float(np.ptp(u[:, 0])),
                    "dy": float(np.ptp(u[:, 1])),
                    "trace": ints,
                }
            )
        out[k] = counts
    return save(root / "r29/spatial.json", out)


def controls(root):
    bank = data(root, TEST + STUDY)
    base = read(root / "r29/open_e.json", OPEN_E)["pred"]["E"]
    m = restore_e(root, FIT_E)
    out = {}
    for pair in (TEST, STUDY):
        for k, don in (pair, pair[::-1]):
            xs = [Viewed(v[:75]) for v in bank[k]]
            ds = [Viewed(v[:75]) for v in bank[don]]
            estimates = base[k + "_first"]
            a = min(q["span"][0] for q in estimates)
            b = max(q["span"][1] for q in estimates)
            start = max(q["welcome"][1] for q in estimates)
            probes = {}
            for j in range(start, 67):
                if j < b and j + 9 > a:
                    continue
                if not all(x.hands[1][2][j : j + 9].sum() >= 7 for x in xs):
                    continue
                effects = {}
                for method in ("motion", "reverse", "shuffle"):
                    pred = []
                    for i, x in enumerate(xs):
                        y = change(
                            x,
                            [j, j + 9],
                            ds[i],
                            base[don + "_first"][1 - i]["span"],
                            method,
                        )
                        pred.append(decide(*m, y)["said"])
                    effects[method] = pred
                probes[str(j)] = effects
            out[k] = probes
    return save(root / "r29/strict.json", out)


if __name__ == "__main__":
    print(cross(Path(".")))
    print(spatial(Path(".")))

    print(controls(Path(".")))
