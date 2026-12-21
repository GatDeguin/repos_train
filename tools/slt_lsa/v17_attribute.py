"""A first replica selects a window. A second replica measures a within-clip intervention."""

import argparse
from pathlib import Path

import numpy as np

from .transfer import digest
from .v9_data import save
from .v14_local import windows
from .v17_features import REGIONS, WIDTH, measure, track
from .v17_infer import WEIGHTS, Localizer
from .v17_train import SEEDS, cohort, pose


def freeze(a, start, part):
    if start < 0 or start + WIDTH > len(a):
        raise ValueError("outside track")
    # Preserve the observation mask. Freeze each observed coordinate at its
    # central valid value, without carrying either a disappearance or a zero.
    out = a.copy()
    view = out[start : start + WIDTH, REGIONS[part]]
    valid = np.isfinite(view)
    center = np.abs(np.arange(WIDTH) - WIDTH // 2)[:, None]
    picked = np.where(valid, center, WIDTH).argmin(0)
    view[:] = np.where(valid, view[picked, np.arange(view.shape[1])], np.nan)
    return out


def choose(a, starts, curve):
    if len(starts) != len(curve) or not np.isfinite(curve).all():
        raise ValueError("clock")
    peak = starts[int(np.argmax(curve))]
    other = [s for s in starts if abs(s - peak) >= WIDTH]
    if not other:
        return peak, None, None

    def energy(s):
        z = np.abs(np.diff(a[s : s + WIDTH], axis=0))
        return float(np.nansum(z) / max(1, np.isfinite(z).sum()))

    power = energy(peak)
    control = min(other, key=lambda s: (abs(power - energy(s)), s))
    return peak, control, [power, energy(control)]


def explain(predictor, x, folds):
    a = track(x)
    grid = windows(len(a))
    data = [measure(a)]
    loc, _ = predictor.score(data, folds, seed=SEEDS[0])
    index = {}
    decisions = []
    for j in range(2):
        p, c, e = choose(a, grid, loc[0][:, j])
        decisions.append({"start": p, "control": c, "activity": e, "effect": {}})
        if c is not None:
            for t in (p, c):
                for k in REGIONS:
                    if (k, t) not in index:
                        index[k, t] = len(data)
                        data.append(measure(freeze(a, t, k)))
    _, z = predictor.score(data, folds, seed=SEEDS[1])
    for j, r in enumerate(decisions):
        p, c = r["start"], r["control"]
        r["base"] = float(z[0, j])
        if c is None:
            continue
        for k in REGIONS:
            r["effect"][k] = [float(z[0, j] - z[index[k, t], j]) for t in (p, c)]
    return decisions


def run(root, out):
    model = Localizer(root, out)
    for dev, tag in enumerate(["train", "dev"]):
        data = cohort(root, dev)
        entries = {}
        for c in data["clips"]:
            entries[c["key"]] = explain(
                model, pose(root, c, dev), range(5) if dev else [c["fold"]]
            )
        f = out / (tag + "_attribution.json")
        save(
            f,
            {
                "weights": WEIGHTS,
                "code": digest(Path(__file__)),
                "entries": entries,
                "release": False,
            },
        )
        print(tag, len(entries), digest(f), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
