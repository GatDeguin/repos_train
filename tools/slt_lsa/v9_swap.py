"""Post-fit feature exchange. Synthetic probes only, never new LSA utterances.

Intervene after tracking and after the frozen contextual encoder. Each field
keeps the target duration. Phase is normalized by nearest-neighbor sampling.
"""

import argparse
from pathlib import Path

import torch

from .encode import read
from .transfer import digest
from .v6 import SEEDS, assemble
from .v6_score import load
from .v7_predict import generate
from .v9 import words
from .v9_data import save
from .v9_predict import models, setup


def fields():
    def points(a, b):
        return [
            *range(2 * a, 2 * b),
            *range(202 + 2 * a, 202 + 2 * b),
            *range(404 + a, 404 + b),
        ]

    return {
        "body": points(0, 17),
        "hands": points(17, 59),
        "face": points(59, 101),
        "arms_hands": points(7, 59),
        "geometry": list(range(505)),
        "context": list(range(505, 1276)),
        "all": list(range(1276)),
    }


def swap(x, y, cols, q=None):
    if (
        x.ndim != 2
        or x.shape[1] != 1276
        or y.shape[1] != 1276
        or not len(x)
        or not len(y)
    ):
        raise ValueError("packed frames required")
    j = torch.linspace(0, len(y) - 1, len(x)).round().long()
    start = 0 if q is None else q * len(x) // 4
    stop = len(x) if q is None else (q + 1) * len(x) // 4
    z = x.clone()
    z[start:stop, cols] = y[j[start:stop]][:, cols]
    return z


def views(packed):
    data = {"original": packed}
    for name, columns in fields().items():
        data[name] = [swap(x, packed[i ^ 1], columns) for i, x in enumerate(packed)]
        if name in ("all", "geometry", "hands", "context"):
            for q in range(4):
                data[f"{name}_{q}"] = [
                    swap(x, packed[i ^ 1], columns, q) for i, x in enumerate(packed)
                ]
    return data


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "v8", "root", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    g, _ = setup(a)
    audit = load(a.out / "focus/audit.json")
    seq = []
    for d in audit:
        f = a.root / "packed" / (d["key"] + ".npz")
        if digest(f) != d["packed"]:
            raise ValueError("changed input")
        seq.append(torch.as_tensor(read(f)["x"]))
    v = views(seq)
    items = [assemble(x) for xs in v.values() for x in xs]
    outputs = {}
    for s in SEEDS:
        for name, m in models(a, s):
            results = generate(m, items)
            outputs[name] = {k: results[j * 6 : j * 6 + 6] for j, k in enumerate(v)}
            if (
                outputs[name]["original"]
                != load(a.out / "focus" / (name + ".json"))["outputs"]["real"]
            ):
                raise ValueError("failed identity control")
    save(a.out / "exchange.json", outputs)
    ref = [words(r["text"]) for r in g["focus"]]
    scores = {}
    for name, sets in outputs.items():
        scores[name] = {}
        for k, out in sets.items():
            scores[name][k] = [
                "target"
                if words(t["text"]) == ref[i]
                else "donor"
                if words(t["text"]) == ref[i ^ 1]
                else "other"
                for i, t in enumerate(out)
            ]
    save(a.out / "exchange_scores.json", scores)
    for k in v:
        print(
            k,
            *(
                f"{arm} "
                + "".join(scores[f"{arm}{s}"][k][i][0] for s in SEEDS for i in (0, 1))
                for arm in ("L", "C")
            ),
        )


if __name__ == "__main__":
    main()
