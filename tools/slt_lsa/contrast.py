"""Post-hoc attribution only. Artificial splices are not examples of natural LSA."""

import argparse
import json
from pathlib import Path

import numpy as np

from .encode import pack, read
from .evaluate import acts, generate
from .model import Predictor
from .train import write
from .transfer import Temporal


def fixed(d, n=64):
    # Equalize the model clock and keep RGB synchronized with retained landmarks.
    idx = np.rint(np.linspace(0, len(d["pos"]) - 1, n)).astype(int)
    z = {k: d[k][idx] for k in ["pos", "mask", "body"]}
    z["rgb"] = d["rgb"][idx[::4] // 4]
    z["motion"] = np.zeros_like(z["pos"])
    z["motion"][1:] = np.where(
        (z["mask"][1:] & z["mask"][:-1])[..., None], np.diff(z["pos"], axis=0), 0
    )
    return z


def mix(src, donor):
    d = {k: v.copy() for k, v in src.items()}
    for k in ("pos", "motion", "mask"):
        # Body subset slots 9..14 are elbows, wrists, index. 17..58 are hand meshes.
        for cut in (slice(9, 15), slice(17, 59)):
            d[k][:, cut] = donor[k][:, cut]
    d["rgb"][:, :2] = donor["rgb"][:, :2]
    d["body"][:, 6:] = donor["body"][:, 6:]
    return d


def score(rows):
    expected = [{"gracias"}, {"chau"}]
    sides = [[acts(r[i]) == expected[i] for i in range(2)] for r in rows]
    return dict(
        pairs=len(rows),
        both=sum(all(s) for s in sides),
        correct_sides=sum(sum(s) for s in sides),
    )


def main():
    p = argparse.ArgumentParser()
    for k in ["root", "weights", "model", "results", "out"]:
        p.add_argument(k, type=Path)
    a = p.parse_args()
    pairs = json.loads((a.results / "metrics.json").read_text())["real"]["pairs"]
    ids = [(p["thanks"], p["bye"]) for p in pairs]
    clips = {
        i: fixed(read(a.root / "features" / (i + ".npz")))
        for i in sorted({i for pair in ids for i in pair})
    }
    enc = Temporal(a.weights)
    model = Predictor(a.model)
    tasks = [((i, i), pack(v, enc)) for i, v in clips.items()]
    for x, y in ids:
        for i, j in ((x, y), (y, x)):
            tasks.append(((i, j), pack(mix(clips[i], clips[j]), enc)))
    pred = {k: v["text"] for k, v in generate(model, tasks).items()}
    raw = [(pred[x, x], pred[y, y]) for x, y in ids]
    mixed = [(pred[x, y], pred[y, x]) for x, y in ids]
    flipped = [v[::-1] for v in mixed]
    write(
        a.out,
        dict(
            discovery_only=True,
            matched_length=score(raw),
            follow_host=score(mixed),
            follow_donor=score(flipped),
            strict_switches=sum(
                score([r])["both"] * score([s])["both"] for r, s in zip(raw, flipped)
            ),
            rows=[
                dict(ids=ij, matched=r, swapped=z) for ij, r, z in zip(ids, raw, mixed)
            ],
        ),
    )


if __name__ == "__main__":
    main()
