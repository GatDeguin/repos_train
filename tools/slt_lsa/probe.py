"""Exploratory two-way probe. The translation model never reads its scores or its labels."""

import argparse
from pathlib import Path

import numpy as np

from .corpus import catalog, cohort, key
from .encode import read
from .evaluate import acts
from .heldout import panel
from .train import write


def design(x, arm):
    x = x.astype("f8")
    if arm == "support":
        z = x[:, 404:508]
        return np.r_[np.log(len(z)), z.mean(0), z.std(0)]
    if arm == "geometry":
        z = x[:, :404]
    elif arm == "shubert":
        z = x[:, 508:]
    else:
        raise ValueError(arm)
    return np.r_[
        z.mean(0), z.std(0), np.quantile(z, 0.9, axis=0) - np.quantile(z, 0.1, axis=0)
    ]


def probe(csv, root, test, dst):
    rows = catalog(csv)
    out = {}
    for arm in ("support", "geometry", "shubert"):
        result = {}
        for split in ("train", "dev", "test"):
            chosen = [
                r
                for r in (panel(rows) if split == "test" else cohort(rows))
                if r["split"] == split and len(acts(r["text"])) == 1
            ]
            loc = test if split == "test" else root
            y = np.array(
                [1.0 if "gracias" in acts(r["text"]) else -1.0 for r in chosen]
            )
            ids = [key(r) for r in chosen]
            x = np.stack(
                [design(read(loc / "packed" / (k + ".npz"))["x"], arm) for k in ids]
            )
            if split == "train":
                mu = x.mean(0)
                scale = np.maximum(x.std(0), 0.001)
                base = (x - mu) / scale
                # Linear ridge on balanced targets; the diagonal scale fixes the regularization.
                weights = np.where(
                    y > 0, len(y) / (2 * (y > 0).sum()), len(y) / (2 * (y < 0).sum())
                )
                offset = np.average(base, axis=0, weights=weights)
                Z = (base - offset) * np.sqrt(weights[:, None])
                gram = Z @ Z.T / x.shape[1]
                coef = (
                    Z.T
                    @ np.linalg.solve(gram + np.eye(len(y)), y * np.sqrt(weights))
                    / x.shape[1]
                )
            score = ((x - mu) / scale - offset) @ coef
            pairs = [
                (i, j)
                for i in np.flatnonzero(y > 0)
                for j in np.flatnonzero(y < 0)
                if chosen[i]["video_ref"] == chosen[j]["video_ref"]
            ]
            right = y * score > 0
            result[split] = dict(
                n=len(y),
                correct=int(right.sum()),
                balanced_accuracy=float(
                    (right[y > 0].mean() + right[y < 0].mean()) / 2
                ),
                pairs=len(pairs),
                pairs_both=sum(bool(right[i] and right[j]) for i, j in pairs),
                pairs_ordered=sum(bool(score[i] > score[j]) for i, j in pairs),
                eligible_episodes=len({chosen[i]["video_ref"] for i, j in pairs}),
                records=[
                    dict(key=k, positive=bool(t > 0), score=float(s))
                    for k, t, s in zip(ids, y, score)
                ],
            )
        out[arm] = result
    write(
        dst,
        dict(
            task="agradecimiento vs despedida, elección binaria exploratoria por texto de referencia",
            translation=False,
            arms=out,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("csv", "root", "test", "dest"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    probe(a.csv, a.root, a.test, a.dest)
