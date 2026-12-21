"""Cross-view reproducibility with in-track temporal discrimination."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from .v9_data import save
from .v13_train import configure
from .v15_model import extract
from .v17_features import measure, track
from .v17_infer import approved_views, local_pose
from .v17_train import cohort, part, pose


def reps(x):
    a = track(x)
    return {
        "stable": measure(a),
        "raw": measure(a, False),
        "v16t": extract(x, ("v15",))[0]["v15"],
    }


def distances(a, b):
    if (
        a.shape != b.shape
        or a.ndim != 2
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("views differ")
    n = len(a)
    if n < 2:
        return None
    d = cdist(a, b) / np.sqrt(a.shape[1])
    aligned = d.diagonal()
    shifted = d[np.arange(n), (np.arange(n) + n // 2) % n]
    best = d.min(1)
    ties = (np.abs(d - best[:, None]) <= 1e-8).sum(1)
    credit = ((aligned - best) <= 1e-8) / ties
    delta = shifted - aligned
    return {
        "aligned": aligned,
        "shifted": shifted,
        "win": (delta > 1e-8) + 0.5 * (np.abs(delta) <= 1e-8),
        "nearest": credit,
    }


def summarize(picks):
    if not picks or any(z is None for z in picks):
        return None
    window = {k: np.mean([r[k] for r in picks], 0) for k in picks[0]}
    d = {k: float(v.mean()) for k, v in window.items()}
    if d["shifted"] <= 1e-8:
        return None
    return dict(
        **d,
        ratio=d["aligned"] / d["shifted"],
        windows={k: v.tolist() for k, v in window.items()},
    )


def run(root, out):
    configure()
    tr = cohort(root)["clips"]
    dev = cohort(root, True)["clips"]
    arch = {c["key"]: reps(pose(root, c)) for c in tr}
    norms = []
    for j in range(5):
        ix, _, _ = part(tr, j)
        norm = {}
        for mode in ("raw", "stable", "v16t"):
            x = np.vstack([arch[tr[i]["key"]][mode] for i in ix]).astype(float)
            norm[mode] = (x.mean(0), x.std(0).clip(1e-5))
        norms.append(norm)
    for testing, rows in [(False, tr), (True, dev)]:
        valid = approved_views(root, testing)
        result = {}
        for c in rows:
            k = c["key"]
            if k not in valid:
                continue
            base = arch[k] if not testing else reps(pose(root, c, True))
            mp4 = reps(local_pose(root, c, testing, valid))
            record = {}
            for mode in ("raw", "stable", "v16t"):
                picks = []
                for fold in range(5) if testing else [c["fold"]]:
                    mu, sd = norms[fold][mode]
                    l, r = [((q[mode] - mu) / sd).clip(-4, 4) for q in (base, mp4)]
                    picks.append(distances(l, r))
                record[mode] = summarize(picks)
            result[k] = record
        if len(result) != len(valid):
            raise ValueError("incomplete cohort")
        tag = "dev" if testing else "train"
        save(out / f"{tag}_stability.json", result)
        print(
            tag,
            len(result),
            sum(r["stable"] is not None for r in result.values()),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
