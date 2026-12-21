"""Fixed TRAIN-only cross-validation of lexical specificity, using V5 poses."""

import argparse
import json
from pathlib import Path

import numpy as np

from .corpus import key, sha
from .v6_data import seconds
from .v8_data import jobs, verified
from .v10_loop import concepts, targets
from .v10_specific import TOLERANCE, specific

PROTOCOL = Path(__file__).resolve().parents[2] / "research" / "SLT_V10_WITHIN.md"
VOCAB = "73a0a9818ad41a731e7e8cf5baf6b0310291e06a35baf310bd1852255b330e35"
MODELS = ("base", "within", "shuffle", "availability")
FOLDS = 5


def partition(episodes):
    order = sorted(set(episodes), key=lambda s: sha(s.encode()))
    if len(order) < FOLDS:
        raise ValueError("need at least five sources")
    folds = {s: i % FOLDS for i, s in enumerate(order)}
    return np.array([folds[s] for s in episodes])


def pair_indices(episodes, durations, keys):
    """Return disjoint pairs in the input index space, without reading labels."""
    if not (len(episodes) == len(durations) == len(keys) == len(set(keys))):
        raise ValueError("expected aligned unique clips")
    if not np.all(np.isfinite(durations)) or np.any(np.asarray(durations) <= 0):
        raise ValueError("invalid duration")
    order = sorted(range(len(keys)), key=lambda i: (episodes[i], durations[i], keys[i]))
    out = []
    j = 0
    while j + 1 < len(order):
        a, b = order[j : j + 2]
        if episodes[a] == episodes[b] and durations[b] <= 1.1 * durations[a]:
            out.append((a, b))
            j += 2
        else:
            j += 1
    return np.asarray(out, dtype=np.int64).reshape(-1, 2)


def features(packed, duration):
    """V8 positions 0:202, doubled masked increments 202:404, masks 404:505."""
    x = packed[:, :505].astype(np.float32)
    if not len(x) or duration <= 0:
        raise ValueError("empty clip")
    m = x[:, 404:505]
    control = np.r_[np.log(duration), m.mean(axis=0)]
    valid = m[:, 17:]
    n = np.maximum(1, valid.sum(axis=0))[:, None]
    steps = np.maximum(1, (valid[1:] * valid[:-1]).sum(axis=0))[:, None]
    # Invalid entries are exactly zero in visual.geometry, including increments.
    p = x[:, 34:202].reshape(len(x), 84, 2)
    d = x[:, 236:404].reshape(len(x), 84, 2)
    mean = p.sum(axis=0) / n
    std = np.sqrt(np.maximum(0, (p * p).sum(axis=0) / n - mean * mean))
    motion = np.abs(d).sum(axis=0) / (2 * steps)
    return np.stack((mean, std, motion)).ravel(), control


def demean(x, groups):
    out = np.empty_like(x)
    for idx in groups:
        part = x[idx]
        out[idx] = part - part.mean(axis=0)
    return out


def predict(x, control, y, episode, fold):
    """Fit exclusively on supplied rows. Neither held episodes nor targets enter."""
    groups = [np.flatnonzero(episode == e) for e in np.unique(episode)]
    rng = np.random.Generator(np.random.PCG64(10100 + fold))
    shuffled = y.copy()
    for idx in groups:
        shuffled[idx] = y[rng.permutation(idx)]
    bias = y.mean(axis=0)
    yc = demean(y, groups)
    ys = np.concatenate((yc, demean(shuffled, groups)), axis=1)

    def solve(u, v):
        gram = u.T @ u
        gram.flat[:: gram.shape[0] + 1] += 0.1 * len(u)
        return np.linalg.solve(gram, u.T @ v)

    def standardize(u):
        center = u.mean(axis=0)
        scale = np.maximum(1e-4, u.std(axis=0))
        return (u - center) / scale, center, scale

    u, center, scale = standardize(x)
    base = solve(u, y - bias)
    within, shuffle = np.split(solve(demean(u, groups), ys), 2, axis=1)
    c, c0, cs = standardize(control)
    availability = solve(demean(c, groups), yc)

    def apply(x_new, control_new):
        t = (x_new - center) / scale
        return {
            "base": t @ base + bias,
            "within": t @ within + bias,
            "shuffle": t @ shuffle + bias,
            "availability": ((control_new - c0) / cs) @ availability + bias,
        }

    return apply


def operators(y, z, episodes):
    # Serialized labels are uint8. Restore signed differences before ranking.
    y = np.asarray(y, dtype=np.float64)
    scores = {}
    for i, name in enumerate(("neg", "q")):
        target = y[0::2, i] - y[1::2, i]
        keep = target != 0
        n = int(keep.sum())
        count = len(set(episodes[::2][keep]))
        margins = (target * (z[0::2, i] - z[1::2, i]))[keep]
        votes = (margins > TOLERANCE) + 0.5 * (np.abs(margins) <= TOLERANCE)
        scores[name] = {
            "n": n,
            "episodes": count,
            "sufficient": n >= 20 and count >= 5,
            "tolerant": float(votes.mean()) if n else None,
        }
    return scores


def metrics(y, predictions, episode, pair):
    ix = pair.ravel()
    return {
        name: {
            "lexical": specific(y[ix], z[ix], episode[ix]),
            **operators(y[ix], z[ix], episode[ix]),
        }
        for name, z in predictions.items()
    }


def contrasts(total, folds):
    """Paired source bootstrap of the pooled tolerant scores, predictions fixed."""
    by = {m: total[m]["lexical"]["by_episode"] for m in MODELS}
    ids = sorted(e for e, rec in by["within"].items() if rec["n"])
    if not ids:
        raise ValueError("no eligible pair")
    counts = np.array([by["within"][e]["n"] for e in ids])
    rng = np.random.Generator(np.random.PCG64(10101))
    draw = rng.integers(0, len(ids), size=(5000, len(ids)))
    den = counts[draw].sum(axis=1)
    result = {}
    for m in ("base", "shuffle", "availability"):
        diff = np.array(
            [by["within"][e]["tolerant"] - by[m][e]["tolerant"] for e in ids]
        )
        samples = (counts * diff)[draw].sum(axis=1) / den
        wins = sum(
            1
            for fold in folds
            if fold["within"]["lexical"]["n"]
            and fold["within"]["lexical"]["tolerant"] > fold[m]["lexical"]["tolerant"]
        )
        result[m] = {
            "delta": float(np.average(diff, weights=counts)),
            "percentiles": np.quantile(samples, [0.025, 0.975]).tolist(),
            "folds_won": wins,
        }
    consistent = result["base"]["folds_won"] >= 4 and all(
        rec["percentiles"][0] > 0 for rec in result.values()
    )
    return {"within_minus": result, "consistent": consistent}


def load_train(csv, training, root, vocab):
    tasks = jobs(csv, training)
    records = json.loads((root / "through-6744.json").read_bytes())
    if sha(vocab.read_bytes()) != VOCAB:
        raise ValueError("wrong fixed TRAIN vocabulary")
    words = json.loads(vocab.read_bytes())
    rows = [r for r, _ in tasks]
    episode = np.array([r["video_ref"] for r in rows])
    if len(set(episode)) != 50:
        raise ValueError("wrong TRAIN episodes")
    keys = np.array([key(r) for r in rows])
    durations = np.array([seconds(r) for r in rows])
    folds = partition(episode)
    pair = [
        pair_indices(episode[folds == k], durations[folds == k], keys[folds == k])
        for k in range(FOLDS)
    ]
    data = []
    for (r, h), rec in zip(tasks, records, strict=True):
        x = verified(root / "train" / (key(r) + ".npz"), r, h)
        if rec != {
            "key": key(r),
            "pose": h,
            "frames": int(r["n_frames"]),
            "samples": len(x),
            "x_sha": sha(x.tobytes()),
            "episode": sha(r["video_ref"].encode()),
        }:
            raise ValueError("pose manifest mismatch")
        data.append(features(x, seconds(r)))
    if words != concepts(rows):
        raise ValueError("vocabulary differs from TRAIN")
    x, control = [np.asarray(a, dtype=np.float64) for a in zip(*data, strict=True)]
    y = targets(rows, words).numpy().astype(np.float64)
    return x, control, y, episode, keys, durations, folds, pair


def run(csv, training, root, vocab, out):
    protocol = PROTOCOL.read_bytes()
    out.mkdir(exist_ok=True, parents=True)
    (out / "protocol.md").write_bytes(protocol)
    x, control, y, episode, keys, durations, folds, pairs = load_train(
        csv, training, root, vocab
    )
    oof = {name: np.zeros_like(y) for name in MODELS}
    scores, pooled, files = [], [], {}
    for fold, pair in enumerate(pairs):
        train = folds != fold
        hold = np.flatnonzero(~train)
        if set(episode[train]).intersection(episode[hold]):
            raise ValueError("episode overlap")
        model = predict(x[train], control[train], y[train], episode[train], fold)
        z = model(x[hold], control[hold])
        for name in MODELS:
            oof[name][hold] = z[name]
        pooled.append(hold[pair])
        path = out / f"fold-{fold}.npz"
        np.savez(
            path,
            key=keys[hold],
            episode=[sha(e.encode()) for e in episode[hold]],
            seconds=durations[hold],
            pairs=pair,
            y=y[hold].astype(np.uint8),
            **z,
        )
        files[path.name] = sha(path.read_bytes())
        scores.append(metrics(y[hold], z, episode[hold], pair))
    matched = np.concatenate(pooled)
    total = metrics(y, oof, episode, matched)
    result = {
        "sha256": {
            "protocol": sha(protocol),
            "vocabulary": VOCAB,
            "manifest": sha(training.read_bytes()),
            "poses": sha((root / "through-6744.json").read_bytes()),
            "module": sha(Path(__file__).read_bytes()),
            "predictions": files,
        },
        "clips": len(y),
        "episodes": len(set(episode)),
        "pairs": len(matched),
        "folds": scores,
        "total": total,
        **contrasts(total, scores),
    }
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "clips": len(y),
                "pairs": len(matched),
                "n": total["within"]["lexical"]["n"],
                "tolerant": {
                    name: [rec[k]["tolerant"] for k in ("lexical", "neg", "q")]
                    for name, rec in total.items()
                },
                "within_minus": result["within_minus"],
                "consistent": result["consistent"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("csv", "training", "root", "vocab", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
