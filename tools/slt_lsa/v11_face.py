"""TRAIN-only diagnostic for local face dynamics on held broadcasts."""

import argparse
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from .corpus import key, sha
from .transfer import digest
from .v6_data import labels, seconds
from .v6_score import load
from .v8_data import jobs, verified
from .v9_data import save
from .v10_within import pair_indices, partition
from .v11_text_score import CATALOG
from .v11_vision import CLOSURE, observations

PROTOCOL = Path(__file__).resolve().parents[2] / "research" / "SLT_V11_FACE.md"
SEED = 61112
NAMES = ("base", "extended", "availability", "permuted", "scrambled", "alone")


def geometry(x):
    """Nose, brow gap, eyelids, mouth and eye axis. FACE indices in visual.py."""
    face = x[:, 118:202].astype(np.float64).reshape(len(x), 42, 2)
    visible = x[:, 463:505].astype(bool)
    used = [0, 7, 25, 17, 35, 22, 39, 20, 38, 4, 5, 11, 29]
    axis = face[:, 25] - face[:, 7]
    scale = np.linalg.norm(axis, axis=1)
    ok = visible[:, used].all(1) & (scale > 0.1)
    axis = axis / np.maximum(scale[:, None], 0.1)
    vertical = np.column_stack((-axis[:, 1], axis[:, 0]))
    center = (face[:, 25] + face[:, 7]) / 2
    p = (face - center[:, None, :]) / np.maximum(scale, 0.1)[:, None, None]

    def along(i, j):
        return ((p[:, i] - p[:, j]) * vertical).sum(1)

    data = np.column_stack(
        (
            (p[:, 0] * axis).sum(1),
            (p[:, 0] * vertical).sum(1),
            along(22, 17),
            along(39, 35),
            along(20, 22),
            along(38, 39),
            along(5, 4),
            ((p[:, 29] - p[:, 11]) * axis).sum(1),
            axis[:, 1],
        )
    )
    data[~ok] = 0
    return data, ok


def motion(v, ok):
    """Pooled changes and reversals over contiguous valid windows."""
    prefix = np.r_[0, np.cumsum(~ok)]
    result = []
    for lag in (1, 2, 4, 8):
        steps = v[lag:] - v[:-lag]
        valid = (prefix[lag + 1 :] - prefix[: -(lag + 1)]) == 0
        values = np.abs(steps[valid])
        both = valid[lag:] & valid[:-lag]
        x, y = steps[lag:][both], steps[:-lag][both]
        turn = np.where(x * y < 0, np.minimum(np.abs(x), np.abs(y)), 0)
        for a in (values, turn):
            result.extend(
                (a.mean(0), a.max(0)) if len(a) else (np.zeros(v.shape[1]),) * 2
            )
    return np.concatenate(result)


def extract(a, tasks):
    if digest(a.poses / "through-6744.json") != CLOSURE:
        raise ValueError("wrong pose manifest")
    closure = load(a.poses / "through-6744.json")
    rng = np.random.default_rng(SEED)
    records = []
    for (r, h), q in zip(tasks, closure, strict=True):
        k = key(r)
        x = verified(a.poses / "train" / (k + ".npz"), r, h)
        if q["key"] != k or q["x_sha"] != sha(x.tobytes()):
            raise ValueError("pose mismatch")
        base, control = observations(x)
        v, ok = geometry(x)
        alt = v.copy()
        alt[ok] = rng.permutation(v[ok], axis=0)
        records.append((base, control, motion(v, ok), motion(alt, ok)))
    return {
        k: np.stack(col)
        for k, col in zip(
            ("base", "availability", "local", "shuffled"),
            zip(*records, strict=True),
            strict=True,
        )
    }


def ridge(x, y, train):
    m, s = x[train].mean(0), np.maximum(x[train].std(0), 1e-4)
    u = (x - m) / s
    a = u[train]
    b = y[train]
    gram = a.T @ a
    gram.flat[:: len(gram) + 1] += 0.1 * len(a)
    return u[~train] @ np.linalg.solve(gram, a.T @ (b - b.mean(0))) + b.mean(0)


def predict(d, y, ep, fold):
    base = d["base"]
    arms = {
        "base": base,
        "extended": np.column_stack((base, d["local"])),
        "availability": d["availability"],
        "scrambled": np.column_stack((base, d["shuffled"])),
        "alone": d["local"],
    }
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(ep))
    for e in np.unique(ep):
        idx[ep == e] = rng.permutation(idx[ep == e])
    out = {k: np.full_like(y, np.nan, dtype=float) for k in NAMES}
    for k in range(5):
        test = fold == k
        if set(ep[test]) & set(ep[~test]):
            raise ValueError("broadcast overlap")
        for name, x in arms.items():
            if name == "extended":
                real, perm = np.split(ridge(x, np.c_[y, y[idx]], ~test), 2, axis=1)
                out[name][test] = real
                out["permuted"][test] = perm
            else:
                out[name][test] = ridge(x, y, ~test)
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("missing votes")
    return out


def score(pairs, y, out, ep, fold, j):
    i, k = pairs.T
    diff = y[i, j] - y[k, j]
    idx = diff != 0
    g = ep[i][idx]
    votes = []
    for name in NAMES:
        margin = ((out[name][i, j] - out[name][k, j]) * diff)[idx]
        votes.append(np.where(np.abs(margin) <= 1e-8, 0.5, (margin > 0).astype(float)))
    values = np.column_stack(votes)

    def rates(mask):
        if not mask.any():
            return None
        return dict(zip(NAMES, values[mask].mean(0).tolist(), strict=True))

    if not len(values):
        return {"n": 0, "passed": False}
    groups = np.unique(g)
    count = np.array([(g == e).sum() for e in groups])
    gain = values[:, 1] - values[:, 0]
    sums = np.array([gain[g == e].sum() for e in groups])
    draw = np.random.default_rng(SEED).integers(
        0, len(groups), size=(5000, len(groups))
    )
    ci = np.quantile(sums[draw].sum(1) / count[draw].sum(1), [0.025, 0.975]).tolist()
    rates_all = rates(np.ones(len(g), bool))
    x = rates_all["extended"]
    checks = {
        "support": len(g) >= 60 and len(groups) >= 10,
        "absolute": x >= 0.55,
        "gain": x - rates_all["base"] >= 0.03,
        "controls": x
        > max(rates_all[k] for k in ("availability", "permuted", "scrambled")),
        "interval": ci[0] > 0,
    }
    return {
        "n": len(g),
        "episodes": len(groups),
        "score": rates_all,
        "delta": float(gain.mean()),
        "interval": ci,
        "by_fold": [rates(fold[i][idx] == f) for f in range(5)],
        "by_episode": {
            sha(str(e).encode()): {
                "n": int((g == e).sum()),
                "scores": rates(g == e),
                "without": rates(g != e),
            }
            for e in groups
        },
        "checks": {k: bool(v) for k, v in checks.items()},
        "passed": bool(all(checks.values())),
    }


def run(a):
    if digest(a.csv) != CATALOG:
        raise ValueError("unknown catalog")
    tasks = jobs(a.csv, a.training)
    rows = [r for r, h in tasks]
    keys = [key(r) for r in rows]
    ep = np.array([r["video_ref"] for r in rows])
    fold = partition(ep)
    pairs = pair_indices(ep, [seconds(r) for r in rows], keys)
    y = np.array([labels(r["text"]) for r in rows], dtype=float)
    if not a.check:
        a.out.mkdir(exist_ok=True, parents=True)
    path = a.out / "features.safetensors"
    if a.check and not all(
        (a.out / k).is_file()
        for k in ("features.safetensors", "scores.json", "result.json")
    ):
        raise ValueError("missing record")
    if a.poses:
        data = extract(a, tasks)
        if path.exists():
            prev = load_file(str(path))
            if any(not np.array_equal(v, prev[k]) for k, v in data.items()):
                raise ValueError("feature drift")
        else:
            save_file(data, str(path))
    d = load_file(str(path))
    out = predict(d, y, ep, fold)
    # Round only the saved scores, before both the primary count and the replay.
    out = {k: np.round(v, 10) for k, v in out.items()}
    packet = a.out / "scores.json"
    save(
        packet,
        {
            "keys": keys,
            "fold": fold.tolist(),
            "pairs": pairs.tolist(),
            "labels": y.tolist(),
            "scores": {k: v.tolist() for k, v in out.items()},
        },
    )
    summary = {
        "protocol": digest(PROTOCOL),
        "features": digest(path),
        "scores": digest(packet),
        "release": False,
        "pairs": len(pairs),
    }
    for j, k in enumerate(("negative", "question")):
        summary[k] = score(pairs, y, out, ep, fold, j)
        print(
            k,
            {
                key: v
                for key, v in summary[k].items()
                if key not in ("by_episode", "by_fold")
            },
            flush=True,
        )
    save(a.out / "result.json", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("csv", "training", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--poses", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not a.check and not a.poses:
        p.error("new runs require verified --poses")
    run(a)


if __name__ == "__main__":
    main()
