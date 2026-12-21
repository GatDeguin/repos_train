"""Frozen ridge detector of unordered Spanish event labels from sampled poses.

At prediction the only inputs are geometry, observation masks and the sample
clock. No reference sentence, group identifier, partner or text length is used.
"""

import argparse
import os
from collections import Counter, defaultdict
from pathlib import Path
from uuid import uuid4

import numpy as np
from safetensors.numpy import load_file, save_file

from .corpus import key, sha
from .transfer import digest
from .v6_score import load
from .v8_data import jobs, verified
from .v9_data import save
from .v10_within import features
from .v11_roles import ROLES

PROTOCOL = Path(__file__).resolve().parents[2] / "research/SLT_V11_VISION.md"
CLOSURE = "d873a23b230ea5b379d0d93e275baa16402a34438fd1479741b07ef45113b797"
EVENTS = "85c38207997d1b9a51095347977e39b6991dd11fcc7676dc9ed6006ba1932752"
SEED = 61111
SIZE = {"global": 505, "real": 865, "availability": 102}
MODES = ("real", "global", "availability", "permuted", "prior")
POINTS = [a + b for a in (17, 38) for b in (0, 4, 8, 12, 16, 20)] + [
    59 + i for i in (7, 25, 9, 30, 4, 5, 11, 29)
]


def observations(x):
    """Extract 16 Hz geometry from any packed stream with a 505-column prefix."""
    x = np.asarray(x)
    if x.ndim != 2 or not len(x) or x.shape[1] < 505:
        raise ValueError("expected nonempty packed pose")
    n = len(x)
    visible = x[:, 404:505]
    if not ((visible == 0) | (visible == 1)).all():
        raise ValueError("nonbinary mask")
    ok = visible.astype(bool)
    pos = x[:, :202].astype(np.float32).reshape(n, 101, 2)
    pos[~ok] = 0
    if not np.isfinite(pos).all():
        raise ValueError("nonfinite pose")
    delta = (pos[1:] - pos[:-1]) * (ok[1:] & ok[:-1])[:, :, None]
    valid = np.zeros((n, 505), np.float32)
    valid[:, :202] = pos.reshape(n, 202)
    valid[:, 404:] = ok
    valid[1:, 202:404] = 2 * delta.reshape(n - 1, 202)
    feat, control = features(valid, n / 16)
    coarse = np.r_[feat, control[0]]
    small = pos[:, POINTS, :]
    mask = ok[:, POINTS]
    thirds = []
    for part in np.array_split(np.arange(n), 3):
        p, m = small[part], mask[part]
        joint = m[1:] & m[:-1]
        movement = np.diff(p, axis=0) * joint[:, :, None]
        denom = np.maximum(1, joint.sum(0))[:, None]
        thirds.extend(
            (
                p.sum(0) / np.maximum(1, m.sum(0))[:, None],
                movement.sum(0) / denom,
                np.abs(movement).sum(0) / denom,
            )
        )
    return np.r_[coarse, np.stack(thirds).ravel()], control


def matrix(xs):
    x, c = [
        np.asarray(col, dtype=np.float64)
        for col in zip(*(observations(v) for v in xs), strict=True)
    ]
    return {"real": x, "global": x[:, : SIZE["global"]], "availability": c}


def occurrences(events):
    seen = Counter()
    for w, r, _ in events:
        seen[w, r] += 1
        yield (w, r, seen[w, r])


def labels(events, episodes):
    if len(events) != len(episodes) or not events:
        raise ValueError("unaligned labels")
    counts = Counter()
    groups = defaultdict(set)
    heads = defaultdict(Counter)
    for seq, episode in zip(events, episodes, strict=True):
        if sorted(seq) != seq or any(not w or r not in ROLES[1:] for w, r, h in seq):
            raise ValueError("invalid event")
        for label in occurrences(seq):
            counts[label] += 1
            groups[label].add(episode)
        for w, r, h in seq:
            heads[w, r][h] += 1
    tags = sorted(k for k in counts if counts[k] >= 5 and len(groups[k]) >= 2)
    if not tags:
        raise ValueError("no supported events")
    words = {w for w, r, i in tags}
    lex = []
    for w, r, i in tags:
        frequency = heads[w, r]
        choices = sorted(
            (h for h in frequency if not h or h in words),
            key=lambda h: (-frequency[h], h),
        )
        lex.append([w, r, i, choices])
    ix = {t: i for i, t in enumerate(tags)}
    y = np.zeros((len(events), len(tags) + 1), dtype=np.float64)
    for j, seq in enumerate(events):
        y[j, -1] = np.log1p(len(seq))
        for t in occurrences(seq):
            if t in ix:
                y[j, ix[t]] = 1.0
    return lex, y


def permutation(episodes):
    group = np.asarray(episodes)
    rng = np.random.Generator(np.random.PCG64(SEED))
    order = np.arange(len(group))
    for e in np.unique(group):
        ix = np.flatnonzero(group == e)
        order[ix] = rng.permutation(ix)
    return order


def fit(arrays, y, episodes):
    if len(episodes) != len(y) or not len(y):
        raise ValueError("bad training cohort")
    state = {"prior": y.mean(0)}
    centers = y - state["prior"]
    for mode in ("real", "global", "availability"):
        x = arrays[mode]
        mu = x.mean(0)
        sigma = x.std(0).clip(min=1e-4)
        state[mode + "_mu"] = mu
        state[mode + "_sigma"] = sigma
        u = (x - mu) / sigma
        gram = u.T @ u
        gram.flat[:: len(gram) + 1] += 0.1 * len(x)
        rhs = u.T @ centers
        if mode == "real":
            shuffled = u.T @ centers[permutation(episodes)]
            solution = np.linalg.solve(gram, np.concatenate((rhs, shuffled), axis=1))
            state[mode], state["permuted"] = np.split(solution, 2, axis=1)
        else:
            state[mode] = np.linalg.solve(gram, rhs)
    return {k: np.ascontiguousarray(v) for k, v in state.items()}


def decode(z, lex, prior):
    """Return canonical triples. A head can cite only a predicted word."""
    if len(z) != len(lex) + 1 or not np.isfinite(z).all():
        raise ValueError("invalid predictions")
    p = prior[:-1]
    score = (z[:-1] - 0.5 * p) / (0.5 + np.sqrt(p))
    count = int(np.rint(np.expm1(np.clip(z[-1], np.log(2), np.log(33)))))
    selected = [lex[j] for j in np.argsort(-score, kind="stable")[:count]]
    bag = Counter(w for w, _, _, _ in selected)
    triples = []
    for w, r, _, choices in selected:
        head = next((v for v in choices if not v or bag[v] > int(w == v)), "")
        triples.append([w, r, head])
    return sorted(triples)


class Vision:
    def __init__(self, root):
        root = Path(root)
        info = load(root / "model.json")
        path = root / "ridge.safetensors"
        if (
            info["version"] != 11
            or info["release"]
            or digest(path) != info["weights"]
            or digest(PROTOCOL) != info["protocol"]
            or digest(root / "inventory.json") != info["inventory"]
        ):
            raise ValueError("invalid vision model")
        if info["poses"] != CLOSURE or info["events"] != EVENTS:
            raise ValueError("wrong training record")
        self.config = info
        self.lex = load(root / "inventory.json")
        self.state = load_file(str(path))
        self.prior = self.state["prior"]
        if self.prior.shape != (len(self.lex) + 1,) or any(
            not np.isfinite(v).all() for v in self.state.values()
        ):
            raise ValueError("invalid ridge tensors")
        for m in MODES[:-1]:
            size = SIZE["real" if m == "permuted" else m]
            if self.state[m].shape != (size, len(self.prior)):
                raise ValueError("invalid ridge dimensions")

    def predict(self, xs, mode="real"):
        if mode not in MODES:
            raise ValueError("unknown detector")
        if not len(xs):
            return []
        if mode == "prior":
            z = np.broadcast_to(self.prior, (len(xs), len(self.prior)))
        else:
            m = "real" if mode == "permuted" else mode
            x = matrix(xs)[m]
            u = (x - self.state[m + "_mu"]) / self.state[m + "_sigma"]
            z = u @ self.state[mode] + self.prior
        return [decode(row, self.lex, self.prior) for row in z]


def train(a):
    if digest(a.events) != EVENTS or digest(a.poses / "through-6744.json") != CLOSURE:
        raise ValueError("wrong training data")
    tasks = jobs(a.csv, a.training)
    ids = [key(r) for r, _ in tasks]
    eps = [sha(r["video_ref"].encode()) for r, _ in tasks]
    obj = load(a.events)
    if set(ids) != set(obj) or len(set(eps)) != 50:
        raise ValueError("unexpected training cohort")
    events = [obj[k] for k in ids]
    lex, y = labels(events, eps)
    print("vocabulary", len(lex), "clips", len(ids), flush=True)
    closure = load(a.poses / "through-6744.json")
    probe = []

    def poses():
        for (r, h), rec, e, k in zip(tasks, closure, eps, ids, strict=True):
            x = verified(a.poses / "train" / (k + ".npz"), r, h)
            if rec != {
                "key": k,
                "pose": h,
                "episode": e,
                "samples": len(x),
                "frames": int(r["n_frames"]),
                "x_sha": sha(x.tobytes()),
            }:
                raise ValueError("pose manifest mismatch")
            if len(probe) < 24:
                probe.append(x)
            yield x

    arrays = matrix(poses())
    print("features", [(k, v.shape) for k, v in arrays.items()], flush=True)
    state = fit(arrays, y, eps)
    root = a.out
    root.mkdir(exist_ok=True, parents=True)
    path = root / "ridge.safetensors"
    if path.is_file():
        check = load_file(str(path))
        if check.keys() != state.keys() or any(
            not np.array_equal(check[k], v) for k, v in state.items()
        ):
            raise ValueError("weights differ")
    else:
        tmp = root / (uuid4().hex + ".part")
        try:
            save_file(state, str(tmp))
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    save(root / "inventory.json", lex)
    record = {
        "version": 11,
        "release": False,
        "weights": digest(path),
        "inventory": digest(root / "inventory.json"),
        "events": digest(a.events),
        "poses": CLOSURE,
        "training": digest(a.training),
        "protocol": digest(PROTOCOL),
        "modes": list(MODES),
        "seed": SEED,
        "features": SIZE,
        "examples": len(ids),
        "episodes": len(set(eps)),
        "tags": len(lex),
        "words": len({x[0] for x in lex}),
        "occurrences": sum(map(len, events)),
        "retained": int(y[:, :-1].sum()),
        "longer_than_cap": sum(len(q) > 32 for q in events),
    }
    save(root / "model.json", record)
    net = Vision(root)
    receipt = {}
    for mode in MODES:
        expected = net.predict(probe, mode)
        other = [
            out
            for start in range(0, len(probe), 7)
            for out in net.predict(probe[::-1][start : start + 7], mode)
        ][::-1]
        if expected != other:
            raise ValueError("inconsistent batch replay")
        receipt[mode] = sha(str(expected).encode())
    save(
        root / "replay.json",
        {"training_ids": ids[: len(probe)], "predictions": receipt},
    )
    print(record, "replayed", len(probe), flush=True)


def main():
    p = argparse.ArgumentParser()
    for name in ("csv", "training", "poses", "events", "out"):
        p.add_argument(name, type=Path)
    train(p.parse_args())


if __name__ == "__main__":
    main()
