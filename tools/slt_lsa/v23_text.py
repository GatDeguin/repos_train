"""Free token generation from one normalized pose track. Research only.

Fit on one isolated training subset. No time, reference, video key or list of
candidate sentences is part of the inference interface.
"""

import json
import re
import unicodedata
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve1d
from scipy.spatial.distance import cdist, pdist

from .v17_features import track
from .v22_features import arms

SEED = 2307
STEPS = 32
BEAM = 24
RIDGE = 0.30
PARTS = {"shape": 0.22, "motion": 0.38, "path": 0.40}
TOKEN = re.compile(r"\w+|[¿?]")


def tokens(text):
    return TOKEN.findall(unicodedata.normalize("NFC", text).lower())


def _clock(x):
    if (
        x.ndim != 2
        or x.shape[1] != 505
        or len(x) < 24
        or not np.isfinite(x).all()
        or not np.isin(x[:, 404:505], [0, 1]).all()
    ):
        raise ValueError("expected one finite compact track with binary masks")
    x = np.ascontiguousarray(x)
    a = np.column_stack([arms(x), track(x)])
    # Sample first, then estimate velocities and reversals in phase coordinates.
    t = np.linspace(0, len(x) - 1, STEPS)
    j = np.floor(t).astype(int)
    u = (t - j)[:, None]
    b = a[j]
    c = a[np.ceil(t).astype(int)]
    z = (1 - u) * b + u * c
    good = np.isfinite(z)

    def blur(v):
        return convolve1d(
            v.astype(float), np.array([1.0, 2.0, 1.0]) * 0.25, axis=0, mode="nearest"
        )

    mass = blur(good)
    return np.where(mass >= 0.5, blur(np.where(good, z, 0.0)) / mass.clip(0.5), np.nan)


def _mean(x, axis):
    ok = np.isfinite(x)
    return np.where(ok, x, 0.0).sum(axis) / ok.sum(axis).clip(1)


def _pool(x):
    mu = _mean(x, 0)
    centered = x - mu
    std = np.sqrt(_mean(centered**2, 0))
    d = np.diff(x, axis=0)
    speed = _mean(abs(d), 0)
    left, right = d[:-1], d[1:]
    reversal = np.where(
        np.isfinite(left + right),
        np.where(left * right < 0, np.minimum(abs(left), abs(right)), 0.0),
        np.nan,
    )
    # Four local velocity profiles, plus signed directional displacement.
    diff = x[2:] - x[:-2]
    diff[~np.isfinite(x[1:-1])] = np.nan
    return {
        "shape": np.stack([mu, std]),
        "motion": np.vstack(
            [
                speed,
                _mean(reversal, 0),
                _mean(np.abs(np.diff(d, axis=0)), 0),
                _mean(abs(diff).reshape(5, 6, -1), 1),
            ]
        ),
        "path": np.vstack(
            [_mean(centered.reshape(8, 4, -1), 1), _mean(diff.reshape(5, 6, -1), 1)]
        ),
    }


def _features(x):
    return _pool(_clock(x))


def _weight(x):
    # Keep arms, head/face and fingers at comparable scales across different widths.
    parts = [
        x[..., lo:hi] * np.sqrt(w / (hi - lo))
        for lo, hi, w in ((0, 16, 0.4), (16, 30, 0.25), (30, 88, 0.35))
    ]
    return np.concatenate(parts, axis=-1).reshape(len(x), -1).astype("f")


def _distance(a, b):
    return cdist(a, b, "sqeuclidean")


def _encode(rows, stats, fit=False):
    k = None
    for key, weight in PARTS.items():
        x = np.stack([r[key] for r in rows])
        if fit:
            stats[key + "_mu"] = x.mean(0)
            stats[key + "_sd"] = x.std(0).clip(0.0001)
        z = _weight(((x - stats[key + "_mu"]) / stats[key + "_sd"]).clip(-4, 4))
        if fit:
            stats[key + "_fit"] = z
            stats[key + "_width"] = max(float(np.median(pdist(z, "sqeuclidean"))), 1e-5)
        dist = _distance(z, stats[key + "_fit"])
        q = weight * np.exp(-dist / stats[key + "_width"])
        k = q if k is None else k + q
    return k


def _targets(seqs, vocab):
    n = len(seqs)
    table = {w: i for i, w in enumerate(vocab)}
    labels = np.zeros((n, 3, len(vocab)))
    transitions = []
    counts = np.zeros(len(vocab))
    for i, s in enumerate(seqs):
        ix = [table[w] for w in s]
        labels[i, 0, ix] = 1.0
        labels[i, 1, ix[0]] = 1.0
        labels[i, 2, ix[-1]] = 1.0
        np.add.at(counts, ix, 1.0)
        transitions.extend(pairwise(ix))
    edges, amount = np.unique(
        np.array(transitions, dtype=int).reshape(-1, 2), axis=0, return_counts=True
    )
    size = np.array([len(s) for s in seqs], dtype=float)
    return np.column_stack([np.log(size), labels.reshape(n, -1)]), counts, edges, amount


def _scale(y):
    mass = np.exp(-0.5 * y[:, 0])
    return mass / mass.mean()


def _seal(config):
    return sha256(
        json.dumps(config, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def fit(xs, texts, path):
    """Fit lexical, boundary and length regressors with a free intercept."""
    if len(xs) != len(texts) or len(xs) < 2:
        raise ValueError("at least two paired sequences required")
    seqs = [tokens(t) for t in texts]
    if not all(seqs):
        raise ValueError("empty transcript")
    vocab = sorted({w for s in seqs for w in s})
    stats = {}
    gram = _encode([_features(x) for x in xs], stats, True)
    y, counts, edges, amount = _targets(seqs, vocab)
    # Solve the shared dual system once. Zero-sum coefficients leave the
    # intercept unpenalized and independent of held-out track statistics.
    n = len(xs)
    m = np.ones((n + 1, n + 1))
    m[:-1, :-1] = gram + np.diag(RIDGE / _scale(y))
    m[-1, -1] = 0.0
    sol = np.linalg.solve(m, np.vstack([y, np.zeros((1, y.shape[1]))]))
    if not np.isfinite(sol).all():
        raise ValueError("invalid regression")
    conf = {
        "version": 1,
        "release": False,
        "seed": SEED,
        "vocab": vocab,
        "limit": max(map(len, seqs)),
        "examples": n,
    }
    stats.update(
        coeff=sol[:-1].astype("f2"),
        intercept=sol[-1],
        prior=y[:, 1:].mean(0).reshape(3, -1),
        counts=counts,
        edges=edges,
        amount=amount,
        config=_seal(conf),
    )
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError(path)
    weights = path / "state.npz"
    np.savez_compressed(weights, **stats)
    conf["weights"] = sha256(weights.read_bytes()).hexdigest()
    (path / "config.json").write_text(
        json.dumps(conf, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )


def _logits(estimated, prior):
    # Stabilize the variance for rare tokens. Values are scores, not calibrated
    # probabilities. The language model never sees reference sequences.
    diff = (estimated - prior) / np.sqrt(prior * (1.0 - prior) + 0.01)
    return 0.48 * np.log(prior + 0.002) + 2.6 * np.arcsinh(2 * diff)


class Decoder:
    def __init__(self, conf, stats):
        if (
            conf["version"] != 1
            or conf["seed"] != SEED
            or conf["release"] is not False
            or str(stats["config"]) != _seal(conf)
        ):
            raise ValueError("incompatible model")
        self.vocab = conf["vocab"]
        self.limit = conf["limit"]
        self.stats = stats
        self.stats["coeff"] = stats["coeff"].astype("f")
        prior = stats["counts"] / stats["counts"].sum()
        transition = np.zeros((len(prior), len(prior)), dtype="f")
        a, b = stats["edges"].T
        transition[a, b] = stats["amount"]
        prob = (transition + 2 * prior) / (transition.sum(1)[:, None] + 2)
        self.adj = (0.50 * (np.log(prob) - 0.65 * np.log(prior))).astype("f")

    def estimate(self, x):
        gram = _encode([_features(x)], self.stats)
        return self.stats["intercept"] + gram[0].astype("f") @ self.stats["coeff"]

    def generate(self, vec):
        size = int(np.rint(np.exp(np.clip(vec[0], 0.0, np.log(self.limit)))))
        lexical, start, end = _logits(vec[1:].reshape(3, -1), self.stats["prior"])
        paths = np.empty((1, 0), dtype=int)
        val = np.zeros(1)
        width = len(lexical)
        for step in range(size):
            z = val[:, None] + lexical[None, :]
            if step == 0:
                z += 0.95 * start
            else:
                z += self.adj[paths[:, -1]]
                z[np.arange(len(z)), paths[:, -1]] -= 2.4
                np.add.at(z, (np.repeat(np.arange(len(z)), step), paths.ravel()), -1.55)
            if step == size - 1:
                z += 0.95 * end
            order = np.argsort(-z.ravel(), kind="stable")[:BEAM]
            paths = np.column_stack([paths[order // width], order % width])
            val = z.ravel()[order]
        return (
            " ".join(self.vocab[t] for t in paths[0])
            .replace("¿ ", "¿")
            .replace(" ?", "?")
        )

    def predict(self, xs):
        return [self.generate(self.estimate(x)) for x in xs]


def load(path):
    path = Path(path)
    cfg = json.loads((path / "config.json").read_bytes())
    weights = path / "state.npz"
    if cfg.pop("weights") != sha256(weights.read_bytes()).hexdigest():
        raise ValueError("changed model")
    with np.load(weights, allow_pickle=False) as f:
        stats = {k: f[k] for k in f.files}
    return Decoder(cfg, stats)


def load_group(root, group):
    """The caller chooses an excluded group. Prediction itself uses poses only."""
    return load(Path(root) / "open23" / "models" / str(group))
