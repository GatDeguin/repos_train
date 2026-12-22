"""Sequence similarity, cross-source calibration and Spanish token prediction."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

from .v26_data import verify
from .v26_model import Kernel, describe, groups


def curves(x):
    """Frame representations in shoulder and hand coordinates. No text or RGB."""
    parts = []
    for i, q in enumerate(groups(x)):
        y = q.astype(float).copy()
        if i == 1:
            h = y.reshape(32, 2, -1)
            h[h[:, :, -1] < 0.5] = np.nan
            y = h.reshape(32, -1)
        good = np.isfinite(y)
        bad = ~good
        for j in np.flatnonzero(bad.any(0)):
            a = np.where(good[:, j])[0]
            y[:, j] = np.interp(np.arange(32), a, y[a, j]) if len(a) else 0
        z = gaussian_filter1d(y.clip(-3, 3), 0.75, axis=0)
        parts.append(z)
    return parts


def dist(a, b):
    """Soft local alignment with a penalty for phase offsets over four samples."""
    t = np.arange(32)
    delta = (t[:, None] - t[None, :]) ** 2 / 48
    w = np.exp(-delta)

    def center(x):
        return x - x.mean(0)

    raw = []
    for x, y in zip(a, b, strict=True):
        for p, q in [
            (x, y),
            (center(x), center(y)),
            (np.gradient(x, axis=0), np.gradient(y, axis=0)),
        ]:
            d = cdist(p, q, "sqeuclidean")
            raw.append(
                (
                    np.sqrt(((d * w).sum() / w.sum())),
                    float(
                        (
                            np.min(d + delta * (d.mean() + 1e-6), axis=1).mean()
                            + np.min(d + delta * (d.mean() + 1e-6), axis=0).mean()
                        )
                        * 0.5
                    ),
                )
            )
    return np.ravel(raw)


class Metric:
    def __init__(self, tracks, seconds, kind):
        self.kind = kind
        self.base = Kernel(
            [
                describe(x, "motion" if kind == "align" else kind, d)
                for x, d in zip(tracks, seconds, strict=True)
            ]
        )
        self.centers = np.stack(tracks)
        if kind == "align":
            self.ref = [curves(x) for x in tracks]
            h = np.stack(
                [dist(x, y) for j, x in enumerate(self.ref) for y in self.ref[:j]]
            )
            self.scale = np.maximum(np.median(h, 0), 1e-6)
            self.weight = np.einsum(
                "i,j,k->ijk", [0.54, 0.37, 0.09], [0.50, 0.24, 0.26], [0.20, 0.80]
            ).ravel()

    def row(self, x, d=None):
        a = self.base.matrix(
            [describe(x, "motion" if self.kind == "align" else self.kind, d)]
        )[0]
        if self.kind == "align":
            f = curves(x)
            u = np.stack([dist(f, y) for y in self.ref]) / self.scale
            a = 0.28 * a + 0.72 * (np.exp(-1.45 * u) @ self.weight)
        return a

    def arrays(self):
        return {
            **self.base.arrays(),
            "centers": self.centers,
            **(
                {"scale": self.scale, "weight": self.weight}
                if self.kind == "align"
                else {}
            ),
        }


def solve(g, target, lam=0.13):
    n = len(g)
    m = np.ones((n + 1, n + 1))
    m[:n, :n] = (g + g.T) * 0.5 + np.eye(n) * lam
    m[n, n] = 0
    return np.linalg.solve(m, np.vstack([target, np.zeros((1, target.shape[1]))]))


def design(labels):
    vocab = [sorted(set(q)) for q in zip(*labels, strict=True)]
    y = np.column_stack(
        [
            np.eye(len(row))[[row.index(x[i]) for x in labels]]
            for i, row in enumerate(vocab)
        ]
    )
    return vocab, y


def score(q, vocab):
    rows = np.split(q, np.cumsum(list(map(len, vocab)))[:-1])
    return [
        {k: float(v) for k, v in zip(keys, values, strict=True)}
        for keys, values in zip(vocab, rows, strict=True)
    ]


def best(x):
    return max(x, key=x.get)


def calibration(g, y, groups_):
    """Train acceptance threshold on out-of-episode predictions from training only."""
    z = np.zeros(len(y))
    for label in sorted(set(groups_)):
        hold = np.array(groups_) == label
        train = ~hold
        coef = solve(g[train][:, train], y[train, None])
        z[hold] = (
            np.column_stack([g[hold][:, train], np.ones(hold.sum())]) @ coef
        ).ravel()
    candidates = np.unique(z)
    cuts = [
        float(x)
        for x in np.r_[
            candidates[0] - 0.001,
            (candidates[1:] + candidates[:-1]) / 2,
            candidates[-1] + 0.001,
        ]
    ]

    def obj(t):
        correct = np.mean(z[y == 1] >= t)
        risk = np.mean(z[y == 0] >= t)
        return (correct - 2 * risk, correct, -risk, t)

    return max(cuts, key=obj), z


class Translator:
    """A ridge readout per position and an independent presence score."""

    def __init__(self, xs, seconds, utterances, tasks, sources, kind="align"):
        verify(set(tasks) == {"", "a", "b"})
        self.metric = Metric(xs, seconds, kind)
        g = np.stack([self.metric.row(x, t) for x, t in zip(xs, seconds, strict=True)])
        self.pos = np.flatnonzero(tasks)
        self.pos = self.pos.astype(int)
        y = np.array([float(bool(j)) for j in tasks])
        self.cut, self.cross = calibration(g, y, sources)
        self.gate = solve(g, y[:, None])
        text = [utterances[j] for j in self.pos]
        self.text = text
        n = max(len(q.split()) for q in text) + 1
        rows = [[tasks[j]] + (utterances[j].split() + [""] * n)[:n] for j in self.pos]
        self.vocab, a = design(rows)
        self.words = solve(g[self.pos][:, self.pos], a)
        self.conf = solve(g, np.eye(3)[[["", "a", "b"].index(u) for u in tasks]])
        self.anchors = np.array(tasks)
        self.lexicon = sorted(set(text))

    def predict(self, x, d=None):
        g = self.metric.row(x, d)
        w = np.r_[g[self.pos], 1.0] @ self.words
        cats, *v = score(w, self.vocab)
        out = []
        for row in v:
            word = best(row)
            if not word:
                break
            out.append(word)
        idx = np.argmax(g[self.pos])
        q = float((np.r_[g, 1.0] @ self.gate)[0])
        cf = np.r_[g, 1.0] @ self.conf
        return {
            "job": best(cats),
            "margin": float(cats["a"] - cats["b"]),
            "gate": q,
            "cut": self.cut,
            "open": q >= self.cut,
            "words": " ".join(out),
            "nearest": self.text[idx],
            "direct": bool(cf[1:].max() > cf[0]),
            "confidence": float(max(cats.values())),
            "similarities": g.tolist(),
        }

    def state(self):
        return {
            "cut": self.cut,
            "vocabulary": self.vocab,
            "positive_text": self.text,
        }, dict(
            **self.metric.arrays(),
            gate=self.gate,
            cross=self.cross,
            words=self.words,
            positive=self.pos,
            confidence=self.conf,
        )
