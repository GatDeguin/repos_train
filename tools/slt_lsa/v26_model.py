"""Relative pose dynamics, token regression and a separate two-fragment diagnostic."""

import numpy as np
from scipy.spatial.distance import cdist

from .v17_features import track
from .v22_features import arms
from .v24_motion import block
from .v26_data import verify


def groups(x):
    verify(x.shape == (32, 505) and np.isfinite(x).all(), "bad input")
    a = arms(x)
    p = a[:, 6:10].reshape(-1, 2, 2)
    rel = p - a[:, None, :2]
    between = p[:, 0] - p[:, 1]
    w = np.column_stack(
        [
            p.reshape(32, -1),
            rel.reshape(32, -1),
            between,
            np.abs(between),
            np.linalg.norm(between, axis=1),
        ]
    )
    face = track(x)[:, :14]
    hand = block(x).reshape(32, -1)
    return [w, hand, face]


def describe(x, kind="motion", seconds=None):
    if kind == "duration":
        verify(seconds is not None and seconds > 0)
        return [np.array([float(seconds)])]
    if kind == "mask":
        m = x[:, 404:].astype("f")
        return [np.r_[m.mean(0), m.reshape(4, 8, -1).mean(1).ravel()]]
    verify(kind in ["motion", "unordered", "frequency"])
    if kind == "frequency":
        return [np.zeros(1)]
    out = []
    for a in groups(x):
        # Fill invisible points only from the same example; leave missing hands neutral.
        a = np.where(np.isfinite(a), a, np.nan)
        good = np.isfinite(a)
        mu = np.nansum(a, 0) / good.sum(0).clip(1)
        z = np.where(good, a, mu).clip(-4, 4)
        stats = np.r_[z.mean(0), z.std(0), np.quantile(z, [0.12, 0.88], axis=0).ravel()]
        if kind == "unordered":
            out.append(stats)
            continue
        windows = z.reshape(4, 8, -1).mean(1)
        step = z[3:] - z[:-3]
        vel = np.r_[
            np.abs(step).mean(0),
            np.diff(windows, axis=0).ravel(),
            (z[-8:] - z[:8]).mean(0),
        ]
        out.extend([stats, (windows - windows.mean(0)).ravel(), vel])
    return out


class Kernel:
    def __init__(self, rows):
        self.ref = [np.stack(t) for t in zip(*rows, strict=True)]
        self.width = []
        for a in self.ref:
            q = cdist(a, a, "sqeuclidean")
            self.width.append(
                max(float(np.median(q[np.triu_indices(len(q), 1)])), 1e-7)
            )
        self.weights = {
            1: [1.0],
            3: [0.46, 0.34, 0.20],
            9: np.outer([0.46, 0.34, 0.20], [0.38, 0.32, 0.30]).ravel(),
        }[len(self.ref)]

    def matrix(self, rows):
        out = np.zeros((len(rows), len(self.ref[0])))
        for a, q, w, h in zip(
            self.ref, zip(*rows, strict=True), self.weights, self.width, strict=True
        ):
            d = cdist(np.stack(q), a, "sqeuclidean") / h
            out += w * (0.5 * np.exp(-0.55 * d) + 0.5 * np.exp(-2 * d))
        return out

    def arrays(self):
        return {
            "width": np.array(self.width),
            "weights": np.array(self.weights),
            **{f"block{i}": a for i, a in enumerate(self.ref)},
        }


class Regression:
    def __init__(self, rows, categories):
        n = len(rows)
        verify(n > 1 and n == len(categories))
        self.vocab = [sorted(set(col)) for col in zip(*categories, strict=True)]
        y = np.column_stack(
            [
                np.eye(len(names))[[names.index(seq[i]) for seq in categories]]
                for i, names in enumerate(self.vocab)
            ]
        )
        self.k = Kernel(rows)
        g = self.k.matrix(rows)
        mat = np.ones((n + 1, n + 1))
        mat[:n, :n] = g + np.eye(n) * 0.28
        mat[-1, -1] = 0
        self.coef = np.linalg.solve(mat, np.vstack([y, np.zeros((1, y.shape[1]))]))

    def score(self, row):
        q = np.r_[self.k.matrix([row])[0], 1.0] @ self.coef
        parts = np.split(q, np.cumsum([len(v) for v in self.vocab])[:-1])
        return [
            dict(zip(names, a.tolist(), strict=True))
            for names, a in zip(self.vocab, parts, strict=True)
        ]

    def arrays(self):
        return {**self.k.arrays(), "coef": self.coef}


def winner(q):
    return max(q, key=q.get)


def margin(q, label):
    return q[label] - max(v for w, v in q.items() if w != label)


def suffixes(refs):
    texts = [s.split() for s in refs]
    maxlen = max(map(len, texts))
    return [list(reversed(q)) + [""] * (maxlen + 1 - len(q)) for q in texts]


class Reader:
    def __init__(self, examples, attributes, kind="motion"):
        self.kind = kind
        reps = [describe(x, kind, d) for x, d, _ in examples]
        labels = [s for _, _, s in examples]
        r = suffixes(labels)
        self.word = Regression(reps, r)
        self.part = Regression(reps, [[" ".join(s.split()[:-1])] for s in labels])
        self.size = Regression(
            reps + [describe(x, kind, d) for x, d, _ in attributes],
            [[z[0]] for z in r] + [[s] for _, _, s in attributes],
        )

    def predict(self, x, duration=None):
        rep = describe(x, self.kind, duration)
        s = self.size.score(rep)[0]
        a = self.part.score(rep)[0]
        q = self.word.score(rep)

        def generate(z):
            u = []
            for row in z:
                w = winner(row)
                if not w:
                    break
                u.append(w)
            return " ".join(reversed(u))

        return {
            "free": generate([s] + q[1:]),
            "six": generate(q),
            "composed": winner(a) + " " + winner(s),
            "scores": s,
            "prefix": a,
        }

    def state(self):
        parts = {"word": self.word, "prefix": self.part, "size": self.size}
        return (
            {k: v.vocab for k, v in parts.items()},
            {
                k + "." + key: w
                for k, obj in parts.items()
                for key, w in obj.arrays().items()
            },
        )


def hide(x, span):
    a, b = span
    verify(0 <= a < b <= len(x), "bounds")
    idx = np.r_[11, 12, 17:59]
    y = x.copy()
    y[a:b, np.r_[2 * idx, 2 * idx + 1, 404 + idx]] = 0
    return y


def energy(x):
    a = np.nan_to_num(np.diff(arms(x)[:, 6:10], axis=0))
    return float(np.linalg.norm(a, axis=1).mean())


def locate(x, model):
    q = model.predict(x)["scores"]
    name = winner(q)

    def impact(i):
        row = describe(hide(x, (i, i + 8)))
        return margin(q, name) - margin(model.size.score(row)[0], name)

    drops = [impact(i) for i in range(25)]
    a = int(np.argmax(drops))
    measures = [energy(x[i : i + 8]) for i in range(25)]
    b = min(
        [i for i in range(25) if abs(i - a) >= 8],
        key=lambda i: (abs(measures[i] - measures[a]), i),
    )
    return {
        "mask_span": [a, a + 8],
        "mask_control": [b, b + 8],
        "drops": drops,
        "energy": [measures[a], measures[b]],
    }


def probes(x, info):
    a, b = info["mask_span"]
    idx = (a + b) // 2
    r = {
        "static": np.repeat(x[idx : idx + 1], 32, axis=0),
        "middle": np.repeat(x[16:17], 32, axis=0),
        "shuffled": x[np.random.default_rng(2601).permutation(32)],
        "reverse": x[::-1].copy(),
        "null": np.zeros_like(x),
    }
    for tag, (lo, hi) in [
        ("removed", info["mask_span"]),
        ("control", info["mask_control"]),
    ]:
        r[tag] = hide(x, (lo, hi))
        for name, v in [
            ("frozen", x[(lo + hi) // 2]),
            ("inverted", x[lo:hi][::-1]),
            ("mixed", x[lo:hi][np.random.default_rng(2602).permutation(hi - lo)]),
        ]:
            w = x.copy()
            w[lo:hi] = v
            r[tag + "_" + name] = w
    return r
