"""Subsequence classifier with bag supervision, background normalization and two interleaved tracks."""

import numpy as np

from .v26_data import verify
from .v27_context import channels

WEIGHTS = {
    "joint": (0.14, 0.21, 0.34, 0.31),
    "form": (0.0, 0.0, 1.0, 0.0),
    "path": (0.4, 0.6, 0.0, 0.0),
    "change": (0.0, 0.40, 0.0, 0.60),
    "mask": (0.0, 0.0, 0.0, 0.0),
}
WIDTHS = (14, 21, 29, 38)


def sample(x, ix):
    i = ix.astype(int)
    step = (ix - i)[:, :, None]
    return (1 - step) * x[i] + step * x[np.minimum(i + 1, len(x) - 1)]


def features(x, spans, kind="joint"):
    z = spans[:, :1] + (spans[:, 1:] - spans[:, :1] - 1) * np.linspace(0, 1, 9)
    a, f, b = channels(x, 1)
    left = x[:, 421:442].all(1)
    seen = b[np.rint(z).astype(int)].mean(1)
    if kind == "mask":
        return sample(np.column_stack((left, b)).astype(float), z).reshape(
            len(z), -1
        ).astype("f"), np.ones_like(seen)
    vec = []
    for j, v in enumerate((a, f)):
        w = sample(v, z)
        u = w.mean(1)
        r = (w - u[:, None, :]).reshape(len(w), -1)
        for k, h in enumerate((u, r)):
            weight = WEIGHTS[kind][2 * j + k]
            if weight:
                # RMS scales depend on whether time is flattened.
                scale = (0.48, 0.64, 2.55, 3.75)[j * 2 + k]
                vec.append(h * (weight**0.5 / scale))
    return np.hstack(vec).astype("f"), seen


def encode(pair, kind="joint", stride=2):
    n = min(map(len, pair))
    verify(n >= max(WIDTHS) and len(pair) == 2)
    spans = np.array([(i, i + w) for w in WIDTHS for i in range(0, n - w + 1, stride)])
    data = [features(x, spans, kind) for x in pair]
    return {
        "span": 2 * spans,
        "x": np.stack([d[0] for d in data]),
        "ok": np.minimum(data[0][1], data[1][1]),
    }


def take(data, idx):
    return {k: v[:, idx] if k == "x" else v[idx] for k, v in data.items()}


def join(seq):
    return {k: np.concatenate([d[k] for d in seq], axis=int(k == "x")) for k in seq[0]}


def distance(x, y):
    return np.maximum((x * x).sum(1)[:, None] + (y * y).sum(1) - 2 * x @ y.T, 0.0)


def costs(a, b):
    return np.maximum(*[distance(x, y) for x, y in zip(a["x"], b["x"], strict=True)])


def centers(d):
    return d["span"].mean(1)


def hits(d, a, b):
    return (centers(d) >= a) & (centers(d) < b)


def bag(d, a, b):
    return take(d, (d["span"][:, 0] >= a) & (d["span"][:, 1] <= b) & (d["ok"] >= 0.67))


def learn(train, groups, k=8):
    """Mine local patterns recurring in distinct weakly labelled intervals. No query required."""
    bg = []
    for key, d in train.items():
        valid = d["ok"] >= 0.67
        for spans in groups.values():
            for name, a, b in spans:
                if name == key:
                    valid &= ~hits(d, a - 38, b + 38)
        bg.append(take(d, np.where(valid)[0][::7]))
    background = join(bg)
    verify(len(background["ok"]) >= 60)
    patterns = {}
    for label, spans in groups.items():
        examples = [bag(train[name], a, b) for name, a, b in spans]
        verify(all(len(e["span"]) for e in examples), "no observed candidate")
        x = join(examples)
        cost = costs(x, background)
        q = np.quantile(cost, [0.01, 0.5], axis=1)
        # Relative to a near match on unlabelled background and a typical one.
        scale = np.maximum(q[0], 0.10 * np.median(q[0]) + 0.001)
        weight = np.log(scale + 0.001) - np.log(q[1] + 0.001) * 0.45
        ids = np.repeat(np.arange(len(examples)), [len(e["span"]) for e in examples])
        if len(examples) > 1:
            d = costs(x, x) / scale[:, None]
            common = np.stack([d[:, ids == i].min(1) for i in range(len(examples))], 1)
            weight = 0.1 * weight - common.sum(1) / (len(examples) - 1)
        choice = []
        for idx in np.argsort(-weight, kind="stable"):
            if all(
                ids[t] != ids[idx] or abs(centers(x)[t] - centers(x)[idx]) >= 14
                for t in choice
            ):
                choice.append(idx)
            if len(choice) == k:
                break
        patterns[label] = {
            **take(x, choice),
            "scale": scale[choice],
            "bag": ids[choice],
        }
    return patterns


def curves(patterns, query):
    lines = {}
    for name, ref in patterns.items():
        c = costs(ref, query) / ref["scale"][:, None]
        ix = np.argmin(c, 0)
        scores = np.exp(-c.min(0))
        scores[query["ok"] < 0.67] = 0.0
        lines[name] = scores, ix
    return lines


def find(query, lines, a, b):
    ix = np.flatnonzero(hits(query, a, b))
    verify(len(ix) > 0)
    best = {}
    for label, (v, which) in lines.items():
        t = ix[v[ix].argmax()]
        best[label] = {
            "score": round(float(v[t]), 7),
            "span": query["span"][t].tolist(),
            "ref": int(which[t]),
        }
    return best


def events(query, lines, cut):
    s = np.stack([v[0] for v in lines.values()])
    order = s.max(0).argsort()[::-1]
    c = centers(query)
    keep = []
    for j in order:
        if s[:, j].max() <= cut:
            break
        if all(abs(c[j] - c[h]) >= 60 for h in keep):
            keep.append(j)
    return [
        {
            "label": list(lines)[s[:, j].argmax()],
            "span": query["span"][j].tolist(),
            "score": round(float(s[:, j].max()), 7),
        }
        for j in sorted(keep, key=lambda q: c[q])
    ]
