"""V12-C. Use support from distinct training broadcasts to reserve one edge."""

import numpy as np

from .v11_vision import permutation
from .v12_joint import Decoder, lengths, response
from .v12_train import replay


def scale(x, t):
    u = (x - x[t].mean(0)) / np.maximum(x[t].std(0), 1e-4)
    return u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)


def nearest(x, t, v):
    scores = np.round(x[v] @ x[t].T, 10)
    return np.argsort(-scores, axis=1, kind="stable")[:, :32]


def votes(idx, episodes, positive):
    if len(episodes) != len(positive):
        raise ValueError("incompatible labels")
    out = np.zeros((len(idx), positive.shape[1]), dtype=np.int32)
    # Count each (training episode, edge) once, irrespective of clip count.
    ids = np.unique(episodes, return_inverse=True)[1]
    tags = np.arange(positive.shape[1])
    codes = [
        (row[1] * len(tags) + tags[row[0]]).tolist()
        for row in zip(positive > 0, ids, strict=True)
    ]
    for j, neighbors in enumerate(idx):
        observed = {k for n in neighbors for k in codes[n]}
        if observed:
            out[j] = np.bincount(
                np.fromiter(observed, dtype=int) % len(tags), minlength=len(tags)
            )
    return out


def predictions(table, model, x, c, ep, t, v, y):
    decoder = Decoder(table, model["prior"])
    pos = y[:, decoder.n + 1 :]
    a = scale(x, t)
    b = scale(c, t)
    groups = ep[t]
    shuffled = pos[permutation(groups)]

    def evaluate(i):
        raw = response(model, x[i])
        n = lengths(raw, decoder.n)
        ix = nearest(a, t, i)
        modes = {"v11": decoder.choose(raw, n, "v11")}
        for k, idx, labels in (
            ("real", ix, pos),
            ("availability", nearest(b, t, i), pos),
            ("permuted", ix, shuffled),
        ):
            modes[k] = decoder.choose(raw, n, support=votes(idx, groups, labels))
        return modes, n

    return replay(evaluate, v)
