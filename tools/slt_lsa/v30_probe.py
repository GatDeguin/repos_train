"""Secondary diagnostic. Never uses subtitle times to compute visual evidence."""

from collections import defaultdict
from statistics import mean

import numpy as np
import torch

from .v30_data import features, tokens
from .v30_decode import alter
from .v30_lex import score
from .v30_model import norm
from .v30_score import STOP


@torch.inference_mode()
def trace(m, pair, mode):
    u = alter(pair, mode)
    # Fixed width of 3.2 s, step of 0.96 s. Lexical logits for every in-vocabulary word.
    idx = list(range(20, min(map(len, u)) - 19, 12))
    x = norm(
        np.stack([[features(j[i - 20 : i + 20]) for j in u] for i in idx]), m.stats
    )
    vals = [
        model.encode(torch.tensor(x.reshape(-1, 48, 360)))[2]
        .reshape(len(idx), 2, -1)
        .mean(1)
        .numpy()
        for model in m.models
    ]
    vals.append(score(m.bank, x.mean(1)))

    def z(a):
        return (a - a.mean(0)) / a.std(0).clip(0.1)

    a = np.mean([z(v) for v in vals], axis=0)
    return (np.array(idx) / 12.5).astype("f"), a.astype("f")


def evaluate(cues, fps, vocab, df, times, scores):
    # Equal weight per eligible word type; ignore cue length in ranking.
    look = {w: i for i, w in enumerate(vocab) if w not in STOP and df[i] >= 3}
    words = defaultdict(set)
    bank = []
    for c in cues:
        a, b = np.asarray(c["frames"]) / fps
        rows = scores[(times >= a) & (times < b)]
        if not len(rows):
            continue
        for w in tokens(c["text"]):
            if w in look:
                words[w].add(len(bank))
        bank.append(rows.mean(0))
    if not bank:
        return {"n": 0, "auc": None, "shift_p": None}
    mat = np.stack(bank)
    results = []
    for word, ids in sorted(words.items()):
        if len(ids) == len(bank):
            continue
        col = mat[:, look[word]]
        present = np.array([j in ids for j in range(len(bank))])

        def auc(x, present=present):
            d = x[present, None] - x[None, ~present]
            return float((d > 0).mean() + 0.5 * (d == 0).mean())

        results.append([auc(np.roll(col, j)) for j in range(len(col))])
    if not results:
        return {"n": 0, "auc": None, "shift_p": None}
    profile = np.mean(results, 0)
    return {
        "n": len(results),
        "auc": float(profile[0]),
        "shift_p": float((profile >= profile[0]).mean()),
        "null_mean": mean(profile[1:]),
    }
