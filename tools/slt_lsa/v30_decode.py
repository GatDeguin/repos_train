"""Continuous, text-independent proposal windows and unrestricted word generation."""

import itertools

import numpy as np
import torch
from torch.nn import functional as F

from .v26_data import verify
from .v30_data import features
from .v30_lex import restore as lexicon
from .v30_lex import score
from .v30_model import EOS, SOS, norm, restore

LEX = "bb0def985c8451810459a27ee9fb66baab0cb53533cf1cff4b95d3a772f4604a"
# frame width at 12.5 Hz, local sequence evidence, learned word evidence, image contrast
VARIANTS = {
    "neural": (63, 0.0, 0.0, 0.0),
    "ground": (63, 1.25, 0.35, 0.4),
    "short": (45, 1.25, 0.35, 0.4),
    "long": (86, 1.25, 0.35, 0.4),
    "contrast": (63, 1.85, 0.65, 0.8),
    "local": (45, 2.7, 0.65, 0.55),
    "visual": (63, 0, 0.65, 1.0),
}
MODES = ("video", "zero", "static", "mask", "reverse", "shuffle", "prior")


def spans(n, w):
    count = max(1, round(n / w))
    bounds = np.rint(np.linspace(0, n, count + 1)).astype(int)
    return [(int(a), int(b)) for a, b in itertools.pairwise(bounds)]


def alter(pair, mode):
    verify(mode in MODES)

    def transform(x):
        if mode == "static":
            return np.repeat(x[len(x) // 2 : len(x) // 2 + 1], len(x), 0)
        if mode == "reverse":
            return x[::-1].copy()
        if mode == "shuffle":
            return x[np.random.default_rng(3001).permutation(len(x))]
        if mode == "mask":
            z = x.copy()
            z[:, :404] = 0
            return z
        if mode in ("zero", "prior"):
            return np.zeros_like(x)
        return x

    return [transform(x) for x in pair]


def restrictions(seq, logits):
    for i, row in enumerate(seq.tolist()):
        for y in set(row[1:]):
            logits[i, y] -= 0.95 * row.count(y)
        for j in range(1, len(row) - 1):
            if row[j] == row[-1]:
                logits[i, row[j + 1]] = -1e8
    return logits


def expand(memory, beam):
    return tuple(z.repeat_interleave(beam, 0) for z in memory)


def language(net, x):
    return net.encode(x)


@torch.inference_mode()
def generate(nets, x, lex, df, n, params, prior=False, width=4, limit=26):
    _, alpha, beta, gamma = params
    b = len(x)
    v = len(df)
    mem = []
    meanmem = []
    for net in nets:
        z = language(net, x.flatten(0, 1))
        pool = tuple(t.reshape(b, 2, *t.shape[1:]).mean(1) for t in z)
        blank = tuple(torch.zeros_like(t) for t in pool)
        mem.append(blank if prior else pool)
        meanmem.append(blank)
    bias = torch.zeros((b, v))
    if not prior:
        if alpha:
            bias += alpha * torch.from_numpy(lex)
        if beta:
            p = torch.tensor((df + 0.5) / (n + 1)).float()
            base = (
                torch.logit(p) + (n / (torch.tensor(df) + 1)).sqrt().clip(1, 20).log()
            )
            bias += beta * (torch.stack([u[2] for u in mem]).mean(0) - base).clamp(
                -2, 2
            )
    bias[:, :3] = 0
    repeat = width
    ext = [expand(t, repeat) for t in mem]
    neutral = [expand(t, repeat) for t in meanmem]
    history = [None] * len(nets)
    counter = [None] * len(nets)
    seq = torch.full((b * repeat, 1), SOS, dtype=torch.long)
    total = torch.full((b, repeat), -1e8)
    total[:, 0] = 0
    done = torch.zeros(b * repeat, dtype=torch.bool)
    for step in range(limit):
        values = []
        for i, net in enumerate(nets):
            pred, history[i] = net.decode(ext[i], seq[:, -1:], history[i])
            q = F.log_softmax(pred[:, 0], dim=1)
            if gamma and not prior:
                r, counter[i] = net.decode(neutral[i], seq[:, -1:], counter[i])
                q = q + gamma * (q - F.log_softmax(r[:, 0], dim=1)).clamp(-3, 3)
            values.append(q)
        vq = torch.stack(values).mean(0) + bias.repeat_interleave(repeat, 0)
        vq[:, :2] = -1e8
        vq = restrictions(seq, vq)
        prob = F.log_softmax(vq, dim=1)
        prob[done] = -1e8
        prob[done, EOS] = 0.0
        merged = total[:, :, None] + prob.reshape(b, repeat, v)
        total, new = merged.flatten(1).topk(repeat, dim=1)
        source = (new // v + torch.arange(b)[:, None] * repeat).flatten()
        token = (new % v).flatten()
        seq = torch.cat((seq.index_select(0, source), token[:, None]), dim=1)
        done = token == EOS
        for i in range(len(nets)):
            history[i] = history[i].index_select(1, source)
            if counter[i] is not None:
                counter[i] = counter[i].index_select(1, source)
        if done.all():
            break
    # Do not normalize by a reference length. End-of-sequence is learned.
    sizes = (seq[:, 1:] != EOS).sum(1).reshape(b, repeat)
    best = (total / ((5 + sizes) / 6).pow(0.7)).argmax(1)
    rows = seq[best + torch.arange(b) * repeat].tolist()
    return [[w for w in t[1:] if w != EOS] for t in rows]


class Translator:
    def __init__(self, root, stamp):
        self.models, self.stats, self.vocab, self.df, self.n = restore(root, stamp)
        self.bank = lexicon(root, LEX, self.vocab)

    def predict(self, pair, variant="ground", mode="video", seed=None):
        verify(
            len(pair) == 2
            and all(
                x.ndim == 2
                and x.shape[1] == 505
                and len(x) >= 30
                and np.isfinite(x).all()
                for x in pair
            )
        )
        pair = alter(pair, mode)
        config = VARIANTS[variant]
        bounds = spans(min(map(len, pair)), config[0])
        f = np.stack([[features(x[a:b]) for x in pair] for a, b in bounds])
        x = norm(f, self.stats)
        lex = score(self.bank, x.mean(1)) if config[1] > 0 and mode != "prior" else None
        nets = self.models if seed is None else [self.models[seed]]
        ids = generate(
            nets, torch.tensor(x), lex, self.df, self.n, config, prior=mode == "prior"
        )
        return [
            {"frames": [2 * a, 2 * b], "text": " ".join(self.vocab[i] for i in t)}
            for t, (a, b) in zip(ids, bounds, strict=True)
        ]
