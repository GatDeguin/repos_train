"""Dense movement evidence and a conservative output gate for V30's open decoder."""

from functools import cached_property

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from .v26_data import verify
from .v30_data import features, tokens
from .v30_decode import VARIANTS, Translator, alter, generate, spans
from .v30_dev import FIT
from .v30_lex import score
from .v30_model import norm
from .v30_score import STOP
from .v31_fit import frame, normalize, restore

KINDS = ("calibrated", "peak", "raw")


def ranks(response, word):
    return 1 + int(np.sum(response > response[word]))


def suppress(pair, mode):
    if mode not in ("hands_only", "face_only"):
        return alter(pair, mode)
    out = []
    for x in pair:
        p = x.copy()
        ids = np.arange(59, 101) if mode == "hands_only" else np.arange(7, 59)
        p[:, 404 + ids] = 0
        p[:, :202].reshape(len(x), 101, 2)[:, ids] = 0
        out.append(p)
    return out


def local_scale(x, kind):
    verify(kind in KINDS)
    if kind == "raw":
        return x
    z = (x - x.mean(0)) / x.std(0).clip(0.65)
    return z if kind == "peak" else 0.65 * x + 0.6 * z


@torch.inference_mode()
def evidence(loaded, pair):
    nets, _words, stats, base, _df = loaded
    n = min(map(len, pair))
    verify(n >= 45 and len(pair) == 2)
    z = np.stack([normalize(frame(x[:n]), stats) for x in pair])
    a = torch.from_numpy(z)
    d = np.stack([m(a).numpy() - base for m in nets])
    # This signal uses a bounded radius of two samples after the 14-frame field.
    return gaussian_filter1d(d, 0.85, axis=2, radius=2)


def robust(raw, kind):
    avg = raw.mean((0, 1))
    a = avg - 0.35 * raw.std((0, 1))
    return local_scale(a, kind)


def anchors(z):
    ix = z.argmax(0)
    cols = np.arange(z.shape[1])
    mx = z[ix, cols]
    rank = (z[ix] > mx[:, None]).sum(1) + 1
    unique = ((z >= mx - 1.0e-5).sum(0) == 1) & (
        (np.abs(z[ix] - mx[:, None]) <= 1.0e-5).sum(1) == 1
    )
    return ix, rank, unique


def supported(words, profiles):
    q = [w for w in words if w not in STOP]
    if not q:
        return False
    return all(w in profiles and profiles[w] for w in q)


class Reader:
    def __init__(self, root, stamps):
        self.root = root
        self.stamps = stamps
        self.real = restore(root, "local", stamps["local"])
        self.permuted = restore(root, "permuted", stamps["permuted"])
        self.words = self.real[1]
        verify(self.words == self.permuted[1])

    @cached_property
    def writer(self):
        return Translator(self.root, FIT)

    @cached_property
    def cols(self):
        return np.array([self.writer.vocab.index(w) for w in self.words])

    def encode(self, pair, mode="video", fake=False):
        p = suppress(pair, mode)
        return p, evidence(self.permuted if fake else self.real, p)

    def decode(self, pair, raw, kind="calibrated", seed=None, prior=False, gain=1.0):
        writer = self.writer
        cfg = VARIANTS["long"]
        bounds = spans(min(map(len, pair)), cfg[0])
        x = norm(
            np.stack([[features(x[a:b]) for x in pair] for a, b in bounds]),
            writer.stats,
        )
        signal = raw if seed is None else raw[seed : seed + 1]
        z = robust(signal, kind)
        # Top relative lexical evidence changes token scores but supplies no sentence.
        if not prior:
            lex = score(writer.bank, x.mean(1))
            for i, (a, b) in enumerate(bounds):
                peak = z[a:b].max(0)
                lex[i, self.cols] += gain * np.clip(
                    (peak - np.quantile(peak, 0.65)) * 1.15, -2.5, 3.2
                )
        else:
            lex = None
        nets = writer.models if seed is None else [writer.models[seed]]
        ids = generate(
            nets, torch.tensor(x), lex, writer.df, writer.n, cfg, prior=prior
        )
        votes = np.stack(
            [local_scale(v, kind) for v in signal.reshape(-1, *signal.shape[-2:])]
        )
        rows = []
        for y, (a, b) in zip(ids, bounds, strict=True):
            text = " ".join(writer.vocab[i] for i in y)
            profiles = {}
            spans_out = {}
            for w in sorted(set(tokens(text)) - STOP):
                if w not in self.words:
                    continue
                j = self.words.index(w)
                t = a + int(z[a:b, j].argmax())
                rank = ranks(z[t], j)
                times = np.argmax(votes[:, a:b, j], axis=1) + a
                support = bool(
                    rank == 1
                    and (z[t] >= z[t, j] - 1.0e-5).sum() == 1
                    and np.max(abs(times - t)) <= 4
                    and np.min(signal[:, :, t, j]) > 0
                    and all(
                        ranks(v[q], j) <= 3 for v, q in zip(votes, times, strict=True)
                    )
                )
                profiles[w] = support
                spans_out[w] = [t, rank, support]
            passed = not prior and supported(tokens(text), profiles)
            rows.append(
                {
                    "frames": [int(2 * a), int(2 * b)],
                    "text": text,
                    "said": text if passed else "",
                    "support": spans_out,
                }
            )
        return rows
