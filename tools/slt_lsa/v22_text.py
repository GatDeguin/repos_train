"""Fold-local Spanish generators for precomputed V22 visual sequences.

Train and decode with visual windows only. The separate diagnose_bow path is
an oracle experiment and must never supply translations for scoring.
"""

import json
import re
import unicodedata
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .v13_train import configure
from .v21_neural import BATCH, DIM, EOS, TOKEN, VisualWords

EPOCHS = 12
MAX_UNITS = 1024
PENALTY = 2.0
# Fixed-shape inference within each time bucket keeps padding and numerical
# kernels independent of other inputs. One row is reserved for the sentinel.
DECODE_BATCH = 16
SPAN = re.compile(r" ?\w+| ?[^\w\s]|\s")


def _join(tokens):
    return " ".join(tokens).replace("¿ ", "¿").replace(" ?", "?")


def normalize(text):
    """Use the same target convention as V21 in both branches."""
    return _join(TOKEN.findall(unicodedata.normalize("NFC", text).lower()))


def _merge(ids, pair, new):
    result = []
    i = 0
    while i < len(ids):
        if ids[i] == pair[0] and i + 1 < len(ids) and ids[i + 1] == pair[1]:
            result.append(new)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return result


def _bytes(span):
    return [b + 1 for b in span.encode("utf-8")]


def _learn_merges(texts):
    """Frequency-weighted BPE within words, with lexicographic tie breaking."""
    freq = Counter(s for text in texts for s in SPAN.findall(" " + text))
    rows = {s: _bytes(s) for s in freq}
    counts = Counter()
    contains = defaultdict(set)

    def update(span, sign):
        for pair, n in Counter(pairwise(rows[span])).items():
            counts[pair] += sign * n * freq[span]
            if sign > 0:
                contains[pair].add(span)
            else:
                contains[pair].remove(span)
                if counts[pair] == 0:
                    del counts[pair], contains[pair]

    for span in rows:
        update(span, 1)
    merges = []
    for idx in range(257, MAX_UNITS + 1):
        if not counts:
            break
        best = min(counts, key=lambda p: (-counts[p], p))
        if counts[best] < 2:
            break
        merges.append(best)
        for s in sorted(contains[best]):
            update(s, -1)
            rows[s] = _merge(rows[s], best, idx)
            update(s, 1)
    return merges


class Codec:
    """Token IDs exclude EOS. Byte mode supports exact UTF-8 round trips."""

    @classmethod
    def train(cls, texts, unit="piece"):
        if unit == "piece":
            return cls(unit, _learn_merges(texts))
        if unit == "word":
            return cls(
                unit,
                sorted({w for text in texts for w in TOKEN.findall(normalize(text))}),
            )
        raise ValueError("unit must be word or piece")

    def __init__(self, unit, rules):
        self.unit, self.rules = unit, rules
        if unit == "word":
            self.values = [""] + rules
            self.lookup = {w: i for i, w in enumerate(self.values)}
        elif unit == "piece":
            self.values = [b""] + [bytes([i]) for i in range(256)]
            self.lookup = {}
            for a, b in rules:
                self.lookup[a, b] = len(self.values)
                self.values.append(self.values[a] + self.values[b])
        else:
            raise ValueError("invalid codec")

    def encode(self, text, *, known_only=False):
        if self.unit == "word":
            words = TOKEN.findall(normalize(text))
            if not known_only and not all(w in self.lookup for w in words):
                raise ValueError("word outside training vocabulary")
            return [self.lookup[w] for w in words if w in self.lookup]
        if not text:
            return []
        out = []
        for span in SPAN.findall(" " + text):
            ids = _bytes(span)
            while True:
                rank = min(
                    (self.lookup.get(p, MAX_UNITS + 1) for p in pairwise(ids)),
                    default=MAX_UNITS + 1,
                )
                if rank > MAX_UNITS:
                    break
                ids = _merge(ids, self.rules[rank - 257], rank)
            out.extend(ids)
        return out

    def decode(self, ids):
        if any(i <= EOS or i >= len(self.values) for i in ids):
            raise ValueError("invalid content ID")
        parts = [self.values[i] for i in ids]
        if self.unit == "word":
            return _join(parts)
        return b"".join(parts).decode("utf-8").removeprefix(" ")


# UTF-8 states 1..3 need that many ordinary continuation bytes. States
# 4..7 enforce the special ranges after E0, ED, F0 and F4, respectively.
_MIN_TAIL = torch.tensor([0, 1, 2, 3, 2, 2, 3, 3])


def _advance(state, piece):
    for b in piece:
        if state:
            lo, hi, after = {
                4: (0xA0, 0xBF, 1),
                5: (0x80, 0x9F, 1),
                6: (0x90, 0xBF, 2),
                7: (0x80, 0x8F, 2),
            }.get(state, (0x80, 0xBF, state - 1))
            if not lo <= b <= hi:
                return -1
            state = after
        elif 32 <= b < 127:
            state = 0
        elif 0xC2 <= b <= 0xDF:
            state = 1
        elif 0xE0 <= b <= 0xEF:
            state = {0xE0: 4, 0xED: 5}.get(b, 2)
        elif 0xF0 <= b <= 0xF4:
            state = {0xF0: 6, 0xF4: 7}.get(b, 3)
        else:
            return -1
    return state


def _row(x, width=None):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("expected finite nonempty visual sequence")
    if width is not None and x.shape[1] != width:
        raise ValueError("visual dimension mismatch")
    return torch.tensor(np.ascontiguousarray(x))


def _network(width, size):
    # Caller has already fit normalization on visual training windows.
    model = VisualWords(size)
    model.center = torch.zeros(width)
    model.scale = torch.ones(width)
    model.project[1] = nn.Linear(width, DIM)
    return model


def _bags(y, prior):
    bag = torch.zeros_like(prior)
    bag.scatter_add_(1, y.clamp_min(0), (y > EOS).float())
    return bag / bag.sum(1, keepdim=True).clamp_min(1)


def _train(model, rows, labels, seed):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, 0.0004)
    rng = np.random.default_rng(seed)
    history = []
    for _ in range(EPOCHS):
        log = []
        rank = [len(row) for row in rows] + rng.normal(0, 4, len(rows))
        batches = np.array_split(rank.argsort(), (len(rows) + BATCH - 1) // BATCH)
        for b in rng.permutation(len(batches)):
            ix = batches[b]
            state = model.encode([rows[j] for j in ix])
            prior, count = state[3], state[-1]
            y = pad_sequence(
                [labels[j] for j in ix], batch_first=True, padding_value=-1
            )
            feed = F.pad(y[:, :-1].clamp_min(0), (1, 0), value=EOS)
            token = model.decode(state, feed, gold=y)
            lexical = F.cross_entropy(prior, _bags(y, prior))
            length = F.smooth_l1_loss(count.log(), (y > EOS).sum(1).float().log())
            loss = token + 0.4 * lexical + 2 * length
            if not torch.isfinite(loss):
                raise ValueError("invalid training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
            optimizer.step()
            log.append([token.item(), lexical.item(), length.item()])
        history.append(np.mean(log, axis=0).tolist())
        scheduler.step()
    return history


def _digest(meta):
    return sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()


def fit(xs, texts, seed, path, unit="piece"):
    """Train a single fold. Texts must belong only to the visual training set."""
    configure()
    if len(xs) != len(texts) or not len(xs):
        raise ValueError("training pairs required")
    width = _row(xs[0]).size(1)
    rows = [_row(x, width) for x in xs]
    targets = [normalize(t) for t in texts]
    if not all(targets):
        raise ValueError("empty training target")
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError("nonempty model folder")
    codec = Codec.train(targets, unit)
    labels = [torch.tensor(codec.encode(t) + [EOS]) for t in targets]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = _network(width, len(codec.values))
        history = _train(model, rows, labels, seed)
    meta = {
        "format": "slt_lsa.v22.text.1",
        "release": False,
        "width": width,
        "unit": unit,
        "rules": codec.rules,
        "limit": max(map(len, labels)) - 1,
        "seed": int(seed),
        "examples": len(xs),
        "epochs": EPOCHS,
        "loss_token_lexical_length": history,
        "trigram_penalty": PENALTY,
    }
    weights = path / "model.safetensors"
    save_file(model.state_dict(), str(weights), metadata={"config": _digest(meta)})
    meta["weights"] = sha256(weights.read_bytes()).hexdigest()
    (path / "config.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )


def _penalize(scores, history):
    """Subtract a soft penalty for each completed recurrence of the next trigram."""
    if history.size(1) >= 3:
        match = (history[:, :-2] == history[:, -2:-1]) & (
            history[:, 1:-1] == history[:, -1:]
        )
        scores.scatter_add_(1, history[:, 2:], -PENALTY * match.float())


class _Generator:
    def __init__(self, model, meta):
        self.model = model.eval()
        self.width, self.limit = meta["width"], meta["limit"]
        self.unit = meta["unit"]
        self.codec = Codec(self.unit, meta["rules"])
        self.transitions = None
        if self.unit == "piece":
            self.transitions = torch.tensor(
                [[_advance(s, piece) for piece in self.codec.values] for s in range(8)]
            )
            self.transitions[1:, EOS] = -1

    def _batch(self, rows, bucket, oracle):
        n = len(rows)
        rows = rows + [torch.zeros((bucket, self.width))] * (DECODE_BATCH - n)
        state = self.model.encode(rows)
        if oracle is not None:
            # Diagnostic only. Replace the lexical term, leaving the learned
            # temporal rate, hidden state, attention and EOS logit unchanged.
            prior = state[3].clone()
            y = pad_sequence(oracle, batch_first=True, padding_value=-1)
            bag = _bags(y, prior[:n])
            prior[:n, 1:] = (0.05 + bag[:, 1:] * (prior.size(1) - 1)).log()
            state = (*state[:3], prior, *state[4:])
        history = torch.zeros(DECODE_BATCH, self.limit, dtype=torch.long)
        last = torch.full((DECODE_BATCH, 1), EOS)
        done = torch.arange(DECODE_BATCH) >= n
        utf = torch.zeros(DECODE_BATCH, dtype=torch.long)
        hidden = None
        for step in range(self.limit):
            output, hidden = self.model.decode(state, last, hidden=hidden, offset=step)
            scores = output[:, 0]
            _penalize(scores, history[:, :step])
            if self.transitions is not None:
                dest = self.transitions[utf]
                blocked = (dest < 0) | (_MIN_TAIL[dest] >= self.limit - step)
                scores.masked_fill_(blocked, -torch.inf)
            last = scores.argmax(1, keepdim=True)
            last[done] = EOS
            history[:, step] = last[:, 0]
            if self.transitions is not None:
                utf = dest.gather(1, last).flatten()
            done |= last[:, 0] == EOS
            if done.all():
                break
        return [
            self.codec.decode(ids[ids != EOS].tolist()).strip() for ids in history[:n]
        ]

    @torch.inference_mode()
    def _run(self, xs, oracle=None):
        rows = [_row(x, self.width) for x in xs]
        buckets = defaultdict(list)
        for i, row in enumerate(rows):
            buckets[1 << (len(row) - 1).bit_length()].append(i)
        out = [""] * len(rows)
        for bucket, indices in buckets.items():
            for group in range(0, len(indices), DECODE_BATCH - 1):
                ix = indices[group : group + DECODE_BATCH - 1]
                labels = None if oracle is None else [oracle[i] for i in ix]
                results = self._batch([rows[i] for i in ix], bucket, labels)
                for i, text in zip(ix, results, strict=True):
                    out[i] = text
        return out

    def predict(self, xs):
        return self._run(xs)

    def diagnose_bow(self, xs, texts):
        """Leaky positive control only, never a translation or model selector."""
        if len(xs) != len(texts):
            raise ValueError("one diagnostic reference required per input")
        oracle = [
            torch.tensor(self.codec.encode(normalize(t), known_only=True) + [EOS])
            for t in texts
        ]
        return self._run(xs, oracle)


def load(path):
    configure()
    path = Path(path)
    meta = json.loads((path / "config.json").read_bytes())
    weights = path / "model.safetensors"
    if (
        meta["format"] != "slt_lsa.v22.text.1"
        or meta["release"] is not False
        or meta["trigram_penalty"] != PENALTY
        or meta.pop("weights") != sha256(weights.read_bytes()).hexdigest()
    ):
        raise ValueError("invalid neural model")
    with safe_open(str(weights), framework="pt") as f:
        if f.metadata() != {"config": _digest(meta)}:
            raise ValueError("configuration mismatch")
    size = len(meta["rules"]) + (257 if meta["unit"] == "piece" else 1)
    with torch.random.fork_rng(devices=[]):
        model = _network(meta["width"], size)
    model.load_state_dict(load_file(str(weights)), strict=True)
    return _Generator(model, meta)
