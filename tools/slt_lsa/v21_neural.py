"""Single-track experimental word generator. Fit on a caller-isolated TRAIN fold only."""

import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .v13_train import configure
from .v17_features import WIDTH, features

EPOCHS = 22
BATCH = 32
DIM = 80
EOS = 0
TOKEN = re.compile(r"\w+|¿|\?")


def _windows(x):
    # A missing edge frame remains missing. Never bridge two different clips.
    if x.ndim != 2 or len(x) < 1 or x.shape[1] not in (505, 508):
        raise ValueError("expected a nonempty single pose track")
    if len(x) < WIDTH:
        x = np.pad(x, ((0, WIDTH - len(x)), (0, 0)), mode="edge")
    return torch.from_numpy(features(x))


class VisualWords(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.register_buffer("center", torch.zeros(432))
        self.register_buffer("scale", torch.ones(432))
        self.project = nn.Sequential(nn.Dropout(0.16), nn.Linear(432, DIM), nn.GELU())
        self.temporal = nn.Conv1d(DIM, DIM, 3, padding=1)
        self.norm = nn.LayerNorm(DIM)
        self.rate = nn.Linear(DIM, 1)
        self.lexical = nn.Linear(DIM, size)
        self.embed = nn.Embedding(size, DIM)
        self.rnn = nn.GRU(DIM * 2, DIM, batch_first=True)
        self.query = nn.Linear(DIM, DIM)
        self.combine = nn.Sequential(
            nn.Linear(DIM * 3 + 1, DIM),
            nn.LayerNorm(DIM),
            nn.GELU(),
            nn.Dropout(0.12),
        )
        self.out = nn.Linear(DIM, size)

    def encode(self, rows):
        n = torch.tensor([len(a) for a in rows])
        v = pad_sequence(rows, batch_first=True)
        ok = torch.arange(v.size(1))[None, :] < n[:, None]
        z = self.project(((v - self.center) / self.scale).clamp(-4, 4))
        z = z * ok[..., None]
        h = self.temporal(z.transpose(1, 2)).transpose(1, 2)
        h = self.norm(z + h) * ok[..., None]
        pooled = h.sum(1) / n[:, None]
        prior = self.lexical(pooled)
        # Soft alignment in units of predicted words, without test transcript length.
        rate = F.softplus(self.rate(h).squeeze(-1)) * ok
        t = rate.cumsum(1) - 0.5 * rate
        count = rate.sum(1).clamp_min(0.1)
        return h, ok, pooled, prior, t, count

    def decode(self, state, ids, hidden=None, offset=0, gold=None):
        h, ok, pooled, prior, t, count = state
        e = F.dropout(self.embed(ids), p=0.25, training=self.training)
        summary = pooled[:, None, :].expand_as(e)
        ctx, hidden = self.rnn(torch.cat([e, summary], 2), hidden)
        pos = torch.arange(ids.size(1))[None, :] + offset + 0.5
        frac = pos / count[:, None]
        dist = (pos[..., None] - t[:, None, :]) / (2 + 0.1 * count[:, None, None])
        weights = self.query(ctx) @ h.transpose(1, 2) / DIM**0.5 - 0.5 * dist.square()
        att = torch.softmax(weights.masked_fill(~ok[:, None, :], -torch.inf), 2)
        v = torch.cat([ctx, att @ h, summary, frac[..., None]], 2)
        if gold is not None:
            keep = gold >= 0
            # Estimate the partition sum using all batch targets and a uniform
            # sample without replacement from remaining vocabulary entries.
            # Inference and the auxiliary lexical loss always use every word.
            positive, targets = torch.unique(gold[keep], return_inverse=True)
            mask = torch.ones(prior.size(1), dtype=torch.bool)
            mask[positive] = False
            rest = mask.nonzero().flatten()
            negatives = rest[torch.randperm(len(rest))[:256]]
            selected = torch.cat([positive, negatives])
            bias = self.out.bias[selected]
            if len(rest) > len(negatives):
                correction = torch.zeros_like(bias)
                correction[len(positive) :] = float(np.log(len(rest) / len(negatives)))
                bias = bias + correction
            logits = F.linear(self.combine(v[keep]), self.out.weight[selected], bias)
            extra = 0.55 * prior[:, selected]
            return F.cross_entropy(logits + extra[keep.nonzero()[:, 0]], targets)
        return self.out(self.combine(v)) + 0.55 * prior[:, None, :], hidden


def _train(model, rows, labels, seed):
    stats = torch.cat(rows)
    model.center.copy_(stats.mean(0))
    model.scale.copy_(stats.std(0, correction=0).clamp_min(1e-5))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, 0.0004)
    rng = np.random.default_rng(seed)
    history = []
    for _ in range(EPOCHS):
        log = []
        # Length buckets reduce padding. Randomize both membership and batch order.
        rank = [len(row) for row in rows] + rng.normal(0, 4, len(rows))
        batches = np.array_split(rank.argsort(), (len(rows) + BATCH - 1) // BATCH)
        for b in rng.permutation(len(batches)):
            ix = batches[b]
            state = model.encode([rows[j] for j in ix])
            prior, count = state[3], state[-1]
            y = pad_sequence(
                [labels[j] for j in ix], batch_first=True, padding_value=-1
            )
            words = y.clamp_min(0)
            feed = F.pad(words[:, :-1], (1, 0), value=EOS)
            valid = y >= 0
            token = model.decode(state, feed, gold=y)
            bag = torch.zeros_like(prior)
            bag.scatter_add_(1, words, (y > 0).float())
            bag /= bag.sum(1, keepdim=True)
            lexical = F.cross_entropy(prior, bag)
            length = F.smooth_l1_loss(count.log(), (valid.sum(1) - 1).float().log())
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


def fit(x, texts, seed, path):
    """Persist learned normalization, weights, training-only vocabulary and loss curve."""
    if len(x) != len(texts) or not len(x):
        raise ValueError("training pairs required")
    configure()
    tokens = [TOKEN.findall(text.lower()) for text in texts]
    if not all(tokens):
        raise ValueError("empty label")
    vocab = sorted({w for seq in tokens for w in seq})
    lookup = {w: i + 1 for i, w in enumerate(vocab)}
    labels = [torch.tensor([lookup[w] for w in seq] + [EOS]) for seq in tokens]
    rows = [_windows(v) for v in x]
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError("nonempty model folder")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = VisualWords(len(vocab) + 1)
        history = _train(model, rows, labels, seed)
    weights = path / "model.safetensors"
    save_file(model.state_dict(), str(weights))
    meta = {
        "format": 1,
        "release": False,
        "vocab": vocab,
        "limit": max(map(len, tokens)),
        "seed": int(seed),
        "examples": len(x),
        "epochs": EPOCHS,
        "loss_token_lexical_length": history,
        "weights": sha256(weights.read_bytes()).hexdigest(),
    }
    (path / "config.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )


class _Generator:
    def __init__(self, model, meta):
        self.model = model.eval()
        self.vocab = meta["vocab"]
        self.limit = meta["limit"]

    @torch.inference_mode()
    def _sentence(self, row):
        state = self.model.encode([_windows(row)])
        ids = torch.tensor([[EOS]])
        hidden = None
        words = []
        for i in range(self.limit):
            scores, hidden = self.model.decode(state, ids, hidden=hidden, offset=i)
            ids = scores.argmax(2)
            token = ids.item()
            if token == EOS:
                break
            words.append(self.vocab[token - 1])
        return " ".join(words).replace("¿ ", "¿").replace(" ?", "?")

    def predict(self, x):
        return [self._sentence(row) for row in x]


def load(path):
    configure()
    path = Path(path)
    meta = json.loads((path / "config.json").read_bytes())
    weights = path / "model.safetensors"
    if (
        meta["format"] != 1
        or meta["release"] is not False
        or meta["weights"] != sha256(weights.read_bytes()).hexdigest()
    ):
        raise ValueError("invalid neural model")
    with torch.random.fork_rng(devices=[]):
        model = VisualWords(len(meta["vocab"]) + 1)
    model.load_state_dict(load_file(str(weights)), strict=True)
    return _Generator(model, meta)
