"""Temporal multiple-instance model on one compact 16 Hz pose track at a time."""

import re
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .v6_score import COMMON
from .v11_surface import NEG
from .v13_model import permute
from .v13_signal import signal
from .v15_model import coordinates

SEEDS = (1601, 1602)
EPOCHS = 18
LAGS = (1, 3, 5)
DIMS = (14, 29, 29)
TRAINED = ("real", "frame", "permuted")
TRANSFORMS = ("shuffle", "reverse", "static", "blank", "no_face", "no_hands")
MODES = (*TRAINED, "availability", *TRANSFORMS, *(f"seed{s}" for s in SEEDS))


def terms(text):
    return {
        w
        for w in re.findall(r"\w+", text.lower())
        if w.isalpha() and len(w) >= 4 and w not in COMMON and w not in NEG
    }


def targets(rows, refs, idx):
    # Only the fit subset is visible to vocabulary construction.
    words = [terms(refs[i]["text"]) for i in idx]
    groups = defaultdict(set)
    for i, s in zip(idx, words, strict=True):
        for w in s:
            groups[w].add(rows[i]["group"])
    vocab = sorted(w for w in groups if len(groups[w]) >= 3)
    if not vocab:
        raise ValueError("insufficient vocabulary")
    y = np.array(
        [
            list(rows[i]["y"]) + [int(w in s) for w in vocab]
            for i, s in zip(idx, words, strict=True)
        ],
        dtype="f",
    )
    return vocab, y


def geometry(x):
    """All operations here are per-frame, including the availability masks."""
    z, m = coordinates(x)
    hand = signal(x)["hands"][:, :28].reshape(len(x), 2, 7, 2).astype(float)
    parts = [z[:, :14]]
    masks = [m[:, :14]]
    for j in range(2):
        h = hand[:, j]
        size = np.linalg.norm(h[:, 1], axis=1)[:, None, None].clip(0.02)
        pose = h[:, 1:] / size
        tip = pose[:, 1:]
        links = np.linalg.norm(tip[:, 1:] - tip[:, :-1], axis=2)
        radial = np.linalg.norm(tip - pose[:, :1], axis=2)
        base = z[:, 14 + j * 9 : 23 + j * 9]
        side = np.column_stack([base, pose.reshape(len(x), 12), links, radial[:, :4]])
        parts.append(side)
        masks.append(np.broadcast_to(m[:, 14 + j * 9 : 15 + j * 9], side.shape))
    a = np.column_stack(parts)
    valid = np.column_stack(masks)
    if a.shape != (len(x), sum(DIMS)) or not np.isfinite(a[valid]).all():
        raise ValueError("bad frame geometry")
    return torch.from_numpy(np.where(valid, a, np.nan).astype("f"))


def transform(x, mode):
    if mode == "real":
        return x
    if mode == "shuffle":
        return x[np.random.default_rng(16100 + len(x)).permutation(len(x))]
    if mode == "reverse":
        return x.flip(0)
    if mode == "static":
        return x[len(x) // 2 : len(x) // 2 + 1].expand_as(x)
    if mode == "blank":
        return torch.full_like(x, torch.nan)
    y = x.clone()
    if mode == "no_face":
        y[:, : DIMS[0]] = torch.nan
    elif mode == "no_hands":
        y[:, DIMS[0] :] = torch.nan
    else:
        raise ValueError("unknown intervention")
    return y


def batch(items):
    if not items or min(len(x) for x in items) < 1:
        raise ValueError("empty track")
    return torch.cat(items), torch.tensor([len(x) for x in items], dtype=torch.long)


def neighbors(n):
    ends = n.cumsum(0)
    index = torch.arange(int(ends[-1]))
    ids = torch.repeat_interleave(torch.arange(len(n)), n)
    lo = (ends - n)[ids]
    hi = ends[ids] - 1
    return [(torch.maximum(index - l, lo), torch.minimum(index + l, hi)) for l in LAGS]


def pool(z, n):
    """Length-normalised log-mean-exp. Accumulate in double for exact control ties."""
    a = z.double() * 2
    peak = torch.segment_reduce(a.detach(), "max", lengths=n)
    scaled = (a - torch.repeat_interleave(peak, n, dim=0)).exp()
    return (
        (peak + torch.segment_reduce(scaled, "mean", lengths=n).log()) * 0.5
    ).float()


class Trajectory(nn.Module):
    def __init__(self, width, frame=False):
        super().__init__()
        self.frame = frame
        self.register_buffer("mu", torch.zeros(sum(DIMS)))
        self.register_buffer("sd", torch.ones(sum(DIMS)))
        self.projections = nn.ModuleList(nn.Linear(d, 16) for d in DIMS)
        self.layers = nn.ModuleList(nn.Linear(144, 48) for _ in LAGS)
        self.norms = nn.ModuleList(nn.LayerNorm(48) for _ in LAGS)
        self.drop = nn.Dropout(0.20)
        self.head = nn.Linear(48, width)

    def adapt(self, x):
        ok = x.isfinite()
        count = ok.sum(0).clamp_min(1)
        self.mu.copy_(x.nan_to_num().sum(0) / count)
        var = (x - self.mu).nan_to_num().square().sum(0) / count
        self.sd.copy_(var.sqrt().clamp_min(1e-4))

    def forward(self, x, n):
        if (
            x.ndim != 2
            or x.size(1) != sum(DIMS)
            or int(n.sum()) != len(x)
            or n.min() < 1
        ):
            raise ValueError("invalid tracks")
        a = ((x - self.mu) / self.sd).clamp(-4, 4)
        pieces = []
        for v, layer in zip(a.split(DIMS, 1), self.projections, strict=True):
            pieces.append(F.gelu(layer(v.nan_to_num())) * v[:, :1].isfinite())
        h = torch.cat(pieces, 1)
        ix = None if self.frame else neighbors(n)
        for k, (layer, norm) in enumerate(zip(self.layers, self.norms, strict=True)):
            if self.frame:
                left = right = h
            else:
                j, q = ix[k]
                left, right = h[j], h[q]
            h = norm(h + self.drop(F.gelu(layer(torch.cat((left, h, right), 1)))))
        return pool(self.head(self.drop(h)), n)


def objective(z, y, weights, episode):
    known = y >= 0
    loss = F.binary_cross_entropy_with_logits(
        z, y.clamp_min(0), pos_weight=weights, reduction="none"
    )
    pair = (
        (episode[:, None] == episode[None, :])[:, :, None]
        & (y[:, None, :] == 1)
        & (y[None, :, :] == 0)
    )

    def task(a, b):
        supervised = loss[:, a:b][known[:, a:b]]
        i, j, w = torch.where(pair[:, :, a:b])
        r = F.softplus(z[j, w + a] - z[i, w + a]).sum() / max(1, len(i))
        return supervised.sum() / max(1, supervised.numel()) + 0.6 * r

    return task(0, 2) + task(2, y.shape[1])


def fit(data, y, episodes, mode, seed):
    if mode not in TRAINED or len(data) != len(y) or len(y) != len(episodes):
        raise ValueError("fit inputs")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if mode == "permuted":
        y = permute(y, episodes, 16000)
    labels = torch.from_numpy(y)
    ep = torch.from_numpy(np.unique(episodes, return_inverse=True)[1])
    weights = ((labels == 0).sum(0) / (labels == 1).sum(0).clamp_min(1)).clamp_max(45)
    net = Trajectory(y.shape[1], mode == "frame")
    net.adapt(torch.cat(data))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00025)
    history = []
    for _ in range(EPOCHS):
        chunks = []
        for g in torch.unique(ep):
            ids = rng.permutation(np.flatnonzero(ep.numpy() == int(g)))
            chunks.extend(ids[j : j + 10] for j in range(0, len(ids), 10))
        rng.shuffle(chunks)
        losses = []
        for j in range(0, len(chunks), 5):
            ix = np.concatenate(chunks[j : j + 5])
            x, n = batch([data[i] for i in ix])
            opt.zero_grad(set_to_none=True)
            err = objective(net(x, n), labels[ix], weights, ep[ix])
            if not torch.isfinite(err):
                raise ValueError("invalid objective")
            err.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(float(err.detach()))
        history.append(round(float(np.mean(losses)), 7))
        schedule.step()
    return net.eval(), history


@torch.inference_mode()
def infer(net, data, mode="real", step=16):
    if net.training:
        raise ValueError("inference needs eval mode")
    values = []
    for i in range(0, len(data), step):
        x, n = batch([transform(a, mode) for a in data[i : i + step]])
        values.append(net(x, n).double().numpy())
    v = np.vstack(values)
    if not np.isfinite(v).all():
        raise ValueError("nonfinite predictions")
    return v
