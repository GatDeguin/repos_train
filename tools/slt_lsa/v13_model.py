"""Weakly supervised V13 motion detector. No string/ID inputs at inference."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .v13_extract import DEPTH

SEEDS = (1301, 1302)
EPOCHS = 8


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(DEPTH))
        self.register_buffer("scale", torch.ones(DEPTH))
        self.project = nn.Sequential(
            nn.Linear(DEPTH, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(0.25)
        )
        self.local = nn.Sequential(
            nn.Linear(144, 32), nn.GELU(), nn.Dropout(0.20), nn.Linear(32, 2)
        )

    def forward(self, x, n):
        if x.ndim != 3 or x.size(0) != len(n) or n.min() < 1 or n.max() > x.size(1):
            raise ValueError("invalid lengths")
        idx = torch.arange(x.size(1))[None, :]
        good = idx < n[:, None]
        h = self.project(((x[good] - self.mu) / self.scale).clamp(-5, 5))
        # Width-three convolution, replicate the edges of each clip individually.
        left = torch.arange(len(h)) - 1
        right = left + 2
        ends = n.cumsum(0) - 1
        left[ends - n + 1] += 1
        right[ends] -= 1
        u = self.local(torch.cat((h[left], h, h[right]), dim=1))
        local = x.new_full((*good.shape, 2), float("-inf"))
        local[good] = u
        # Normalize by duration. A constant clip has the same score at any length.
        z = (torch.logsumexp(local * 2, dim=1) - torch.log(n.float())[:, None]) * 0.5
        return z, local


def batch(x, n, ids):
    lengths = n[ids]
    return x[:, : int(lengths.max())][ids], lengths


def objective(z, y, ep, pos):
    known = y >= 0
    loss = F.binary_cross_entropy_with_logits(
        z, y.clamp_min(0), pos_weight=pos, reduction="none"
    )
    positive = y[:, None, :] == 1
    negative = y[None, :, :] == 0
    pairs = positive & negative & (ep[:, None, None] == ep[None, :, None])
    d = F.softplus(z[None, :, :] - z[:, None, :])
    return loss[known].mean() + 0.5 * (d * pairs).sum() / pairs.sum().clamp_min(1)


def permute(y, ep, seed):
    rng = np.random.default_rng(seed)
    other = y.copy()
    for name in sorted(set(ep)):
        ix = np.flatnonzero(ep == name)
        other[ix] = y[rng.permutation(ix)]
    return other


def fit(x, n, idx, labels, eps, seed, permuted=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Detector()
    groups = np.asarray(eps)[idx]
    y = np.asarray(labels)[idx]
    if permuted:
        y = permute(y, groups, seed)
    ep = torch.as_tensor(np.unique(groups, return_inverse=True)[1])
    y = torch.tensor(y, dtype=torch.float32)
    pos = (y == 0).sum(0) / (y == 1).sum(0).clamp_min(1)
    data = torch.cat([x[i, : n[i]] for i in idx])
    net.mu.copy_(data.mean(0))
    net.scale.copy_(data.std(0, unbiased=False).clamp_min(1e-4))
    del data
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
    history = []
    for _ in range(EPOCHS):
        losses = []
        # Blend short chunks from each episode to obtain within-episode contrasts.
        parts = []
        for g in range(int(ep.max()) + 1):
            ids = rng.permutation(np.flatnonzero(ep.numpy() == g))
            parts.extend(ids[i : i + 16] for i in range(0, len(ids), 16))
        rng.shuffle(parts)
        for i in range(0, len(parts), 8):
            ix = np.concatenate(parts[i : i + 8])
            xx, nnn = batch(x, n, idx[ix])
            opt.zero_grad(set_to_none=True)
            z, _ = net(xx, nnn)
            err = objective(z, y[ix], ep[ix], pos)
            if not torch.isfinite(err):
                raise ValueError("training diverged")
            err.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(float(err.detach()))
        history.append(round(float(np.mean(losses)), 7))
    return net.eval(), history


@torch.inference_mode()
def predict(net, x, n, idx, step=128, keep=False):
    zs = []
    curves = []
    if net.training:
        raise ValueError("inference requires eval mode")
    for i in range(0, len(idx), step):
        xx, lengths = batch(x, n, idx[i : i + step])
        z, local = net(xx, lengths)
        zs.append(z.numpy().astype(float))
        if keep:
            curves.extend(
                [
                    v[:k].numpy().astype(float)
                    for v, k in zip(local, lengths, strict=True)
                ]
            )
    z = np.concatenate(zs)
    if not np.isfinite(z).all():
        raise ValueError("non-finite prediction")
    return z, curves


def calibrate(z, y):
    return np.asarray(
        [np.quantile(z[y[:, j] == 0, j], p) for j, p in enumerate((0.75, 0.89))]
    )


def visible_only(control, labels, t, v):
    x = control.astype(float)
    x = (x - x[t].mean(0)) / np.maximum(x[t].std(0), 1e-4)
    preds = []
    for j in (0, 1):
        k = t[labels[t, j] >= 0]
        y = labels[k, j]
        a = x[k]
        weights = np.linalg.solve(
            a.T @ a + 0.1 * len(k) * np.eye(a.shape[1]), a.T @ (y - y.mean())
        )
        preds.append(x[v] @ weights + y.mean())
    return np.column_stack(preds)
