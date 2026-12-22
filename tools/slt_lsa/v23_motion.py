"""Window-level scores under clip-level supervision. No text or time metadata."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .v16_model import geometry
from .v17_features import smooth
from .v22_features import arms, baseline

BINS = 64
WIDTH = 16
SEEDS = (2301, 2302)
TAGS = ("v23", "v17", "posture", "edges", "energy", "masks", "duration")


def sample(x):
    # Nearest observation, so missing points are never interpolated here.
    if x.ndim != 2 or x.shape[1] != 505 or len(x) < 12 or not np.isfinite(x).all():
        raise ValueError("invalid pose")
    return x[np.rint(np.linspace(0, len(x) - 1, BINS)).astype(int)]


def geometry_rows(x):
    return np.column_stack([arms(x), geometry(x).numpy()])


def average(a, axis):
    valid = np.isfinite(a)
    return np.where(valid, a, 0.0).sum(axis) / valid.sum(axis).clip(1)


def motion(z):
    # Keep windows separated so smoothing never sees a neighboring sign.
    ix = np.arange(0, BINS - WIDTH + 1, 2)[:, None] + np.arange(WIDTH)
    raw = z[ix]
    y = smooth(raw.transpose(1, 0, 2)).transpose(1, 0, 2)
    n = len(y)
    mu = average(y, 1)
    frames = average(y.reshape(n, 4, 4, -1), 2)
    rel = frames - mu[:, None]
    rel = np.where(np.isfinite(y.reshape(n, 4, 4, -1)).any(2), rel, 0)
    vel = np.where(np.isfinite(y[:, 1:-1]), y[:, 2:] - y[:, :-2], np.nan)
    signed = average(vel.reshape(n, 2, 7, -1), 2)
    return np.column_stack(
        [
            mu,
            np.sqrt(average((y - mu[:, None]) ** 2, 1)),
            rel.reshape(n, -1),
            signed.reshape(n, -1),
            average(abs(vel), 1),
        ]
    ).astype("f")


def cues(x, only=False):
    a = sample(x)
    z = geometry_rows(a)
    out = {"v23": motion(z)}
    if only:
        return out
    ix = np.arange(0, BINS - 24 + 1, 2)[:, None] + np.arange(24)
    out["v17"] = baseline(smooth(z[ix, 16:].transpose(1, 0, 2)).transpose(1, 0, 2))
    # Use original observations for the order-free statistic, not duplicates.
    h = geometry_rows(x)
    m = average(h, 0)
    out["posture"] = np.r_[m, np.sqrt(average((h - m) ** 2, 0))][None]
    out["edges"] = np.nan_to_num(z[[0, -1]]).reshape(1, -1)
    energy = np.linalg.norm(
        np.nan_to_num(np.diff(z[:, 6:10], axis=0)).reshape(-1, 2, 2), axis=2
    )
    out["energy"] = energy.reshape(1, 7, 9, 2).mean(2).reshape(1, -1)
    out["masks"] = np.stack(
        [
            a[:, 404 + i : 404 + j].astype(float).mean(1)
            for i, j in [(0, 17), (17, 38), (38, 59), (59, 101)]
        ],
        1,
    ).reshape(1, -1)
    out["duration"] = np.array([[np.log(len(x))]])
    return {k: v.astype("f") for k, v in out.items()}


def aggregate(scores):
    # Smooth maximum with length normalization. Every clip has the same grid.
    return (torch.logsumexp(scores * 2, dim=1) - float(np.log(scores.shape[1]))) / 2


class Instance(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("mu", torch.zeros(width))
        self.register_buffer("sd", torch.ones(width))
        self.net = nn.Sequential(
            nn.Linear(width, 32), nn.Tanh(), nn.Dropout(0.25), nn.Linear(32, 3)
        )

    def forward(self, x):
        return self.net(((x - self.mu) / self.sd).clamp(-3, 3))


def fit(xs, ys, seed):
    if len(xs) != len(ys) or set(ys) != {0, 1, 2}:
        raise ValueError("missing intent")
    torch.manual_seed(seed)
    x = torch.tensor(np.stack(xs), dtype=torch.float32)
    y = torch.tensor(ys, dtype=torch.long)
    net = Instance(x.shape[-1])
    net.mu.copy_(x.mean((0, 1)))
    net.sd.copy_(x.std((0, 1), unbiased=False).clamp_min(1.0e-4))
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.03)
    w = 1 / torch.bincount(y).float()
    history = []
    for _ in range(60):
        opt.zero_grad()
        pred = aggregate(net(x))
        loss = F.cross_entropy(pred, y, weight=w, label_smoothing=0.05)
        loss.backward()
        opt.step()
        history.append(float(loss.detach()))
    return net.eval(), history


@torch.inference_mode()
def predict(net, x):
    s = net(torch.tensor(x[None], dtype=torch.float32))
    logits = aggregate(s)[0].numpy()
    return logits, s[0].numpy()


def locate(x, local, cls):
    if local.shape != ((BINS - WIDTH) // 2 + 1, 3) or cls not in range(3):
        raise ValueError("bad window scores")
    margin = local[:, cls] - np.delete(local, cls, axis=1).max(1)
    n = len(x)
    length = round(n * WIDTH / BINS)
    at = int(margin.argmax())
    j = round((n - length) * at / (len(local) - 1))
    # Energy measured in the original track, independently of the prediction.
    wrists = arms(x)[:, 6:10]
    step = np.diff(wrists, axis=0)

    def energy(i):
        return float(
            np.linalg.norm(np.nan_to_num(step[i : i + length - 1]), axis=1).mean()
        )

    options = [i for i in range(n - length + 1) if i + length <= j or i >= j + length]
    if not options:
        raise ValueError("no comparator")
    target = energy(j)
    control = min(options, key=lambda t: (abs(energy(t) - target), t))
    return [j, j + length], [control, control + length], [target, energy(control)]


def intervene(x, window, kind="turn"):
    a, b = window
    if not (0 <= a < b <= len(x)):
        raise ValueError("bad window")
    out = x.copy()
    if kind == "turn":
        out[a:b] = x[a:b][::-1]
    elif kind == "bridge":
        # Only measured coordinates at both ends and in the current observation.
        left = max(a - 1, 0)
        right = min(b, len(x) - 1)
        seen = x[:, 404:505].astype(bool)
        valid = seen[left] & seen[right] & seen[a:b]
        f = (np.arange(a, b) - left) / max(1, right - left)
        q = (1 - f[:, None]) * x[left, :202] + f[:, None] * x[right, :202]
        out[a:b, :202] = np.where(valid.repeat(2, axis=1), q, x[a:b, :202])
    else:
        raise ValueError("bad intervention")
    return out
