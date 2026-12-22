"""Local word evidence from recording-level weak supervision. No text at inference."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load
from torch import nn
from torch.nn import functional as F

from .transfer import digest
from .v15_text_score import read
from .v16_model import geometry
from .v21_data import save
from .v22_features import arms
from .v24_motion import block
from .v25_train import write_arrays
from .v26_data import verify
from .v30_data import historical, legacy, tokens
from .v30_model import configure
from .v30_score import STOP

TRAIN = "7a5e80d4860e32cd148ac387ac68a61e5083652858a3062e5729b9d60d173e1e"
SEEDS = (3101, 3107)
D = 176
WIDTH = 96
EPOCHS = 28
RATE = 12.5


def frame(x):
    verify(x.ndim == 2 and x.shape[1] == 505 and len(x) > 1 and np.isfinite(x).all())
    hand = block(x)
    shape = np.where(hand[:, :, 44:] != 0, hand[:, :, :44], np.nan)
    z = np.column_stack(
        (arms(x), geometry(x).numpy(), shape.reshape(len(x), -1))
    ).astype("f")
    verify(z.shape[1] == D)
    return np.clip(z, -6, 6)


def normalize(z, stats):
    q = (z - stats[0]) / stats[1]
    # Do not interpret a missing-to-present transition as motion.
    v = np.diff(q, axis=0, prepend=q[:1])
    return (
        np.nan_to_num(np.column_stack((q, v)), nan=0.0, posinf=0.0, neginf=0.0)
        .clip(-4.0, 4.0)
        .astype("f")
    )


def vocabulary(texts, groups):
    counts = Counter(w for y in texts for w in set(y) - STOP)
    profiles = {}
    for w, n in sorted(counts.items()):
        if n < 3:
            continue
        ix = tuple(i for i, y in enumerate(texts) if w in y)
        if len({groups[i] for i in ix}) >= 2:
            profiles.setdefault(ix, []).append(w)
    return sorted(v[0] for v in profiles.values() if len(v) == 1), [
        v for v in profiles.values() if len(v) > 1
    ]


def records(root):
    expected = read(root / "r30/train.json", TRAIN)
    rows = list(legacy(root)) + list(historical(root))
    t = [tokens(y) for _, _, y, _ in rows]
    verify(
        [" ".join(y) for y in t] == expected["texts"]
        and expected["sources"] == {k: h for k, _, _, h in rows}
    )
    vocab, tied = vocabulary(t, [r[-1] for r in rows])
    inputs = []
    for k, p, _, h in rows:
        if len(p) == 1:
            x = p[0]
            n = round(len(x) * RATE / 16)
            ix = np.linspace(0, len(x) - 1, n)
            p = [x[np.floor(ix).astype(int)], x[np.ceil(ix).astype(int)]]
        inputs.append(np.stack([frame(x[: min(map(len, p))]) for x in p]))
    z = np.concatenate(inputs, axis=1)
    stats = np.stack(
        [np.nanmean(z, axis=(0, 1)), np.nanstd(z, axis=(0, 1)).clip(0.035)]
    )
    verify(np.isfinite(stats).all())
    return [[normalize(x, stats) for x in row] for row in inputs], stats, t, vocab, tied


class Local(nn.Module):
    """Receptive field 13 frames, plus one previous frame for the differences."""

    def __init__(self, n):
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(2 * D, WIDTH), nn.LayerNorm(WIDTH), nn.GELU(), nn.Dropout(0.18)
        )
        self.conv = nn.Sequential(
            nn.Conv1d(WIDTH, WIDTH, 5, padding=2),
            nn.GELU(),
            nn.Dropout(0.16),
            nn.Conv1d(WIDTH, WIDTH, 5, padding=4, dilation=2),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(WIDTH), nn.Dropout(0.14), nn.Linear(WIDTH, n)
        )

    def forward(self, x, phase=None):
        z = self.inp(x)
        h = z + self.conv(z.transpose(1, 2)).transpose(1, 2)
        return self.head(h if phase is None else h[:, phase::3])


def bags(logits, lengths):
    t = torch.arange(logits.size(1))
    mask = t[None, :] < lengths[:, None]
    v = logits.masked_fill(~mask[:, :, None], -1e6)
    return torch.logsumexp(v * 2, dim=1) / 2 - 0.5 * lengths.float().log()[:, None], v


def fit_one(items, labels, words, seed, kind):
    configure(seed)
    rng = np.random.default_rng(seed)
    n = len(items)
    sizes = np.array([len(x[0]) for x in items])
    net = Local(len(words))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.025)
    look = {w: i for i, w in enumerate(words)}
    truth = torch.zeros((n, len(words)))
    order = torch.zeros_like(truth)
    if kind == "permuted":
        labels = [labels[j] for j in np.random.default_rng(3109).permutation(n)]
    for i, s in enumerate(labels):
        for j, w in enumerate(s):
            if w in look:
                truth[i, look[w]] = 1
                order[i, look[w]] = (j + 0.5) / len(s)
    counts = truth.sum(0)
    weight = ((n - counts) / counts.clamp(1)).sqrt().clamp(1, 18)
    base = torch.log((counts * weight + 0.2) / (n - counts + 0.2))
    with torch.no_grad():
        net.head[-1].bias.copy_(base - 1)
    curve = []
    for epoch in range(EPOCHS):
        if epoch in (16, 24):
            opt.param_groups[0]["lr"] *= 0.48
        sequence = np.argsort(sizes * rng.uniform(0.72, 1.28, n))
        batches = np.array_split(sequence, 35)
        losses = []
        for bi in rng.permutation(len(batches)):
            ix = batches[bi]
            limits = torch.tensor(sizes[ix])
            x = torch.zeros((len(ix), limits.max().item(), 2 * D))
            for row, i in enumerate(ix):
                a = items[i][rng.integers(2)]
                x[row, : len(a)] = torch.from_numpy(a)
            x = x * (torch.rand(len(ix), 1, 2 * D) > 0.1) + 0.032 * torch.randn_like(x)
            phase = int(rng.integers(3))
            limits = (limits + 2 - phase) // 3
            score, track = bags(net(x, phase), limits)
            y = truth[ix]
            bce = F.binary_cross_entropy_with_logits(score, y, pos_weight=weight)
            a, b = y.nonzero(as_tuple=True)
            # Contrast complete bags against distractors in the minibatch.
            contrast = -F.log_softmax(score - base, dim=1)[a, b].mean()
            # A broad auxiliary timing prior, never required by prediction.
            times = (torch.arange(track.size(1)) + 0.5) / limits[a, None]
            align = (
                (
                    torch.softmax(track[a, :, b] * 2, dim=1)
                    * (times - order[ix][a, b, None]) ** 2
                ).sum(1)
            ).mean()
            loss = bce + 0.013 * contrast + 0.027 * align
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            losses.append([x.item() for x in [bce, contrast, align]])
        curve.append(np.mean(losses, axis=0).tolist())
        if epoch % 7 == 0:
            print(kind, seed, epoch, curve[-1], flush=True)
    return (
        {k: v.detach().numpy() for k, v in net.state_dict().items()},
        curve,
        base.numpy(),
        counts.numpy(),
    )


def fit(root, kind):
    configure(SEEDS[0])
    a, stats, t, w, amb = records(root)
    folder = root / "r31"
    folder.mkdir(exist_ok=True)
    print("intake", len(t), len(w), len(amb), flush=True)
    fitted = []
    for seed in SEEDS:
        state, curve, base, df = fit_one(a, t, w, seed, kind)
        path = folder / f"{kind}{seed}.safetensors"
        sha = write_arrays(path, dict(state, stats=stats, base=base, df=df))
        fitted.append({"file": path.name, "sha": sha, "curve": curve})
    return save(
        folder / (kind + ".json"),
        {
            "code": digest(Path(__file__)),
            "kind": kind,
            "train": TRAIN,
            "vocab": w,
            "tied": amb,
            "models": fitted,
        },
    )


def restore(root, kind, stamp):
    configure(SEEDS[0])
    meta = read(root / f"r31/{kind}.json", stamp)
    verify(
        meta["code"] == digest(Path(__file__))
        and meta["kind"] == kind
        and meta["train"] == TRAIN
    )
    nets = []
    prior = ()
    for rec in meta["models"]:
        p = root / "r31" / rec["file"]
        verify(digest(p) == rec["sha"])
        d = load(p.read_bytes())
        stat = [d.pop(k) for k in ("stats", "base", "df")]
        if nets:
            verify(all(np.array_equal(a, b) for a, b in zip(stat, prior, strict=True)))
        prior = stat
        m = Local(len(meta["vocab"]))
        m.load_state_dict({k: torch.tensor(v) for k, v in d.items()})
        nets.append(m.eval())
    return nets, meta["vocab"], *prior


if __name__ == "__main__":
    verify(sys.argv[1] in ("local", "permuted"))
    print(fit(Path("."), sys.argv[1]))
