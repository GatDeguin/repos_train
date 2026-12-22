"""Visual sequence-to-sequence baseline with a separate weak lexical objective."""

from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load
from torch import nn
from torch.nn import functional as F

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v25_train import write_arrays
from .v26_data import verify
from .v30_data import build

SEEDS = (3001, 3007)
EPOCHS = 23
H = 112
PAD, SOS, EOS = 0, 1, 2


def configure(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


class Reader(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.input = nn.Sequential(
            nn.Linear(360, H), nn.LayerNorm(H), nn.GELU(), nn.Dropout(0.22)
        )
        self.time = nn.Sequential(
            nn.Conv1d(H, H, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Conv1d(H, H, 3, stride=2, padding=1),
        )
        self.rnn = nn.GRU(H, H // 2, batch_first=True, bidirectional=True)
        self.norm = nn.LayerNorm(H)
        self.project = nn.Linear(H, H)
        self.lex = nn.Linear(H, n)
        self.word = nn.Embedding(n, H, padding_idx=PAD)
        self.language = nn.GRU(2 * H, H, batch_first=True)
        self.dropout = nn.Dropout(0.20)
        self.mix = nn.Sequential(nn.Linear(3 * H, H), nn.Tanh(), nn.Dropout(0.17))
        self.tokens = nn.Linear(H, n)

    def encode(self, x):
        u = self.input(x)
        v = self.time(u.transpose(1, 2)).transpose(1, 2)
        z = self.norm(
            self.rnn(v)[0] + F.avg_pool1d(u.transpose(1, 2), 4).transpose(1, 2)
        )
        mean = z.mean(1)
        # The weak target is the presence of a word anywhere in the training passage.
        lex = torch.logsumexp(2 * self.lex(z), 1) / 2 - 1.242453324894
        return z, mean, lex

    def decode(self, memory, t, hidden=None):
        z, mean, _ = memory
        if hidden is None:
            hidden = torch.tanh(self.project(mean))[None]
        prev = self.dropout(self.word(t))
        globalcue = mean[:, None].expand(-1, t.shape[1], -1)
        y, h = self.language(torch.cat((prev, globalcue), 2), hidden)
        alpha = F.softmax((y @ z.transpose(1, 2)) / (H**0.5), dim=2)
        ctx = alpha @ z
        return self.tokens(self.mix(torch.cat((y, ctx, globalcue), 2))), h


def norm(x, stats):
    return np.nan_to_num((x - stats[0]) / stats[1], nan=0.0).clip(-5, 5).astype("f")


def train(x, stats, texts, seed):
    configure(seed)
    rng = np.random.default_rng(seed)
    vocab = ["<pad>", "<s>", "</s>"] + sorted({w for s in texts for w in s.split()})
    ids = {w: i for i, w in enumerate(vocab)}
    seq = [[SOS] + [ids[w] for w in s.split()] + [EOS] for s in texts]
    y = torch.zeros((len(x), max(map(len, seq))), dtype=torch.long)
    bow = torch.zeros((len(x), len(vocab)))
    for i, r in enumerate(seq):
        y[i, : len(r)] = torch.tensor(r)
        bow[i, r[1:-1]] = 1
    weight = (len(x) / (bow.sum(0) + 1)).sqrt().clip(1, 20)
    net = Reader(len(vocab))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0023, weight_decay=0.02)
    batch = 48
    xt = torch.tensor(norm(x, stats))
    curve = []
    for epoch in range(EPOCHS):
        perm = rng.permutation(len(x))
        if epoch in (14, 20):
            for g in opt.param_groups:
                g["lr"] *= 0.52
        loss_s = []
        for a in range(0, len(y), batch):
            ii = perm[a : a + batch]
            tok = y[ii, : int((y[ii] > 0).sum(1).max())]
            u = xt[ii, rng.integers(0, 2, size=len(ii))]
            u = (
                u * (torch.rand(len(u), u.size(1), 1) > 0.07)
                + torch.randn_like(u) * 0.035
            )
            memory = net.encode(u)
            prefix = tok[:, :-1].clone()
            prefix[(prefix > EOS) & (torch.rand(prefix.shape) < 0.17)] = PAD
            pred, _ = net.decode(memory, prefix)
            ce = F.cross_entropy(
                pred.flatten(0, 1),
                tok[:, 1:].flatten(),
                ignore_index=PAD,
                label_smoothing=0.025,
            )
            bag = F.binary_cross_entropy_with_logits(
                memory[2], bow[ii], pos_weight=weight
            )
            loss = ce + 6 * bag
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            loss_s.append([ce.item(), bag.item()])
        curve.append(np.mean(loss_s, 0).tolist())
        if epoch % 5 == 0:
            print(seed, epoch, curve[-1], flush=True)
    state = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    state["stats"] = stats
    return state, {
        "vocab": vocab,
        "seed": seed,
        "curve": curve,
        "df": [sum(w in t.split() for t in texts) for w in vocab],
    }


def fit(root):
    x, stats, texts, stamp = build(root)
    print("dataset", x.shape, stamp, flush=True)
    out = root / "r30"
    records = []
    for seed in SEEDS:
        state, rec = train(x, stats, texts, seed)
        rec["weights"] = write_arrays(out / f"net{seed}.safetensors", state)
        records.append(rec)
    return save(
        out / "fit.json",
        {
            "train": stamp,
            "models": records,
            "code": digest(Path(__file__)),
            "rows": len(texts),
        },
    )


def restore(root, stamp):
    configure(SEEDS[0])
    fit = read(root / "r30/fit.json", stamp)
    verify(fit["code"] == digest(Path(__file__)))
    models = []
    stats = None
    for rec in fit["models"]:
        path = root / "r30" / ("net" + str(rec["seed"]) + ".safetensors")
        verify(
            digest(path) == rec["weights"] and rec["vocab"] == fit["models"][0]["vocab"]
        )
        state = load(path.read_bytes())
        w = state.pop("stats")
        if models:
            verify(np.array_equal(w, stats))
        stats = w
        net = Reader(len(rec["vocab"]))
        net.load_state_dict({k: torch.tensor(v) for k, v in state.items()})
        models.append(net.eval())
    return (
        models,
        stats,
        fit["models"][0]["vocab"],
        np.array(fit["models"][0]["df"]),
        fit["rows"],
    )


if __name__ == "__main__":
    print(fit(Path(".")))
