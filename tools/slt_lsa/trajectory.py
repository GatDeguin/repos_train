"""Clip translation with explicit motion, hand-to-head relations and shared visual token logits."""

import argparse
import io
import random
from pathlib import Path

import numpy as np
import sentencepiece as sp
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from .corpus import catalog
from .encode import read
from .model import BOS, EOS, PAD, WIDTH
from .train import get_training, tokens, write
from .transfer import HASH, digest

STEPS = 20
H = 128


def summarize(sequence, steps=STEPS):
    x = torch.as_tensor(sequence, dtype=torch.float32, device="cpu")
    if x.ndim != 2 or x.shape[1] != WIDTH or not len(x) or not x.isfinite().all():
        raise ValueError("invalid visual sequence")
    points = x[:, :202].reshape(-1, 101, 2)
    mask = x[:, 404:505] > 0.5
    a = [9, 10, 11, 12, 13, 14, 17, 38, 17, 38, 17, 38]
    b = [0, 0, 0, 0, 0, 0, 0, 0, 38, 17, 11, 12]
    rel = (points[:, a] - points[:, b]) * (mask[:, a] & mask[:, b])[..., None]
    # Both global wrist location and wrist-relative fingertip aperture.
    fingers = points[:, [21, 25, 29, 33, 37, 42, 46, 50, 54, 58]]
    dist = (
        fingers[:, [0, 0, 0, 0, 5, 5, 5, 5]] - fingers[:, [1, 2, 3, 4, 6, 7, 8, 9]]
    ).norm(dim=-1)
    arm = torch.cat([rel.flatten(1), rel.norm(dim=-1), dist], 1)
    motion = x[:, 202:320]
    z = torch.cat([arm, x[:, :202], motion, motion.abs(), x[:, 508:]], 1)

    def pool(t):
        return F.adaptive_avg_pool1d(t.T[None], steps)[0].T

    mean = pool(z)
    std = (pool(z[:, :246].square()) - mean[:, :246].square()).clamp_min(0).sqrt()
    return torch.cat([mean[:, :482], std, mean[:, 482:]], 1)


class Trajectory(nn.Module):
    def __init__(self, vocab, arm="trajectory"):
        super().__init__()
        self.arm = arm
        if arm not in ("trajectory", "trajectory_pose", "trajectory_rank"):
            raise ValueError(arm)
        self.register_buffer("offset", torch.zeros(1496))
        self.register_buffer("scale", torch.ones(1496))
        self.geom = nn.Sequential(
            nn.Dropout(0.18), nn.Linear(728, H), nn.LayerNorm(H), nn.GELU()
        )
        self.rgb = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(768, H), nn.LayerNorm(H), nn.GELU()
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(H, H, 3, padding=1),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Conv1d(H, H, 3, padding=1),
        )
        self.fuse = nn.Sequential(
            nn.Linear(H * 4, H), nn.LayerNorm(H), nn.GELU(), nn.Dropout(0.22)
        )
        self.register_buffer("length", torch.zeros(H + 1))
        self.words = nn.Linear(H, vocab)
        self.embed = nn.Embedding(vocab, H, padding_idx=PAD)
        self.gru = nn.GRU(2 * H, H, batch_first=True)
        self.query = nn.Linear(H, H)
        self.text = nn.Sequential(
            nn.Linear(2 * H, H),
            nn.LayerNorm(H),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(H, vocab),
        )

    @torch.no_grad()
    def normalize_train(self, x):
        self.offset.copy_(x.mean((0, 1)))
        self.scale.copy_(x.std((0, 1), unbiased=False).clamp_min(0.025))
        z = x[:, :, 728:].flatten(0, 1)
        z = z[z.ne(0).any(-1)]
        if len(z):
            self.offset[728:] = z.mean(0)
            self.scale[728:] = z.std(0, unbiased=False).clamp_min(0.025)

    def encode(self, x):
        visible = x[:, :, 728:].ne(0).any(-1, keepdim=True)
        z = ((x - self.offset) / self.scale).clamp(-4, 4)
        h = self.geom(z[:, :, :728])
        if self.arm != "trajectory_pose":
            if self.training:
                visible = visible & (torch.rand(len(x), 1, 1, device=x.device) > 0.25)
            h = h + 0.55 * self.rgb(z[:, :, 728:]) * visible
        h = h + self.temporal(h.transpose(1, 2)).transpose(1, 2)
        summary = self.fuse(
            torch.cat([h.mean(1), h.amax(1), h[:, :5].mean(1), h[:, -5:].mean(1)], -1)
        )
        return h, summary, self.words(summary)

    def step(self, y, memory, state):
        h, context, lex = memory
        t = self.embed(y)
        if self.training:
            t = t * (torch.rand(*y.shape, 1, device=y.device) > 0.18)
        u, state = self.gru(torch.cat([t, context[:, None].expand_as(t)], -1), state)
        attn = (self.query(u) @ h.transpose(1, 2) / H**0.5).softmax(-1)
        return self.text(torch.cat([u, attn @ h], -1)) + 0.65 * lex[:, None], state

    def forward(self, x, y):
        m = self.encode(x)
        return self.step(y, m, m[1][None].contiguous())[0], m[2]

    @torch.no_grad()
    def fit_length(self, x, sizes):
        # Fit log subword length only on TRAIN, without frame counts or timestamps.
        self.eval()
        z = torch.cat([self.encode(t)[1] for t in x.split(32)]).double().cpu()
        y = torch.tensor(sizes, dtype=torch.float64).log()
        d = z - z.mean(0)
        w = torch.linalg.solve(
            d.T @ d + 40 * torch.eye(H, dtype=d.dtype), d.T @ (y - y.mean())
        )
        self.length[:-1].copy_(w)
        self.length[-1].copy_(y.mean() - z.mean(0) @ w)

    @torch.inference_mode()
    def generate(self, x, max_tokens=96):
        memory = self.encode(x)
        state = memory[1][None].contiguous()
        current = torch.full((len(x), 1), BOS, device=x.device, dtype=torch.long)
        done = torch.zeros(len(x), device=x.device, dtype=torch.bool)
        expected = (
            (memory[1] @ self.length[:-1] + self.length[-1]).exp().clamp(1, max_tokens)
        )
        ids = []
        logs = []
        for i in range(max_tokens):
            logits, state = self.step(current, memory, state)
            # Increase the stop probability gradually once generated text exceeds the
            # learned visual length. Suppress repeated trigrams, never any fixed words.
            if i >= 3:
                old = torch.stack(ids, 1)
                seen = (old[:, :-2] == old[:, -2:-1]) & (old[:, 1:-1] == old[:, -1:])
                logits[:, 0].scatter_add_(1, old[:, 2:], -2.0 * seen.float())
            logits[:, 0, EOS] += 9.0 * (i / expected - 1).clamp_min(0)
            logits[:, 0, [PAD, BOS, 3]] = -torch.inf
            scores, idx = logits[:, 0].log_softmax(-1).max(-1)
            ids.append(idx.masked_fill(done, EOS))
            logs.append(scores)
            current = ids[-1][:, None]
            done = done | (idx == EOS)
            if done.all():
                break
        return (
            torch.stack(ids, 1).tolist(),
            torch.stack(logs, 1).cpu().numpy(),
            memory[2].cpu().numpy(),
        )


def nll_caption(prediction, y):
    loss = F.cross_entropy(
        prediction.transpose(1, 2),
        y[:, 1:],
        ignore_index=PAD,
        reduction="none",
    )
    return loss.sum(1) / y[:, 1:].ne(PAD).sum(1)


def negatives(rows, texts):
    # Prefer the same recording, similar length and equal RGB availability.
    # Never borrow a clip from another split or oppose identical captions.
    candidates = []
    for i, r in enumerate(rows):
        pool = [
            j
            for j, v in enumerate(rows)
            if v["episode"] == r["episode"]
            and texts[i] != texts[j]
            and bool(v["video"]) == bool(r["video"])
        ]
        candidates.append(
            sorted(pool, key=lambda j: abs(len(rows[j]["x"]) - len(r["x"])))[:5]
        )
    return candidates


def fit(rows, x, out, seed, epochs, arm, device):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=False)
    texts = [" ".join(tokens(r["text"])) for r in rows]
    buf = io.BytesIO()
    sp.SentencePieceTrainer.train(
        sentence_iterator=iter(texts),
        model_writer=buf,
        vocab_size=1152,
        pad_id=0,
        bos_id=1,
        eos_id=2,
        unk_id=3,
        model_type="bpe",
        character_coverage=1.0,
        hard_vocab_limit=False,
        shuffle_input_sentence=False,
        num_threads=1,
        minloglevel=2,
    )
    (out / "es.model").write_bytes(buf.getvalue())
    vocab = sp.SentencePieceProcessor(model_proto=buf.getvalue())
    target = [torch.tensor([BOS] + vocab.encode(t) + [EOS]) for t in texts]
    bag = torch.zeros(len(rows), len(vocab))
    for i, y in enumerate(target):
        bag[i, y[1:-1]] = 1
    weight = (
        ((len(rows) - bag.sum(0)) / bag.sum(0).clamp_min(1))
        .sqrt()
        .clamp(1, 12)
        .to(device)
    )
    net = Trajectory(len(vocab), arm)
    net.normalize_train(x)
    x = x.to(device)
    net.to(device)
    bag = bag.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0023, weight_decay=0.025)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00025)
    log = []
    pools = negatives(rows, texts) if arm == "trajectory_rank" else None
    for e in range(epochs):
        rng = random.Random(seed + e)
        order = list(range(len(rows)))
        rng.shuffle(order)
        order.sort(key=lambda i: len(target[i]) // 12)
        batches = [order[j : j + 32] for j in range(0, len(order), 32)]
        rng.shuffle(batches)
        losslog = []
        for ids in batches:
            y = nn.utils.rnn.pad_sequence(
                [target[i] for i in ids], batch_first=True
            ).to(device)
            opt.zero_grad(set_to_none=True)
            if pools is None:
                logits, lex = net(x[ids], y[:, :-1])
            else:
                other = [rng.choice(pools[i]) if pools[i] else i for i in ids]
                paired, all_lex = net(x[ids + other], y[:, :-1].repeat(2, 1))
                logits, mismatch = paired.chunk(2)
                lex = all_lex[: len(ids)]
            nll = F.cross_entropy(
                logits.transpose(1, 2),
                y[:, 1:],
                ignore_index=PAD,
                reduction="none",
                label_smoothing=0.01,
            )
            ce = (nll.sum(1) / y[:, 1:].ne(PAD).sum(1)).mean()
            aux = F.binary_cross_entropy_with_logits(lex, bag[ids], pos_weight=weight)
            loss = ce + 4 * aux
            if pools is not None:
                valid = torch.tensor(
                    [i != j for i, j in zip(ids, other)], device=x.device
                )
                # Stop once the same text has a 0.35 nat/subword advantage.
                rank = F.relu(0.35 + nll_caption(logits, y) - nll_caption(mismatch, y))
                loss = loss + 0.65 * (rank * valid).sum() / valid.sum().clamp_min(1)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losslog.append([ce.item(), aux.item()])
        sched.step()
        log.append(
            {
                "epoch": e + 1,
                "ce": np.mean(losslog, 0)[0],
                "aux": np.mean(losslog, 0)[1],
            }
        )
        if (e + 1) % 5 == 0 or e == 0:
            print(log[-1], flush=True)
    net.fit_length(x, [max(1, len(t) - 2) for t in target])
    save_file(net.cpu().state_dict(), str(out / "adapter.safetensors"))
    write(out / "history.json", log)
    write(
        out / "training.json",
        [{k: v for k, v in r.items() if k not in ("x", "text")} for r in rows],
    )
    write(
        out / "model.json",
        {
            "version": 2,
            "decoding": "stop9-repeat2-v1",
            "arm": arm,
            "seed": seed,
            "epochs": epochs,
            "clips": len(rows),
            "episodes": len({r["episode"] for r in rows}),
            "rgb_count": sum(bool(r["video"]) for r in rows),
            "parameters": sum(p.numel() for p in net.parameters()),
            "backbones": HASH,
            "hashes": {
                n: digest(out / n)
                for n in ("es.model", "training.json", "adapter.safetensors")
            },
            "deployment": False,
        },
    )


def main():
    p = argparse.ArgumentParser()
    for k in ["csv", "root", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--seed", type=int, default=191227)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument(
        "--arm",
        choices=["trajectory", "trajectory_pose", "trajectory_rank"],
        default="trajectory",
    )
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    rows = get_training(catalog(a.csv), a.root)
    x = torch.stack(
        [summarize(read(a.root / "packed" / (r["key"] + ".npz"))["x"]) for r in rows]
    )
    fit(rows, x, a.out, a.seed, a.epochs, a.arm, a.device)


if __name__ == "__main__":
    main()
