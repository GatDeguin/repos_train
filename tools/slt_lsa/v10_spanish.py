"""Learn Spanish from noisy bags of TRAIN concepts, independently of the detector.

The generation API accepts only calibrated detector log-odds. The oracle in the
training audit is a reconstruction diagnostic using TRAIN text, not a visual result.
"""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .assessment import lexical_f1
from .corpus import key, sha
from .evaluate import edit
from .model import BOS, EOS, PAD
from .train import tokens, write
from .transfer import digest
from .v6_data import labels
from .v6_score import COMMON, indicators, load
from .v8_data import MANIFEST, jobs

SEED = 61210
EPOCHS = 22
BATCH = 64
SLOTS = 16
H = 128
D = 80
RESERVED = ["<pad>", "<bos>", "<eos>", "<unk>"]
UNK = 3


def words(text):
    return re.findall(r"\w+|[¿?]", text.lower())


def names_hash(concepts):
    return sha(json.dumps(concepts, ensure_ascii=False, separators=(",", ":")).encode())


def prepare(rows, concepts):
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("language training requires TRAIN only")
    if (
        concepts[:2] != ["@neg", "@q"]
        or not concepts[2:]
        or sorted(set(concepts[2:])) != concepts[2:]
    ):
        raise ValueError("unexpected concept order")
    refs = [r["text"] for r in rows]
    split = [words(t) for t in refs]
    freq = Counter(w for seq in split for w in seq)
    if any(not freq[w] for w in concepts[2:]):
        raise ValueError("concept without TRAIN support")
    vocab = RESERVED + sorted(
        {w for w in freq if freq[w] >= 8} | set(concepts[2:]) | {"¿", "?"}
    )
    index = {w: i for i, w in enumerate(vocab)}
    sequences = [
        torch.tensor([BOS, *(index.get(w, UNK) for w in seq), EOS]) for seq in split
    ]
    present = [set(tokens(t)) for t in refs]
    target = torch.tensor(
        [
            [*labels(t), *(w in bag for w in concepts[2:])]
            for t, bag in zip(refs, present, strict=True)
        ],
        dtype=torch.float,
    )
    return vocab, sequences, target


def corrupt(y, prior, generator):
    """Gaussian evidence plus log prior. The signal and variance share a scale.

    For s fixed the positive/negative conditional means of the added evidence
    are +/-s²/2, with common variance s². The evidence is itself a log ratio.
    Signal strength varies over examples. Some batches of cues are nearly clean.
    """
    scale = torch.rand((len(y), 1), generator=generator)
    s = torch.where(scale > 0.8, 7.0, 1.25 + 4.5 * scale)
    return (
        prior + (y - 0.5) * s.square() + s * torch.randn(y.shape, generator=generator)
    ).clamp(-10, 10)


class Decoder(nn.Module):
    """Attentive GRU with a learned bias for copying a supported surface form."""

    def __init__(self, vocab, concepts, prior):
        super().__init__()
        if (
            prior.shape != (len(concepts),)
            or vocab[:4] != RESERVED
            or len(set(vocab)) != len(vocab)
        ):
            raise ValueError("invalid vocabulary")
        self.register_buffer("prior", prior.float().clone())
        self.register_buffer(
            "lexicon", torch.tensor([vocab.index(w) for w in concepts[2:]])
        )
        self.embed = nn.Embedding(len(vocab), D, padding_idx=PAD)
        self.key = nn.Linear(D, H)
        self.query = nn.Linear(H, H)
        self.context = nn.Sequential(nn.Linear(D + 6, H), nn.LayerNorm(H), nn.Tanh())
        self.gru = nn.GRU(D + H, H, batch_first=True)
        self.dropout = nn.Dropout(0.14)
        self.result = nn.Sequential(
            nn.Linear(H + D + H, H),
            nn.LayerNorm(H),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(H, len(vocab)),
        )
        self.copy_bias = nn.Sequential(nn.Linear(5, 24), nn.Tanh(), nn.Linear(24, 1))
        self.length = nn.Linear(H, 1)

    def encode(self, z):
        if (
            z.ndim != 2
            or z.size(1) != self.prior.numel()
            or not len(z)
            or not torch.isfinite(z).all()
        ):
            raise ValueError("expected finite [batch, concepts] log-odds")
        z = z.float().clamp(-10, 10)
        odds = z[:, 2:]
        # Include a modest prior correction to keep informative low-frequency words.
        priority = odds - 0.25 * self.prior[2:]
        idx = priority.argsort(dim=1, descending=True, stable=True)[:, :SLOTS]
        raw = odds.gather(1, idx)
        delta = raw - self.prior[2:][idx]
        ids = self.lexicon[idx]
        emb = self.embed(ids)
        p = raw.sigmoid()
        weights = (0.5 * raw + 0.5 * delta).clamp(-8, 8).softmax(1)
        cues = (emb * weights.unsqueeze(-1)).sum(1)
        states = self.context(
            torch.cat(
                [
                    cues,
                    z[:, :2].sigmoid(),
                    z[:, :2] * 0.2,
                    p.sum(1, keepdim=True) * 0.25,
                    p.amax(1, keepdim=True),
                ],
                1,
            )
        )
        return states, ids, emb, self.key(emb), raw, delta

    def step(self, x, memory, state, count, valid=None):
        context, ids, emb, keys, raw, delta = memory
        ctx = context[:, None].expand(-1, x.size(1), -1)
        y, state = self.gru(torch.cat([self.dropout(self.embed(x)), ctx], -1), state)
        cumulative = (x[:, :, None] == ids[:, None]).float().cumsum(1) + count[:, None]
        compat = (self.query(y) @ keys.transpose(1, 2)) / math.sqrt(H)
        confidence = raw[:, None].expand_as(compat)
        relative = delta[:, None].expand_as(compat)
        attention = (compat + 0.65 * confidence - 0.25 * cumulative).softmax(-1)
        joined = torch.cat([y, attention @ emb, ctx], -1)
        # The bias learns when reuse is justified, without forcing exact matches.
        features = torch.stack(
            [
                compat,
                confidence * 0.2,
                relative * 0.2,
                cumulative.clamp_max(3),
                attention,
            ],
            -1,
        )
        src = self.copy_bias(features).squeeze(-1)
        targets = ids[:, None].expand_as(src)
        if valid is not None:
            joined, targets, src = joined[valid], targets[valid], src[valid]
        result = self.result(joined)
        result.scatter_add_(-1, targets, src)
        return result, state, cumulative[:, -1]

    def loss(self, z, seq):
        mem = self.encode(z)
        t = seq[:, 1:]
        valid = t != PAD
        logits, _, _ = self.step(
            seq[:, :-1], mem, mem[0][None].contiguous(), torch.zeros_like(mem[1]), valid
        )
        truth = t[valid]
        weight = torch.where(truth == UNK, 0.28, 1.0)
        ce = F.cross_entropy(logits, truth, reduction="none")
        penalty = F.smooth_l1_loss(
            self.length(mem[0]).squeeze(1), valid.sum(1).float().log()
        )
        return (ce * weight).sum() / weight.sum() + 0.25 * penalty

    @torch.inference_mode()
    def generate(self, z, limit=64):
        if self.training or limit <= 0:
            raise ValueError("inference requires eval mode and a positive limit")
        memory = self.encode(z)
        state = memory[0][None].contiguous()
        count = torch.zeros_like(memory[1])
        current = torch.full((len(z), 1), BOS, dtype=torch.long, device=z.device)
        done = torch.zeros(len(z), dtype=torch.bool, device=z.device)
        expected = self.length(memory[0]).squeeze(1).exp().clamp(1, limit)
        output = []
        for i in range(limit):
            pred, state, count = self.step(current, memory, state, count)
            scores = pred[:, 0]
            scores[:, [PAD, BOS, UNK]] = -torch.inf
            if len(output) >= 2:
                past = torch.stack(output, 1)
                repeat = past[:, :-1] == past[:, -1:]
                scores.scatter_add_(1, past[:, 1:], -2.5 * repeat.float())
            scores[:, EOS] += 6 * (i / expected - 1).clamp_min(0)
            nxt = scores.argmax(1).masked_fill(done, EOS)
            output.append(nxt)
            current = nxt[:, None]
            done |= nxt == EOS
            if done.all():
                break
        return torch.stack(output, 1).tolist()


class Spanish:
    """Load the frozen, shared decoder and translate batches of detector logits."""

    def __init__(self, root, device="cpu"):
        root = Path(root)
        self.config = load(root / "model.json")
        cfg = self.config
        path = root / "decoder.safetensors"
        if (
            cfg["version"] != 10
            or cfg["manifest"] != MANIFEST
            or digest(path) != cfg["weights"]
        ):
            raise ValueError("invalid language checkpoint")
        self.vocab = cfg["vocab"]
        self.concepts = cfg["concepts"]
        if cfg["concept_hash"] != names_hash(self.concepts) or cfg[
            "vocab_hash"
        ] != names_hash(self.vocab):
            raise ValueError("token mapping changed")
        self.net = Decoder(self.vocab, self.concepts, torch.zeros(len(self.concepts)))
        ids = self.net.lexicon.clone()
        self.net.load_state_dict(load_file(str(path)))
        if not torch.equal(ids, self.net.lexicon):
            raise ValueError("inconsistent copy vocabulary")
        self.net.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def generate(self, logits):
        z = torch.as_tensor(logits, dtype=torch.float, device=self.device)
        result = []
        for seq in self.net.generate(z):
            stop = seq.index(EOS) if EOS in seq else len(seq)
            text = (
                " ".join(self.vocab[i] for i in seq[:stop])
                .replace("¿ ", "¿")
                .replace(" ?", "?")
            )
            result.append({"text": text, "terminated": stop < len(seq)})
        return result


def audit(decoder, rows, targets):
    refs = [r["text"] for r in rows]
    truth = [set(tokens(t)) & set(decoder.concepts[2:]) for t in refs]
    estimates = {}
    perfect = 20 * targets - 10
    for label, z in (
        ("oracle_train", perfect),
        ("shift_train", perfect.roll(1, 0)),
        ("prior", decoder.net.prior[None]),
    ):
        result = [v for b in z.split(64) for v in decoder.generate(b)]
        if label == "prior":
            result = result * len(rows)
        hyps = [v["text"] for v in result]
        metrics = {
            "n": len(rows),
            "terminated": sum(v["terminated"] for v in result),
            "content": mean(
                lexical_f1(r, h, COMMON) for r, h in zip(refs, hyps, strict=True)
            ),
            "wer": sum(
                edit(tokens(r), tokens(h)) for r, h in zip(refs, hyps, strict=True)
            )
            / sum(len(tokens(t)) for t in refs),
            "exact": sum(words(r) == words(h) for r, h in zip(refs, hyps, strict=True)),
            "concept_hits": sum(
                len(a & set(tokens(h))) for a, h in zip(truth, hyps, strict=True)
            ),
            "reference_concepts": sum(map(len, truth)),
            "digest": sha(json.dumps(result, ensure_ascii=False).encode()),
        }
        for k, i in (("neg", 0), ("question", 2)):
            flag = [
                (indicators(r)[0 if i == 0 else 1], indicators(h)[i])
                for r, h in zip(refs, hyps, strict=True)
            ]
            metrics[k] = (
                2 * sum(a and b for a, b in flag) / max(1, sum(a + b for a, b in flag))
            )
        estimates[label] = metrics
        print(label, metrics, flush=True)
    return estimates


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "training", "concepts", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    rows = [r for r, _ in jobs(a.csv, a.training)]
    concepts = load(a.concepts)
    vocab, seq, y = prepare(rows, concepts)
    if not a.check:
        if a.out.exists():
            raise FileExistsError("use a new output directory or --check")
        prior = ((y.sum(0) + 0.5) / (len(y) + 1)).logit()
        net = Decoder(vocab, concepts, prior)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0035, weight_decay=0.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, EPOCHS, eta_min=0.00045
        )
        g = torch.Generator().manual_seed(SEED + 12)
        print(
            "TRAIN",
            len(rows),
            len(concepts),
            len(vocab),
            sum(w.numel() for w in net.parameters()),
            flush=True,
        )
        history = []
        for epoch in range(EPOCHS):
            random_order = torch.randperm(len(rows), generator=g)
            y_noisy = corrupt(y, prior, g)
            loss_log = []
            for pool in random_order.split(BATCH * 10):
                ordered = sorted(pool.tolist(), key=lambda i: len(seq[i]))
                for j in range(0, len(ordered), BATCH):
                    ids = ordered[j : j + BATCH]
                    batch = nn.utils.rnn.pad_sequence(
                        [seq[i] for i in ids], batch_first=True
                    )
                    opt.zero_grad(set_to_none=True)
                    loss = net.loss(y_noisy[ids], batch)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        net.parameters(), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
                    loss_log.append(loss.detach())
            schedule.step()
            history.append(float(torch.stack(loss_log).mean()))
            print("epoch", epoch + 1, history[-1], flush=True)
        a.out.mkdir(parents=True)
        dest = a.out / "decoder.safetensors"
        save_file(net.state_dict(), str(dest))
        cfg = {
            "version": 10,
            "manifest": MANIFEST,
            "order": sha("".join(key(r) for r in rows).encode()),
            "seed": SEED,
            "epochs": EPOCHS,
            "batch": BATCH,
            "vocab": vocab,
            "concepts": concepts,
            "concept_hash": names_hash(concepts),
            "vocab_hash": names_hash(vocab),
            "weights": digest(dest),
            "loss": history,
        }
        write(a.out / "model.json", cfg)
    sp = Spanish(a.out)
    if sp.concepts != concepts or sp.vocab != vocab:
        raise ValueError("TRAIN vocabulary mismatch")
    result = audit(sp, rows, y)
    audit_path = a.out / "audit.json"
    if a.check:
        if load(audit_path) != result:
            raise ValueError("TRAIN reconstruction changed")
    else:
        write(audit_path, result)


if __name__ == "__main__":
    main()
