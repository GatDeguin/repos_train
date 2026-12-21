"""One fixed, secondary sequence-to-sequence control for V10.

Detector.prepare extracts pose intervals. A bidirectional GRU retains their
order and the text decoder attends to each interval. Concept targets are used
only for an auxiliary TRAIN loss. The decoder receives no detected labels,
transcripts, candidate translations, corpus IDs or target lengths.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from .assessment import lexical_f1
from .corpus import sha
from .evaluate import edit
from .model import BOS, EOS, PAD
from .train import tokens
from .transfer import digest
from .v6_score import COMMON, load
from .v9_data import save
from .v10_loop import batch, buckets, cache, cohort, design, prepare, targets
from .v10_mil import Detector, FeatureDropout
from .v10_spanish import RESERVED, UNK, D, Decoder, H, Spanish, names_hash, words

SEED = 61201
EPOCHS = 18
BUDGET = 1500
BATCH = 36
TRAIN_SHA = "ae2b42929a3b9a267b46d10fb5144b727df3b007a2a36e4b3f7a76efc2459156"
TEXT_SHA = "92ac42befd46cee8b5edea53493b9907d29674f19f6130099e42b761a2a63b55"


class Temporal(nn.Module):
    def __init__(self, vocab, concepts):
        super().__init__()
        self.start = nn.Sequential(
            FeatureDropout(0.12),
            nn.Linear(Detector.FEATURES, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )
        self.encoder = nn.GRU(96, H // 2, batch_first=True, bidirectional=True)
        self.norm = nn.LayerNorm(H)
        self.context = nn.Sequential(nn.Linear(2 * H, H), nn.LayerNorm(H), nn.Tanh())
        self.aux = nn.Linear(H, len(concepts))
        self.key = nn.Linear(H, H)
        self.value = nn.Linear(H, D)
        text = Decoder(vocab, concepts, torch.zeros(len(concepts)))
        self.embed = text.embed
        self.gru = text.gru
        self.query = text.query
        self.result = text.result
        self.length = text.length
        self.dropout = nn.Dropout(0.17)

    def initialize(self, language):
        for name in ("embed", "gru", "query", "result", "length"):
            getattr(self, name).load_state_dict(getattr(language, name).state_dict())

    def encode(self, z, n):
        if (
            z.ndim != 3
            or z.size(-1) != Detector.FEATURES
            or n.shape != (len(z),)
            or n.dtype != torch.long
            or (n < 1).any()
            or (n > z.size(1) * 4).any()
            or not torch.isfinite(z).all()
        ):
            raise ValueError("invalid temporal features")
        count = (n + 3) // 4
        keep = torch.arange(z.size(1), device=z.device)[None] < count[:, None]
        h = self.start(z)
        packed = pack_padded_sequence(
            h, count.cpu(), batch_first=True, enforce_sorted=False
        )
        output, final = self.encoder(packed)
        seq, _ = pad_packed_sequence(output, batch_first=True, total_length=z.size(1))
        seq = self.norm(seq).masked_fill(~keep[:, :, None], 0)
        avg = seq.sum(1) / count[:, None]
        summary = self.context(torch.cat([avg, final[0], final[1]], 1))
        return summary, self.key(seq), self.value(seq), keep

    def step(self, x, mem, state, valid=None):
        summary, keys, values, keep = mem
        ctx = summary[:, None].expand(-1, x.size(1), -1)
        y, state = self.gru(torch.cat([self.dropout(self.embed(x)), ctx], -1), state)
        logits = (self.query(y) @ keys.transpose(1, 2)) / math.sqrt(H)
        att = logits.masked_fill(~keep[:, None], -torch.inf).softmax(-1)
        joined = torch.cat([y, att @ values, ctx], -1)
        if valid is not None:
            joined = joined[valid]
        return self.result(joined), state

    def loss(self, z, n, seq, y, weights):
        mem = self.encode(z, n)
        t = seq[:, 1:]
        valid = t != PAD
        logits, _ = self.step(seq[:, :-1], mem, mem[0][None].contiguous(), valid)
        truth = t[valid]
        w = torch.where(truth == UNK, 0.28, 1.0)
        ce = (F.cross_entropy(logits, truth, reduction="none") * w).sum() / w.sum()
        length = F.smooth_l1_loss(
            self.length(mem[0]).squeeze(1), valid.sum(1).float().log()
        )
        aux = F.binary_cross_entropy_with_logits(
            self.aux(mem[0]), y, pos_weight=weights
        )
        return ce + 0.25 * length + 0.75 * aux

    @torch.inference_mode()
    def generate(self, z, n, limit=64):
        if self.training or limit <= 0:
            raise ValueError("inference requires eval mode and a positive limit")
        mem = self.encode(z, n)
        state = mem[0][None].contiguous()
        current = torch.full((len(z), 1), BOS, dtype=torch.long, device=z.device)
        done = torch.zeros(len(z), dtype=torch.bool, device=z.device)
        expected = self.length(mem[0]).squeeze(1).exp().clamp(1, limit)
        output = []
        for i in range(limit):
            pred, state = self.step(current, mem, state)
            scores = pred[:, 0]
            scores[:, [PAD, BOS, UNK]] = -torch.inf
            if i >= 2:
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


def encode_text(rows, vocab):
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("expected TRAIN captions")
    index = {word: j for j, word in enumerate(vocab)}
    return [
        torch.tensor([BOS, *(index.get(w, UNK) for w in words(r["text"])), EOS])
        for r in rows
    ]


def fit(items, rows, language):
    torch.manual_seed(SEED)
    net = Temporal(language.vocab, language.concepts)
    net.initialize(language.net)
    seq = encode_text(rows, language.vocab)
    y = targets(rows, language.concepts)
    count = y.sum(0)
    weights = ((len(y) - count) / (count + 0.5)).sqrt().clamp(1, 12)
    old, new = [], []
    for k, w in net.named_parameters():
        (
            old
            if k.split(".")[0] in {"embed", "gru", "query", "length", "result"}
            else new
        ).append(w)
    optimizer = torch.optim.AdamW(
        [{"params": old, "lr": 0.001}, {"params": new, "lr": 0.003}], weight_decay=0.015
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, EPOCHS, eta_min=0.00025
    )
    history = []
    for i in range(EPOCHS):
        losses = []
        for ix in buckets(items, SEED + i, bs=BATCH):
            z, n = batch(items, ix)
            t = pad_sequence([seq[j] for j in ix], batch_first=True)
            optimizer.zero_grad(set_to_none=True)
            loss = net.loss(z, n, t, y[ix], weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            losses.append(loss.detach())
        schedule.step()
        history.append(float(torch.stack(losses).mean()))
        print("epoch", i + 1, history[-1], flush=True)
    return net, history


class Direct:
    def __init__(self, root):
        root = Path(root)
        self.config = load(root / "model.json")
        cfg = self.config
        path = root / "decoder.safetensors"
        if (
            cfg["version"] != 10
            or cfg["arm"] != "direct"
            or cfg["epochs"] != EPOCHS
            or cfg["seed"] != SEED
            or cfg["training"] != TRAIN_SHA
            or cfg["language"] != TEXT_SHA
            or cfg["weights"] != digest(path)
        ):
            raise ValueError("wrong sequence checkpoint")
        self.vocab = cfg["vocab"]
        self.concepts = cfg["concepts"]
        if (
            self.vocab[:4] != RESERVED
            or cfg["vocab_hash"] != names_hash(self.vocab)
            or cfg["concept_hash"] != names_hash(self.concepts)
        ):
            raise ValueError("wrong vocabulary")
        self.net = Temporal(self.vocab, self.concepts)
        self.net.load_state_dict(load_file(str(path)))
        self.net.eval()

    @torch.inference_mode()
    def from_prepared(self, items):
        result = [None] * len(items)
        for ix in buckets(items, bs=BATCH):
            z, n = batch(items, ix)
            for i, seq in zip(ix, self.net.generate(z, n), strict=True):
                stop = seq.index(EOS) if EOS in seq else len(seq)
                text = (
                    " ".join(self.vocab[j] for j in seq[:stop])
                    .replace("¿ ", "¿")
                    .replace(" ?", "?")
                )
                result[i] = {"text": text, "terminated": stop < len(seq)}
        return result

    @torch.inference_mode()
    def generate(self, xs):
        if any(x.ndim != 2 or x.shape[1] != 1276 or not len(x) for x in xs):
            raise ValueError("expected (T,1276) frames")
        items = []
        for j in range(0, len(xs), 24):
            items.extend(cache(xs[j : j + 24]))
        return self.from_prepared(items)


def audit(m, rows, items):
    result = m.from_prepared(items)
    refs = [r["text"] for r in rows]
    summary = {}
    for k, out in (("train", result), ("shift", result[-1:] + result[:-1])):
        hyps = [q["text"] for q in out]
        summary[k] = {
            "n": len(rows),
            "terminated": sum(v["terminated"] for v in out),
            "content": mean(
                lexical_f1(r, h, COMMON) for r, h in zip(refs, hyps, strict=True)
            ),
            "wer": sum(
                edit(tokens(r), tokens(h)) for r, h in zip(refs, hyps, strict=True)
            )
            / sum(len(tokens(t)) for t in refs),
            "exact": sum(words(r) == words(h) for r, h in zip(refs, hyps, strict=True)),
            "digest": sha(json.dumps(out, ensure_ascii=False).encode()),
        }
        print(k, summary[k], flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "v8", "run9", "data", "out", "poses"):
        p.add_argument(k, type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tasks, concepts, v9 = design(a)
    auditfile = a.out / f"train-{BUDGET}.json"
    if digest(auditfile) != TRAIN_SHA:
        raise ValueError("wrong training manifest")
    subset = cohort(tasks, v9, BUDGET)
    rows, items, records = prepare(a, subset, v9, {})
    if load(auditfile) != records or any(r["split"] != "train" for r in rows):
        raise ValueError("changed training observations")
    language = Spanish(a.out / "language")
    if language.config["weights"] != TEXT_SHA or language.concepts != concepts:
        raise ValueError("wrong source decoder")
    dest = a.out / "direct"
    plan = {
        "version": 10,
        "arm": "direct",
        "training": TRAIN_SHA,
        "language": TEXT_SHA,
        "epochs": EPOCHS,
        "seed": SEED,
        "batch": BATCH,
        "budget": BUDGET,
        "samples": len(rows),
        "visual": "pose-only, stride four, linear 96, bidirectional GRU 2x64, attention",
        "loss": "word CE + 0.25 length + 0.75 auxiliary BCE",
        "selection": "fixed last epoch",
        "vocab_hash": names_hash(language.vocab),
        "concept_hash": names_hash(concepts),
    }
    if not a.check:
        dest.mkdir()
        save(dest / "plan.json", plan)
        print(plan, flush=True)
        net, history = fit(items, rows, language)
        file = dest / "decoder.safetensors"
        save_file(net.state_dict(), str(file))
        cfg = {
            **plan,
            "vocab": language.vocab,
            "concepts": concepts,
            "parameters": sum(w.numel() for w in net.parameters()),
            "weights": digest(file),
            "history": history,
        }
        save(dest / "model.json", cfg)
    if load(dest / "plan.json") != plan:
        raise ValueError("changed plan")
    model = Direct(dest)
    if any(model.config[k] != v for k, v in plan.items()):
        raise ValueError("unexpected model")
    report = audit(model, rows, items)
    if a.check and not (dest / "audit.json").exists():
        raise ValueError("missing training evidence")
    save(dest / "audit.json", report)


if __name__ == "__main__":
    main()
