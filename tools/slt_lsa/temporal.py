"""Time-resolved lexical evidence feeding a free subword decoder.

Only caption-level supervision is available. CTC order is an experimental bias,
not a supplied sign alignment or a statement about LSA word order.
"""

import argparse
import json
import math
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import sentencepiece as sp
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from .corpus import catalog
from .grounded import STEPS, training
from .model import BOS, EOS, PAD
from .train import tokens, write
from .trajectory import H, Trajectory
from .transfer import HASH, digest

SEED = 201226


def vocabulary(texts):
    counts = Counter(w for t in texts for w in set(tokens(t)))
    return sorted(
        w for w, n in counts.items() if len(w) >= 3 and 8 <= n <= len(texts) * 0.1
    )


def sequence_ids(texts, words):
    ix = {w: i + 1 for i, w in enumerate(words)}
    return [
        torch.tensor([ix[w] for w in tokens(t) if w in ix], dtype=torch.long)
        for t in texts
    ]


def ctc(logits, seqs):
    # Mask overlong targets explicitly, accounting for adjacent duplicates.
    needed = [len(y) + int((y[1:] == y[:-1]).sum()) for y in seqs]
    ids = [i for i, n in enumerate(needed) if 0 < n <= logits.shape[1]]
    if not ids:
        return logits.sum() * 0
    seq = [seqs[i] for i in ids]
    vals = logits[ids].log_softmax(-1).transpose(0, 1)
    lens = torch.tensor(list(map(len, seq)), dtype=torch.long)
    loss = F.ctc_loss(
        vals,
        torch.cat(seq),
        torch.full_like(lens, len(vals)),
        lens,
        blank=0,
        reduction="none",
    )
    return (loss / lens).mean()


class TimedTranslator(Trajectory):
    def __init__(self, vocab, nwords):
        super().__init__(vocab, "trajectory")
        self.local = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, nwords + 1))
        self.concepts = nn.Linear(nwords, H, bias=False)
        self.joint = nn.Linear(H, H, bias=False)

    def locate(self, x):
        h, context, _ = super().encode(x)
        scores = self.local(h)
        margin = scores[:, :, 1:] - scores[:, :, :1]
        presence = (torch.logsumexp(2 * margin, 1) - math.log(h.shape[1])) / 2
        # Learn the connection from local lexical evidence to both attention and
        # generation. No hand-written mapping from a word to a translation.
        hint = self.concepts(scores.softmax(-1)[:, :, 1:]) * 6.0
        h = h + hint
        context = context + self.joint(hint.amax(1))
        return (h, context, self.words(context)), scores, presence

    def encode(self, x):
        return self.locate(x)[0]

    def losses(self, x, y):
        m, scores, presence = self.locate(x)
        logits, _ = self.step(y, m, m[1][None].contiguous())
        return logits, m[2], scores, presence


def fit(x, audit, texts, tokenizer, out, ordered=True, epochs=32):
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(tokenizer, out / "es.model")
    spm = sp.SentencePieceProcessor(model_file=str(out / "es.model"))
    words = vocabulary(texts)
    seq = sequence_ids(texts, words)
    labels = torch.zeros(len(texts), len(words))
    ys = [torch.tensor([BOS] + spm.encode(" ".join(tokens(t))) + [EOS]) for t in texts]
    bag = torch.zeros(len(texts), len(spm))
    for i, (a, b) in enumerate(zip(seq, ys, strict=True)):
        labels[i, a - 1] = 1
        bag[i, b[1:-1]] = 1

    def pos(y):
        return ((len(y) - y.sum(0)) / y.sum(0).clamp_min(1)).sqrt().clamp(1, 14)

    lw, bw = pos(labels), pos(bag)
    net = TimedTranslator(len(spm), len(words))
    net.normalize_train(x)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0024, weight_decay=0.025)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00020)
    history = []
    valid = sum(
        0 < len(t) and len(t) + int((t[1:] == t[:-1]).sum()) <= STEPS for t in seq
    )
    print("train", len(texts), len(words), valid, ordered, flush=True)
    for e in range(epochs):
        ids = list(range(len(ys)))
        rng = random.Random(SEED + e)
        rng.shuffle(ids)
        ids.sort(key=lambda i: len(ys[i]) // 18)
        batches = [ids[i : i + 40] for i in range(0, len(ids), 40)]
        rng.shuffle(batches)
        meters = []
        for idx in batches:
            y = nn.utils.rnn.pad_sequence([ys[i] for i in idx], batch_first=True)
            opt.zero_grad(set_to_none=True)
            z, global_logits, scores, presence = net.losses(x[idx], y[:, :-1])
            nll = F.cross_entropy(
                z.transpose(1, 2),
                y[:, 1:],
                ignore_index=PAD,
                label_smoothing=0.01,
                reduction="none",
            )
            ce = (nll.sum(1) / y[:, 1:].ne(PAD).sum(1)).mean()
            local = F.binary_cross_entropy_with_logits(
                presence, labels[idx], pos_weight=lw
            )
            bpe = F.binary_cross_entropy_with_logits(
                global_logits, bag[idx], pos_weight=bw
            )
            order = ctc(scores, [seq[i] for i in idx]) if ordered else ce.new_zeros(())
            loss = ce + 3 * bpe + 2 * local + 0.2 * order
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            meters.append([ce.item(), local.item(), order.item()])
        sched.step()
        m = np.mean(meters, 0)
        history.append({"epoch": e + 1, "ce": m[0], "local": m[1], "ctc": m[2]})
        if e == 0 or (e + 1) % 4 == 0:
            print(history[-1], flush=True)
    net.fit_length(x, [max(1, len(t) - 2) for t in ys])
    save_file(net.state_dict(), str(out / "adapter.safetensors"))
    write(out / "training.json", audit)
    write(out / "history.json", history)
    write(
        out / "model.json",
        {
            "version": 4,
            "arm": "temporal" if ordered else "unordered",
            "seed": SEED,
            "epochs": epochs,
            "ctc_weight": 0.2 if ordered else 0.0,
            "eligible_ctc": valid,
            "words": words,
            "steps": STEPS,
            "clips": len(texts),
            "episodes": len({r["episode"] for r in audit}),
            "rgb_count": sum(bool(r["video"]) for r in audit),
            "parameters": sum(p.numel() for p in net.parameters()),
            "backbones": HASH,
            "deployment": False,
            "hashes": {
                name: digest(out / name)
                for name in ("es.model", "training.json", "adapter.safetensors")
            },
        },
    )


def main():
    p = argparse.ArgumentParser()
    for name in ["csv", "base", "store", "extended", "reference", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--without-ctc", action="store_true")
    a = p.parse_args()
    x, audit, texts = training(
        catalog(a.csv), json.loads(a.base.read_bytes()), a.store, a.extended, 1536
    )
    ref = json.loads((a.reference / "model.json").read_bytes())
    if (
        ref["hashes"]["es.model"] != digest(a.reference / "es.model")
        or json.loads((a.reference / "training.json").read_bytes()) != audit
    ):
        raise ValueError("incompatible tokenizer or training set")
    fit(x, audit, texts, a.reference / "es.model", a.out, not a.without_ctc)


if __name__ == "__main__":
    main()
