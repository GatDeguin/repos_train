"""Deterministic fixed-budget fitting on TRAIN only, no development/test feedback."""

import argparse
import collections
import io
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import sentencepiece as sp
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from .corpus import catalog, cohort, key, sha
from .encode import read
from .model import BOS, EOS, SLT, compact, pad
from .transfer import HASH, digest


def write(p, obj):
    p.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def tokens(t):
    return re.findall(r"\w+", t.lower())


def get_training(rows, root, partial=False):
    selected = []
    for r in sorted(rows.values(), key=key):
        if r["split"] != "train":
            continue
        k = key(r)
        packed = root / "packed" / (k + ".npz")
        if not packed.exists():
            continue
        path = root / "features" / (k + ".npz")
        z = read(packed)
        if z["source"].item() != digest(path):
            raise ValueError("stale visual cache")
        with np.load(path, allow_pickle=False) as d:
            ph = d["pose_sha"].item()
            vh = d["video_sha"].item()
        selected.append(
            dict(
                key=k,
                episode=sha(r["video_ref"].encode()),
                x=compact(z["x"]),
                text=r["text"].lower().strip(),
                pose=ph,
                video=vh,
                source=z["source"].item(),
            )
        )
    if not partial:
        available = {r["key"] for r in selected if r["video"]}
        expected = {key(r) for r in cohort(rows) if r["split"] == "train"}
        panel_hash = sha(
            json.dumps(
                sorted(r["key"] for r in selected), separators=(",", ":")
            ).encode()
        )
        if (
            panel_hash
            != "053792073bb718555818ef500ff85430d47af86c14ace0f1dde1e8aac98e411e"
            or available - expected
        ):
            raise ValueError("TRAIN cohort mismatch")
        if not expected <= available:
            raise ValueError(
                f"TRAIN still missing {len(expected - available)} RGB + pose clips"
            )
    if len({r["pose"] for r in selected}) != len(selected):
        raise ValueError("duplicate train poses")
    return selected


def train(rows, out, arm, seed, epochs, device, bs=24):
    start = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=False, parents=True)
    texts = [r["text"] for r in rows]
    word_count = collections.Counter(w for t in texts for w in sorted(set(tokens(t))))
    words = [w for w, c in word_count.most_common(256) if c >= 4]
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
    targets = [torch.tensor([BOS] + vocab.encode(t) + [EOS]) for t in texts]
    labels = torch.tensor([[float(w in set(tokens(t))) for w in words] for t in texts])
    pos_weight = (
        ((len(labels) - labels.sum(0)) / labels.sum(0).clamp_min(1))
        .sqrt()
        .clamp(1, 10)
        .to(device)
    )
    net = SLT(len(vocab), len(words), arm).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00018)
    log = []
    print("train", len(rows), arm, seed, len(vocab), len(words), flush=True)
    for epoch in range(epochs):
        order = list(range(len(rows)))
        rng = random.Random(seed + epoch)
        rng.shuffle(order)
        order.sort(key=lambda i: len(targets[i]) // 10)
        batches = [order[j : j + bs] for j in range(0, len(order), bs)]
        rng.shuffle(batches)
        epoch_loss = []
        for ids in batches:
            xx, mask = pad([rows[i]["x"] for i in ids], device)
            yy = torch.nn.utils.rnn.pad_sequence(
                [targets[i] for i in ids], batch_first=True
            ).to(device)
            opt.zero_grad(set_to_none=True)
            pred, aux = net(xx, mask, yy[:, :-1])
            raw = F.cross_entropy(
                pred.transpose(1, 2),
                yy[:, 1:],
                ignore_index=0,
                reduction="none",
                label_smoothing=0.015,
            )
            ce = (raw.sum(1) / (yy[:, 1:] != 0).sum(1)).mean()
            bce = F.binary_cross_entropy_with_logits(
                aux, labels[ids].to(device), pos_weight=pos_weight
            )
            loss = ce + 2.0 * bce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            epoch_loss.append([float(ce.detach()), float(bce.detach())])
        sched.step()
        log.append(
            {
                "epoch": epoch + 1,
                "ce_batched": np.mean(epoch_loss, 0)[0],
                "aux_batched": np.mean(epoch_loss, 0)[1],
                "seconds": round(time.time() - start, 2),
            }
        )
        if epoch in (0, 1, 4) or (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            print(log[-1], flush=True)
    save_file(net.cpu().state_dict(), str(out / "adapter.safetensors"))
    write(out / "history.json", log)
    write(
        out / "training.json",
        [{k: v for k, v in r.items() if k not in ("x", "text")} for r in rows],
    )
    info = dict(
        arm=arm,
        version=1,
        seed=seed,
        epochs=epochs,
        words=words,
        rgb_count=sum(bool(r["video"]) for r in rows),
        clips=len(rows),
        episodes=len(set(r["episode"] for r in rows)),
        parameters=sum(p.numel() for p in net.parameters()),
        backbones=HASH,
        hashes={
            n: digest(out / n)
            for n in ["es.model", "adapter.safetensors", "training.json"]
        },
        deployment=False,
    )
    write(out / "model.json", info)
    print("frozen", out, info["hashes"]["adapter.safetensors"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=191226)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--arm", choices=["fusion", "pose", "mask"], default="fusion")
    p.add_argument("--device", default="cpu")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    rows = get_training(catalog(a.csv), a.root, a.pilot)
    train(rows, a.out, a.arm, a.seed, a.epochs, a.device)


if __name__ == "__main__":
    main()
