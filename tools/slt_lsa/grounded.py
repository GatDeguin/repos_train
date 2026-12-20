"""Visual translation with auxiliary alignment to frozen Spanish sentence targets."""

import argparse
import collections
import io
import json
import math
import random
from pathlib import Path

import numpy as np
import sentencepiece as sp
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from .corpus import catalog, key, sha
from .encode import read
from .expand import selection
from .language import REV
from .model import BOS, EOS, PAD
from .train import tokens, write
from .trajectory import H, Trajectory, summarize
from .transfer import HASH, digest

STEPS = 32
SEED = 191228


class Grounded(Trajectory):
    def __init__(self, vocab, nwords):
        super().__init__(vocab, "trajectory")
        self.sentence = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, 384))
        self.evidence = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, nwords))
        self.register_buffer("center", torch.zeros(384))

    def align(self, memory):
        h, mean, _ = memory
        local = self.evidence(h)
        # Smooth maximum. The training subtitle supervises a clip, never a frame.
        lexical = (torch.logsumexp(local * 2, 1) - math.log(h.shape[1])) / 2
        return F.normalize(self.sentence(mean), dim=-1), lexical

    def train_step(self, x, y):
        m = self.encode(x)
        return self.step(y, m, m[1][None].contiguous())[0], m[2], *self.align(m)


def agreement(v, t):
    # Soft positives preserve duplicate captions and near paraphrases in a batch.
    target = torch.softmax((t @ t.T) / 0.075, 1)
    sim = (v @ t.T) / 0.085
    return (F.cross_entropy(sim, target) + F.cross_entropy(sim.T, target)) / 2


def visual_data(path):
    d = read(path)
    if d["key"].item() != path.stem:
        raise ValueError("pose key mismatch")
    p = d["pos"].astype("f")
    mask = d["mask"]
    motion = np.zeros_like(p)
    motion[1:] = np.where((mask[1:] & mask[:-1])[..., None], np.diff(p, axis=0), 0)
    return np.concatenate(
        [
            p.reshape(len(p), -1),
            2 * motion.reshape(len(p), -1),
            mask,
            np.zeros((len(p), 771), "f"),
        ],
        axis=1,
    ), d["pose_sha"].item()


def training(rows, base, store, root, add):
    train = {r["key"]: r for r in base}
    chosen = selection(rows, base, 1536)["train"][:add]
    included = {key(r) for r in chosen[:80]}
    index = {key(r): r for r in rows.values() if r["split"] == "train"}
    ids = sorted([*train, *[key(r) for r in chosen]])
    if len(ids) != len(set(ids)) or len(ids) != 938 + add:
        raise ValueError("incorrect cohort")
    features = []
    audit = []
    texts = []
    for k in ids:
        r = index[k]
        ep = sha(r["video_ref"].encode())
        if k in train:
            rc = train[k]
            data = read(store / "packed" / (k + ".npz"))
            if (
                data["source"].item() != rc["source"]
                or digest(store / "features" / (k + ".npz")) != rc["source"]
                or rc["episode"] != ep
            ):
                raise ValueError("bad base cache")
            x = data["x"]
        else:
            path = root / "train" / (k + ".npz")
            x, ph = visual_data(path)
            vh = ""
            if k in included:
                path = root / "rgb" / "features" / path.name
                raw = read(path)
                vh = raw["video_sha"].item()
                data = read(root / "rgb" / "packed" / path.name)
                if (
                    data["source"].item() != digest(path)
                    or not vh
                    or raw["pose_sha"].item() != ph
                ):
                    raise ValueError("alignment")
                x = data["x"]
            rc = {
                "key": k,
                "episode": ep,
                "pose": ph,
                "video": vh,
                "source": digest(path),
            }
        audit.append(rc)
        features.append(summarize(x, STEPS))
        texts.append(r["text"].strip())
    for field in ("video", "pose"):
        h = [r[field] for r in audit if r[field]]
        if len(h) != len(set(h)):
            raise ValueError("duplicate sources")
    return torch.stack(features), audit, texts


def targets(path, audit, texts):
    data = read(path)
    if data["revision"].item() != REV:
        raise ValueError("teacher mismatch")
    ix = {k: i for i, k in enumerate(data["keys"])}
    idx = [ix[r["key"]] for r in audit]
    if any(
        data["texts"][i] != sha(t.encode()) for i, t in zip(idx, texts, strict=True)
    ):
        raise ValueError("captions changed")
    return torch.from_numpy(data["z"][idx])


def fit(x, audit, texts, teacher, out, epochs=26):
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=False)
    normalized = [" ".join(tokens(t)) for t in texts]
    count = collections.Counter(w for t in normalized for w in sorted(set(t.split())))
    words = sorted(w for w, c in count.items() if c >= 8)
    labels = torch.tensor(
        [[float(w in z) for w in words] for z in [set(t.split()) for t in normalized]]
    )
    buf = io.BytesIO()
    sp.SentencePieceTrainer.train(
        sentence_iterator=iter(normalized),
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
    target = [torch.tensor([BOS] + vocab.encode(t) + [EOS]) for t in normalized]
    bag = torch.zeros(len(target), len(vocab))
    for i, y in enumerate(target):
        bag[i, y[1:-1]] = 1

    def weight(y):
        return ((len(y) - y.sum(0)) / y.sum(0).clamp_min(1)).sqrt().clamp(1, 14)

    wb, ww = weight(bag), weight(labels)
    net = Grounded(len(vocab), len(words))
    net.normalize_train(x)
    if teacher is not None:
        net.center.copy_(teacher.mean(0))
        teacher = F.normalize(teacher - net.center, dim=1)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0024, weight_decay=0.025)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00020)
    log = []
    for e in range(epochs):
        order = list(range(len(texts)))
        rng = random.Random(SEED + e)
        rng.shuffle(order)
        order.sort(key=lambda i: len(target[i]) // 18)
        batches = [order[i : i + 40] for i in range(0, len(order), 40)]
        rng.shuffle(batches)
        errors = []
        for ids in batches:
            y = nn.utils.rnn.pad_sequence([target[i] for i in ids], batch_first=True)
            opt.zero_grad(set_to_none=True)
            logits, lex, embedding, occ = net.train_step(x[ids], y[:, :-1])
            nll = F.cross_entropy(
                logits.transpose(1, 2),
                y[:, 1:],
                ignore_index=PAD,
                reduction="none",
                label_smoothing=0.01,
            )
            ce = (nll.sum(1) / y[:, 1:].ne(PAD).sum(1)).mean()
            bpe = F.binary_cross_entropy_with_logits(lex, bag[ids], pos_weight=wb)
            local = F.binary_cross_entropy_with_logits(occ, labels[ids], pos_weight=ww)
            contrast = (
                agreement(embedding, teacher[ids])
                if teacher is not None
                else ce.new_zeros(())
            )
            loss = ce + 3 * bpe + 2 * local + 0.32 * contrast
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            errors.append([ce.item(), local.item(), contrast.item()])
        sched.step()
        v = np.mean(errors, 0)
        log.append(
            {"epoch": e + 1, "translation": v[0], "occurrence": v[1], "semantic": v[2]}
        )
        if e == 0 or (e + 1) % 4 == 0 or e + 1 == epochs:
            print(log[-1], flush=True)
    net.fit_length(x, [max(1, len(y) - 2) for y in target])
    save_file(net.state_dict(), str(out / "adapter.safetensors"))
    write(out / "training.json", audit)
    write(out / "history.json", log)
    write(
        out / "model.json",
        {
            "version": 3,
            "arm": "grounded",
            "words": words,
            "steps": STEPS,
            "teacher": REV if teacher is not None else None,
            "epochs": epochs,
            "seed": SEED,
            "clips": len(texts),
            "episodes": len({r["episode"] for r in audit}),
            "rgb_count": sum(bool(r["video"]) for r in audit),
            "parameters": sum(p.numel() for p in net.parameters()),
            "backbones": HASH,
            "hashes": {
                name: digest(out / name)
                for name in ("es.model", "training.json", "adapter.safetensors")
            },
            "deployment": False,
        },
    )


def main():
    p = argparse.ArgumentParser()
    for name in ("csv", "base", "store", "root", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--add", type=int, choices=[0, 1536], default=1536)
    p.add_argument("--epochs", type=int, default=26)
    p.add_argument("--without-teacher", action="store_true")
    a = p.parse_args()
    x, audit, texts = training(
        catalog(a.csv), json.loads(a.base.read_bytes()), a.store, a.root, a.add
    )
    teacher = None if a.without_teacher else targets(a.root / "es.npz", audit, texts)
    fit(x, audit, texts, teacher, a.out, a.epochs)


if __name__ == "__main__":
    main()
