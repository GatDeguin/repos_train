"""Learn local visual words from weak subtitles and matched cross-episode triples."""

import argparse
import io
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sentencepiece as sp
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from .corpus import catalog, key, sha
from .encode import read
from .grounded import visual_data
from .model import BOS, EOS, PAD
from .train import tokens, write
from .transfer import HASH, digest
from .unit_data import remaining
from .units import UnitTranslator, bins, collate

SEED = 201231
# Cumulative additions to the initial 2,474 examples, epochs per stage.
SCHEDULE = ((2000, 4), (2700, 4), (3400, 4), (3950, 3), (4270, 9))


def build(rows, original, prior, store, extended, more, count):
    if count < 0 or count > 4270:
        raise ValueError("bad extension size")
    primary = {r["key"]: r for r in original}
    if len(primary) != 938 or not primary.keys() <= {r["key"] for r in prior}:
        raise ValueError("wrong primary cohort")
    pool = {key(r): r for r in rows.values() if r["split"] == "train"}
    extra = remaining(rows, prior)[:count]
    audit = []
    features = []
    texts = []

    def add(rec, x):
        r = pool[rec["key"]]
        if rec["episode"] != sha(r["video_ref"].encode()):
            raise ValueError("episode error")
        features.append(bins(x).half())
        audit.append(rec)
        texts.append(" ".join(tokens(r["text"])))

    for rec in prior:
        k = rec["key"]
        if k in primary or rec["video"]:
            base = store if k in primary else extended / "rgb"
            src = base / "features" / (k + ".npz")
            d = read(base / "packed" / src.name)
            if d["source"].item() != rec["source"] or digest(src) != rec["source"]:
                raise ValueError("source changed")
            if k in primary and primary[k] != rec:
                raise ValueError("inconsistent cohort manifest")
            x = d["x"]
        else:
            src = extended / "train" / (k + ".npz")
            x, ph = visual_data(src)
            if digest(src) != rec["source"] or ph != rec["pose"]:
                raise ValueError("changed pose")
        add(rec, x)
    for r in extra:
        k = key(r)
        src = more / "train" / (k + ".npz")
        x, ph = visual_data(src)
        add(
            {
                "key": k,
                "episode": sha(r["video_ref"].encode()),
                "pose": ph,
                "video": "",
                "source": digest(src),
            },
            x,
        )
    for f in ("key", "pose", "video"):
        valid = [t[f] for t in audit if t[f]]
        if len(set(valid)) != len(valid):
            raise ValueError("duplicate " + f)
    return features, audit, texts


def tokenizer(texts, out, limit=2500):
    buf = io.BytesIO()
    sp.SentencePieceTrainer.train(
        sentence_iterator=iter(texts),
        model_writer=buf,
        vocab_size=limit,
        model_type="word",
        character_coverage=1.0,
        normalization_rule_name="identity",
        pad_id=0,
        bos_id=1,
        eos_id=2,
        unk_id=3,
        hard_vocab_limit=False,
        shuffle_input_sentence=False,
        num_threads=1,
        minloglevel=2,
    )
    (out / "es.model").write_bytes(buf.getvalue())
    return sp.SentencePieceProcessor(model_proto=buf.getvalue())


def vocabulary(texts, episodes, spm):
    docs = Counter()
    per = defaultdict(set)
    for t, ep in zip(texts, episodes, strict=True):
        for w in set(tokens(t)):
            docs[w] += 1
            per[w].add(ep)
    words = sorted(
        w
        for w, n in docs.items()
        if len(w) >= 3 and 8 <= n <= len(texts) * 0.1 and len(per[w]) >= 3
    )
    ids = [spm.encode(w) for w in words]
    if any(
        len(t) != 1 or t[0] < 4 or spm.decode(t) != w
        for w, t in zip(words, ids, strict=True)
    ):
        raise ValueError("unrepresented visual unit")
    return words, [t[0] for t in ids]


class Sampler:
    def __init__(self, episodes, sizes, members):
        self.episodes = episodes
        self.sizes = sizes
        group = defaultdict(list)
        pos = defaultdict(list)
        for i, ep in enumerate(episodes):
            group[ep].append(i)
            for w in sorted(members[i]):
                pos[w].append(i)
        # Precompute nearby durations in the same recording. All examples come
        # from TRAIN. The absent caption is weak evidence, not a gold negative.
        self.triples = []
        for w, idx in sorted(pos.items()):
            by = defaultdict(list)
            for i in idx:
                by[episodes[i]].append(i)
            if len(by) < 2:
                continue
            for a in idx:
                ep = episodes[a]
                neg = [i for i in group[ep] if w not in members[i]]
                if not neg:
                    continue
                near = sorted(neg, key=lambda i: abs(sizes[a] - sizes[i]))[:4]
                self.triples.append((a, w, [i for i in idx if ep != episodes[i]], near))

    def batches(self, epoch, seed):
        rng = random.Random(seed + epoch)
        order = list(range(len(self.sizes)))
        rng.shuffle(order)
        order.sort(key=lambda i: self.sizes[i] // 16)
        groups = [order[i : i + 36] for i in range(0, len(order), 36)]
        rng.shuffle(groups)
        chosen = []
        for a, w, others, neg in rng.choices(self.triples, k=4 * len(groups)):
            b = rng.choice(others)
            c = rng.choice(neg)
            chosen.append((a, b, c, w))
        chosen.sort(key=lambda t: max(self.sizes[i] for i in t[:3]))
        groups.sort(key=lambda g: max(self.sizes[i] for i in g))
        pairs = list(
            zip(
                groups,
                [chosen[i : i + 4] for i in range(0, len(chosen), 4)],
                strict=True,
            )
        )
        rng.shuffle(pairs)
        for regular, tri in pairs:
            yield [i for t in tri for i in t[:3]] + regular, [t[-1] for t in tri]


def consistency(local, units, vectors, valid, words):
    ids = torch.tensor(words, device=local.device).repeat_interleave(3)
    rows = torch.arange(len(ids), device=local.device)
    heat = local[rows, :, ids].masked_fill(~valid[rows], -torch.inf)
    attention = (2 * heat).softmax(-1)
    evidence = F.normalize((vectors[rows] * attention[..., None]).sum(1), dim=-1)
    a, b, c = evidence.reshape(-1, 3, evidence.shape[-1]).unbind(1)
    # Prefer the same concept in a different episode to a matched clip of the
    # same episode without that word, both visually and in its word score.
    contrast = F.softplus(5 * ((a * c).sum(-1) - (a * b).sum(-1) + 0.1))
    left, right, other = units[rows, ids].reshape(-1, 3).unbind(1)
    return (
        contrast + F.softplus(other - left + 0.5) + F.softplus(other - right + 0.5)
    ).mean() / 3


def chunks(batch, target, sizes, budget=1900):
    # Keep all three members of a contrast together even for long recordings.
    tri = 3 * len(target)
    a = 0
    while a < len(batch):
        b = a
        width = 0
        while b < len(batch):
            c = b + 3 if b < tri else b + 1
            peak = max(width, max(sizes[i] for i in batch[b:c]))
            if b > a and (c - a) * peak > budget:
                break
            b, width = c, peak
        yield batch[a:b], target[a // 3 : b // 3]
        a = b


def objective(
    net, data, seq, bag, bw, lengths, labels, pw, ix, targets, ratio, tri_ratio
):
    x, sizes = collate([data[i] for i in ix])
    y = torch.nn.utils.rnn.pad_sequence([seq[i] for i in ix], batch_first=True)
    m, local, units, vectors = net.encode(x, sizes)
    keep = y[:, 1:].ne(PAD)
    logits = net.step(y[:, :-1], m, m[1][None].contiguous(), keep)[0]
    ce = F.cross_entropy(logits, y[:, 1:][keep], reduction="none")
    ce = (ce / keep.sum(1)[keep.nonzero(as_tuple=True)[0]]).sum() / len(ix)
    global_loss = F.binary_cross_entropy_with_logits(m[2], bag[ix], pos_weight=bw)
    duration = F.smooth_l1_loss(net.length(m[1]).squeeze(-1), lengths[ix])
    loss = ce + 4 * global_loss + 0.18 * duration
    here = align = ce.new_zeros(())
    if net.enabled:
        here = F.binary_cross_entropy_with_logits(units, labels[ix], pos_weight=pw)
        loss = loss + 5 * here
        if targets:
            align = consistency(local, units, vectors, m[3], targets)
    (loss * ratio + 0.18 * align * tri_ratio).backward()
    return np.array(
        [
            ce.item() * ratio,
            here.item() * ratio,
            align.item() * tri_ratio,
            duration.item() * ratio,
        ]
    )


def extend_stage(data, audit, extra, more, stop, wait):
    # A streaming download may be ahead of training. Its speed must never
    # determine which examples or order enter a stage.
    for r in extra[len(data) - 2474 : stop]:
        k = key(r)
        src = more / "train" / (k + ".npz")
        if wait:
            deadline = time.monotonic() + wait
            while not src.is_file() and time.monotonic() < deadline:
                time.sleep(4)
        x, ph = visual_data(src)
        data.append(bins(x).half())
        audit.append(
            {
                "key": k,
                "episode": sha(r["video_ref"].encode()),
                "pose": ph,
                "video": "",
                "source": digest(src),
            }
        )
    if len(data) != 2474 + stop or len({r["pose"] for r in audit}) != len(data):
        raise ValueError("incomplete or duplicate extended stage")


def stage_for(epoch, stages=SCHEDULE):
    if epoch < 0:
        raise ValueError("bad epoch")
    for size, n in stages:
        if epoch < n:
            return size
        epoch -= n
    raise ValueError("bad epoch")


def fit(
    data,
    audit,
    texts,
    out,
    enabled=True,
    epochs=18,
    seed=SEED,
    staged=None,
    wait=0,
    resume=False,
):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=resume)
    state = out / "progress.pt"
    if (out / "model.json").exists():
        raise FileExistsError("finished run")
    episodes = [r["episode"] for r in audit]
    if staged is not None:
        more, extra = staged
        steps = SCHEDULE
        epochs = sum(n for _, n in steps)
        if len(data) != 2474 or len(extra) != steps[-1][0]:
            raise ValueError("staged input mismatch")
        texts = texts + [" ".join(tokens(r["text"])) for r in extra]
        episodes.extend(sha(r["video_ref"].encode()) for r in extra)
    else:
        steps = ((len(data) - 2474, epochs),)
    if resume:
        checkpoint = torch.load(state, map_location="cpu", weights_only=True)
        if checkpoint["settings"] != [
            seed,
            enabled,
            steps,
            sha(json.dumps(texts).encode()),
            digest(out / "es.model"),
        ]:
            raise ValueError("incompatible resume")
        spm = sp.SentencePieceProcessor(model_file=str(out / "es.model"))
    else:
        spm = tokenizer(texts, out)

    words, ids = vocabulary(texts, episodes, spm)
    index = {w: i for i, w in enumerate(words)}
    members = [{index[w] for w in tokens(t) if w in index} for t in texts]
    sampler = None
    labels = torch.zeros(len(texts), len(ids))
    bag = torch.zeros(len(texts), len(spm))
    seq = [torch.tensor([BOS] + spm.encode(t) + [EOS]) for t in texts]
    lengths = torch.tensor([len(t) - 2 for t in seq]).float().log()
    for i, y in enumerate(seq):
        labels[i, sorted(members[i])] = 1
        bag[i, y[1:-1]] = 1

    def positive(a):
        return ((len(a) - a.sum(0)) / a.sum(0).clamp_min(1)).sqrt().clamp(1, 16)

    pw = positive(labels)
    bw = positive(bag)
    net = UnitTranslator(len(spm), ids, enabled)
    if staged is not None:
        extend_stage(data, audit, extra, more, steps[0][0], wait)
    net.normalize(data)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0024, weight_decay=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
    history = []
    if resume:
        net.load_state_dict(checkpoint["net"])
        opt.load_state_dict(checkpoint["optimizer"])
        sched.load_state_dict(checkpoint["scheduler"])
        history = checkpoint["history"]
        torch.set_rng_state(checkpoint["rng"])
    print("start", len(texts), len(words), len(spm), enabled, flush=True)
    if len(history) == epochs and resume:
        extend_stage(data, audit, extra, more, steps[-1][0], wait)
        if audit != checkpoint["audit"]:
            raise ValueError("training data changed")
        sampler = Sampler(episodes, list(map(len, data)), members)
    for e in range(len(history), epochs):
        target = stage_for(e, steps)
        if sampler is None or len(data) != 2474 + target:
            if staged is not None:
                extend_stage(data, audit, extra, more, target, wait)
            if resume:
                if audit[: len(checkpoint["audit"])] != checkpoint["audit"]:
                    raise ValueError("training data changed")
                resume = False
            sampler = Sampler(
                episodes[: len(data)], list(map(len, data)), members[: len(data)]
            )
            print("stage", len(data), len(sampler.triples), flush=True)
        net.train()
        start = time.monotonic()
        means = []
        for ix, targets in sampler.batches(e, seed):
            opt.zero_grad(set_to_none=True)
            parts = []
            for ids_now, anchors in chunks(ix, targets, sampler.sizes):
                parts.append(
                    objective(
                        net,
                        data,
                        seq,
                        bag,
                        bw,
                        lengths,
                        labels,
                        pw,
                        ids_now,
                        anchors,
                        len(ids_now) / len(ix),
                        len(anchors) / len(targets),
                    )
                )
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            means.append(np.sum(parts, 0))
        sched.step()
        vals = np.mean(means, axis=0)
        history.append(
            {
                "epoch": e + 1,
                "clips": len(data),
                "ce": vals[0],
                "presence": vals[1],
                "contrast": vals[2],
                "length": vals[3],
            }
        )
        if staged is not None:
            tmp = state.with_suffix(".part")
            torch.save(
                {
                    "settings": [
                        seed,
                        enabled,
                        steps,
                        sha(json.dumps(texts).encode()),
                        digest(out / "es.model"),
                    ],
                    "net": net.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(),
                    "history": [
                        {
                            k: (float(v) if isinstance(v, np.floating) else v)
                            for k, v in row.items()
                        }
                        for row in history
                    ],
                    "audit": audit,
                    "rng": torch.get_rng_state(),
                },
                tmp,
            )
            tmp.replace(state)
        print(
            e + 1,
            vals.round(4).tolist(),
            round(time.monotonic() - start, 2),
            flush=True,
        )
    save_file(net.state_dict(), str(out / "adapter.safetensors"))
    write(out / "history.json", history)
    write(out / "training.json", audit)
    write(
        out / "model.json",
        {
            "version": 5,
            "enabled": enabled,
            "epochs": epochs,
            "schedule": steps,
            "seed": seed,
            "rate": 4,
            "words": words,
            "unit_ids": ids,
            "units": len(words),
            "vocabulary": len(spm),
            "possible_anchors": len(sampler.triples),
            "clips": len(data),
            "episodes": len(set(episodes)),
            "rgb_count": sum(bool(t["video"]) for t in audit),
            "parameters": sum(p.numel() for p in net.parameters()),
            "backbones": HASH,
            "deployment": False,
            "hashes": {
                name: digest(out / name)
                for name in ["adapter.safetensors", "es.model", "training.json"]
            },
        },
    )

    if staged is not None:
        state.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser()
    for k in ["csv", "original", "previous", "store", "extended", "more", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--count", type=int, default=4270)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--global-only", action="store_true")
    p.add_argument("--staged", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--wait",
        type=int,
        default=0,
        help="maximum wait in seconds per missing file during streaming",
    )
    a = p.parse_args()
    if a.resume and not a.staged:
        p.error("resume requires staged mode")
    if a.staged and (a.count != 4270 or a.epochs != 18):
        p.error("staged mode fixes all stages and their epochs")
    rows = catalog(a.csv)
    prior = json.loads(a.previous.read_bytes())
    data, audit, texts = build(
        rows,
        json.loads(a.original.read_bytes()),
        prior,
        a.store,
        a.extended,
        a.more,
        0 if a.staged else a.count,
    )
    staged = (a.more, remaining(rows, prior)) if a.staged else None
    fit(
        data,
        audit,
        texts,
        a.out,
        not a.global_only,
        a.epochs,
        a.seed,
        staged=staged,
        wait=a.wait,
        resume=a.resume,
    )


if __name__ == "__main__":
    main()
