"""Matched-budget adapters. Only TRAIN labels, frozen embeddings and fixed epochs."""

import argparse
import random
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .model import PAD
from .train import write
from .transfer import digest
from .units import collate
from .v6 import SEEDS
from .v6 import Translator as BModel
from .v6_data import labels
from .v6_inputs import check_groups, load_one, plan
from .v6_score import EXCLUDE, load, verify_rows
from .v7 import ARMS, START, V7Translator
from .v7_language import KINDS, targets

EPOCHS = 8


def tagloss(scores, target):
    # Do not turn missing syntactic supervision into a negative label.
    c = target.sum(1)
    example = -(scores.log_softmax(1) * target).sum(1) / c.clamp_min(1)
    return example.sum() / c.gt(0).sum().clamp_min(1)


def counterfactual(net, memory, y, content):
    # Each transcript is read twice, with identical prefixes and different evidence.
    # Length-normalize per target. Unknown words, EOS and punctuation never vote.
    if len(y) % 2:
        raise ValueError("need aligned pairs")
    target = y[:, 1:]
    keep = content[target]
    if not keep.any():
        return memory[1].sum() * 0
    swap = torch.arange(len(y), device=y.device) ^ 1
    ids = keep.nonzero(as_tuple=True)[0]

    def score(mem):
        logits = net.step(y[:, :-1], mem, mem[1][None].contiguous(), keep)[0]
        nll = F.cross_entropy(logits, target[keep], reduction="none")
        return nll.new_zeros(len(y)).index_add(0, ids, nll) / keep.sum(1).clamp_min(1)

    delta = score(tuple(z[swap] for z in memory)) - score(memory)
    return F.softplus(0.5 - delta[keep.any(1)]).mean()


def objective(net, base, geom, sizes, y, truth, tags, content):
    mem, aux = net.adapt(base, geom, sizes)
    t = y[:, 1:]
    keep = t.ne(PAD)
    logits = net.step(y[:, :-1], mem, mem[1][None].contiguous(), keep)[0]
    weight = keep.sum(1)[keep.nonzero(as_tuple=True)[0]]
    ce = (F.cross_entropy(logits, t[keep], reduction="none") / weight).sum() / len(y)
    bce = F.binary_cross_entropy_with_logits(
        aux["presence"], truth, pos_weight=truth.new_full((2,), 3), reduction="none"
    ).mean(0)
    n = bce[0] + 0.45 * tagloss(aux["scope"], tags[0])
    q = (
        bce[1]
        + 0.55 * tagloss(aux["kind"], tags[1])
        + 0.35 * tagloss(aux["topic"], tags[2])
    )
    d = (
        counterfactual(net, mem, y, content)
        if net.variant in ("D", "T")
        else ce.new_zeros(())
    )
    loss = (
        ce
        + 0.25 * n * (net.variant in ("N", "T"))
        + 0.25 * q * (net.variant in ("Q", "T"))
        + 0.40 * d
    )
    return loss, torch.stack([ce, n, q, d]).detach()


def inputs(net, items):
    seq = []
    for i in range(0, len(items), 20):
        xx, sizes = collate(items[i : i + 20])
        (h, c, l, _), g, _ = net.frozen(xx, sizes)
        seq.extend(
            (h[j, :s].clone(), c[j].clone(), l[j].clone(), g[j, :s].clone())
            for j, s in enumerate(sizes)
        )
    return seq


def batch(seq, ix):
    f, c, l, g = zip(*(seq[i] for i in ix), strict=True)
    h, sizes = collate(f)
    valid = torch.arange(h.shape[1])[None] < sizes[:, None]
    return (
        (h, torch.stack(c), torch.stack(l), valid),
        pad_sequence(g, batch_first=True),
        sizes,
    )


def init(prior, seed, arm, stats):
    torch.manual_seed(seed)
    net = V7Translator(
        len(prior.vocab), prior.config["unit_ids"], arm, stats["lemmas"], len(KINDS)
    )
    missing, unknown = net.load_state_dict(prior.net.state_dict(), strict=False)
    if unknown or not missing or any(not k.startswith("roles.") for k in missing):
        raise ValueError("initialization failed")
    # Only the temporal adapter uses dropout, so D sees identical decoder noise.
    net.eval()
    net.roles.train()
    return net


def label_tensors(tags, stats):
    result = []
    for j, n in enumerate([stats["lemmas"], len(KINDS), stats["lemmas"]]):
        mat = torch.zeros(len(tags), n)
        for i, tag in enumerate(tags):
            mat[i, tag[j]] = 1
        result.append(mat)
    return result


def train(net, seq, y, truth, tags, content, seed):
    opt = torch.optim.AdamW(net.roles.parameters(), lr=0.0018, weight_decay=0.03)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00012)
    hist = []
    start = time.monotonic()
    for e in range(EPOCHS):
        pairs = list(range(len(seq) // 2))
        random.Random(71000 + seed + e).shuffle(pairs)
        epoch = []
        for k in range(0, len(pairs), 10):
            ix = [i for p in pairs[k : k + 10] for i in (2 * p, 2 * p + 1)]
            opt.zero_grad(set_to_none=True)
            words = pad_sequence([y[i] for i in ix], batch_first=True)
            loss, parts = objective(
                net, *batch(seq, ix), words, truth[ix], [a[ix] for a in tags], content
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.roles.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            epoch.append(parts)
        sch.step()
        record = torch.stack(epoch).mean(0).tolist()
        hist.append(dict(zip(["ce", "n", "q", "d"], record, strict=True)))
        print(
            net.variant,
            seed,
            e + 1,
            [round(a, 5) for a in record],
            round(time.monotonic() - start, 2),
            flush=True,
        )
    return hist


def main():
    p = argparse.ArgumentParser()
    for name in ("csv", "prior", "root", "marks", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    rows = plan(a.csv, a.root, a.prior)["train"]
    if any(r["split"] != "train" for r in rows) or len(rows) != 360:
        raise ValueError("training cohort")
    a.out.mkdir(parents=True, exist_ok=True)
    items, audit = map(list, zip(*(load_one(a.root, r) for r in rows), strict=True))
    verify_rows(rows, audit)
    check_groups([audit])
    if audit != load(a.marks / "training.json"):
        raise ValueError("training evidence mismatch")
    texts = [r["text"] for r in rows]
    labels7, stats = targets(texts)
    print("TRAIN", stats, flush=True)
    tags = label_tensors(labels7, stats)
    truth = torch.tensor([labels(t) for t in texts], dtype=torch.float32)
    for seed in SEEDS:
        if a.seed is not None and seed != a.seed:
            continue
        src = a.marks / f"B{seed}"
        prior = BModel(src)
        sha = START[SEEDS.index(seed)]
        if (
            digest(src / "adapter.safetensors") != sha
            or prior.config["arm"] != "B"
            or prior.config["manifest"] != digest(a.marks / "training.json")
        ):
            raise ValueError("wrong starting weights")
        y = [torch.tensor(prior.vocab.encode(t)) for t in texts]
        content = torch.tensor(
            [
                i >= 4 and w.isalnum() and w not in EXCLUDE
                for i, w in enumerate(prior.vocab.table)
            ]
        )
        seq = inputs(init(prior, seed, "0", stats), items)
        for arm in ARMS:
            dest = a.out / f"{arm}{seed}"
            if dest.exists():
                raise FileExistsError(dest)
            net = init(prior, seed, arm, stats)
            history = train(net, seq, y, truth, tags, content, seed)
            dest.mkdir()
            save_file(net.state_dict(), str(dest / "adapter.safetensors"))
            shutil.copyfile(src / "es.model", dest / "es.model")
            write(dest / "history.json", history)
            write(
                dest / "model.json",
                {
                    "version": 7,
                    "arm": arm,
                    "seed": seed,
                    "epochs": EPOCHS,
                    "source": sha,
                    "manifest": digest(a.marks / "training.json"),
                    "unit_ids": prior.config["unit_ids"],
                    "lemmas": stats["lemmas"],
                    "kinds": len(KINDS),
                    "supervision": stats,
                    "trainable": sum(
                        v.numel() for v in net.parameters() if v.requires_grad
                    ),
                    "hashes": {
                        f: digest(dest / f)
                        for f in ("es.model", "adapter.safetensors", "history.json")
                    },
                },
            )
    if a.seed is None or a.seed == SEEDS[0]:
        shutil.copyfile(a.marks / "training.json", a.out / "training.json")


if __name__ == "__main__":
    main()
