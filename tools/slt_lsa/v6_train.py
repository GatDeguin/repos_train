"""Fine-tune the three controlled V6 variants. No selection against holdouts."""

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from .model import PAD
from .train import write
from .transfer import digest
from .units import collate
from .v6 import ARMS, SEEDS, V6Translator, Vocabulary
from .v6_data import labels
from .v6_inputs import check_groups, load_one, plan

EPOCHS = 12
SOURCE = {
    "adapter.safetensors": "8da433c5d895172cbaab07eb25dd3f8b0fb6007967296cb084a18579c5a40ed4",
    "es.model": "0f1557bbb4f401284a3f992794a7f6a99c702df331ff03de98896020907e8690",
    "training.json": "7922b07026e02c4c612320df54606b8c46c19ad4a00cfc9dd8cc6bcf86486018",
}


def rank_loss(logits, truth):
    delta = truth[::2] - truth[1::2]
    if not bool((delta.abs().sum(1) == 1).all()):
        raise ValueError("invalid training contrast")
    return F.softplus(-((logits[::2] - logits[1::2]) * delta).sum(1)).mean()


def objective(net, x, sizes, y, truth):
    mem, _, _, _ = net.encode(x, sizes)
    target = y[:, 1:]
    keep = target.ne(PAD)
    logits = net.step(y[:, :-1], mem, mem[1][None].contiguous(), keep)[0]
    ce = F.cross_entropy(logits, target[keep], reduction="none")
    ce = (ce / keep.sum(1)[keep.nonzero(as_tuple=True)[0]]).sum() / len(y)
    aux = net.detect(mem[1])
    bce = F.binary_cross_entropy_with_logits(
        aux, truth, pos_weight=truth.new_full((2,), 3.0)
    )
    rank = rank_loss(aux, truth)
    length = F.smooth_l1_loss(
        net.length(mem[1]).squeeze(1), (keep.sum(1) - 1).clamp_min(1).float().log()
    )
    bag = torch.zeros_like(mem[2]).scatter_(1, target, 1)
    bow = F.binary_cross_entropy_with_logits(
        mem[2][:, 4:], bag[:, 4:], pos_weight=truth.new_tensor(12.0)
    )
    return ce + 0.45 * bce + 0.22 * rank + 0.18 * length + 3 * bow, torch.stack(
        [ce, bce, rank, length, bow]
    ).detach()


def train(folder, prior, items, audit, texts, arm, seed):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    for f, h in SOURCE.items():
        if digest(prior / f) != h:
            raise ValueError("invalid initial model")
    info = json.loads((prior / "model.json").read_bytes())
    vocab = Vocabulary(prior / "es.model")
    if [vocab.table[i] for i in info["unit_ids"]] != info["words"]:
        raise ValueError("unit mapping")
    net = V6Translator(len(vocab), info["unit_ids"], arm)
    net.initialize(load_file(str(prior / "adapter.safetensors")))
    old = []
    new = []
    for name, p in net.named_parameters():
        (
            new if name.split(".")[0] in {"glr", "detect", "ordered_face"} else old
        ).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": old, "lr": 0.00052}, {"params": new, "lr": 0.0016}],
        weight_decay=0.03,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, EPOCHS, eta_min=0.00006
    )
    target = [torch.tensor(vocab.encode(t)) for t in texts]
    truth = torch.tensor([labels(t) for t in texts], dtype=torch.float32)
    history = []
    start = time.monotonic()
    net.train()
    for epoch in range(EPOCHS):
        pairs = list(range(len(items) // 2))
        random.Random(seed + epoch).shuffle(pairs)
        record = []
        for j in range(0, len(pairs), 10):
            ix = [i for p in pairs[j : j + 10] for i in (2 * p, 2 * p + 1)]
            x, sizes = collate([items[i] for i in ix])
            y = torch.nn.utils.rnn.pad_sequence(
                [target[i] for i in ix], batch_first=True
            )
            optimizer.zero_grad(set_to_none=True)
            loss, sub = objective(net, x, sizes, y, truth[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            record.append(sub)
        schedule.step()
        means = torch.stack(record).mean(0).tolist()
        history.append(
            dict(zip(["ce", "bce", "rank", "length", "bow"], means, strict=True))
        )
        print(
            arm,
            seed,
            epoch + 1,
            [round(m, 5) for m in means],
            round(time.monotonic() - start, 2),
            flush=True,
        )
    folder.mkdir(parents=True, exist_ok=False)
    save_file(net.state_dict(), str(folder / "adapter.safetensors"))
    shutil.copyfile(prior / "es.model", folder / "es.model")
    write(folder / "history.json", history)
    write(
        folder / "model.json",
        {
            "version": 6,
            "seed": seed,
            "epochs": EPOCHS,
            "arm": arm,
            "unit_ids": info["unit_ids"],
            "source": SOURCE,
            "parameters": sum(q.numel() for q in net.parameters()),
            "manifest": digest(audit),
            "hashes": {
                f: digest(folder / f)
                for f in ["adapter.safetensors", "es.model", "history.json"]
            },
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("prior", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--wait", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    groups = plan(a.csv, a.root, a.prior)
    rows = groups["train"]
    out = a.out
    out.mkdir(exist_ok=True, parents=True)
    items = []
    audit = []
    for i, r in enumerate(rows):
        if r["split"] != "train":
            raise ValueError("split")
        x, rec = load_one(a.root, r, a.wait)
        items.append(x)
        audit.append(rec)
        if i % 30 == 29:
            print("loaded", i + 1, flush=True)
    check_groups([audit])
    path = out / "training.json"
    if path.exists() and audit != json.loads(path.read_bytes()):
        raise ValueError("new inputs")
    write(path, audit)
    for seed in SEEDS:
        for arm in ARMS:
            dest = out / f"{arm}{seed}"
            if (dest / "model.json").exists():
                cfg = json.loads((dest / "model.json").read_bytes())
                if (cfg["seed"], cfg["arm"], cfg["manifest"], cfg["epochs"]) != (
                    seed,
                    arm,
                    digest(path),
                    EPOCHS,
                ):
                    raise ValueError("wrong resume")
                continue
            train(
                dest,
                a.prior / "units5",
                items,
                path,
                [r["text"] for r in rows],
                arm,
                seed,
            )


if __name__ == "__main__":
    main()
