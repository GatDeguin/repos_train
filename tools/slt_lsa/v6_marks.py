"""Exploratory adjustment of only two token rows using the training prefixes."""

import argparse
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from .model import PAD
from .train import write
from .transfer import digest
from .units import collate
from .v6 import Translator
from .v6_inputs import load_one, plan
from .v6_predict import infer
from .v6_score import NAMES, load, summary


@torch.no_grad()
def teacher(model, items, refs):
    net = model.net
    x = []
    score = []
    targets = []
    ranks = []
    captured = []
    handle = net.output[-1].register_forward_pre_hook(
        lambda _, args: captured.append(args[0])
    )
    try:
        for i in range(0, len(items), 16):
            y = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(model.vocab.encode(t)) for t in refs[i : i + 16]],
                batch_first=True,
            )
            target = y[:, 1:]
            keep = target.ne(PAD)
            m = net.encode(*collate(items[i : i + 16]))[0]
            logits = net.step(y[:, :-1], m, m[1][None].contiguous(), keep)[0]
            v = target[keep]
            ranks.append((logits > logits.gather(1, v[:, None])).sum(1) + 1)
            x.append(
                torch.cat(
                    [captured.pop(), 0.7 * m[1][keep.nonzero(as_tuple=True)[0]]], 1
                )
            )
            score.append(
                torch.cat(
                    [logits[:, :-2].logsumexp(1, keepdim=True), logits[:, -2:]], 1
                )
            )
            targets.append((v - (len(model.vocab) - 3)).clamp_min(0))
    finally:
        handle.remove()
    return (
        torch.cat(x).double(),
        torch.cat(score).double(),
        torch.cat(targets),
        torch.cat(ranks),
    )


def adjust(x, scores, targets):
    w = torch.zeros(2, x.shape[1], dtype=x.dtype, requires_grad=True)
    b = torch.zeros(2, dtype=x.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=100, line_search_fn="strong_wolfe")

    def objective():
        opt.zero_grad()
        z = torch.cat([scores[:, :1], scores[:, 1:] + F.linear(x, w, b)], 1)
        ce = F.cross_entropy(z, targets) + 0.001 * w.square().sum()
        ce.backward()
        return ce

    opt.step(objective)
    return w.detach().float(), b.detach().float()


def report(model, items, refs, targets, ranks):
    return {
        "teacher_top1": [int((ranks[targets == j] == 1).sum()) for j in (1, 2)],
        "targets": [int((targets == j).sum()) for j in (1, 2)],
        "median_rank": [float(ranks[targets == j].median()) for j in (1, 2)],
        "free": summary(refs, infer(model, items)),
    }


def main():
    p = argparse.ArgumentParser()
    for arg in ("csv", "prior", "root", "original", "out"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows = plan(a.csv, a.root, a.prior)["train"]
    items, audit = map(list, zip(*(load_one(a.root, r) for r in rows), strict=True))
    if audit != load(a.original / "training.json"):
        raise ValueError("different training set")
    refs = [r["text"] for r in rows]
    a.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.original / "training.json", a.out / "training.json")
    records = {}
    for name in NAMES[1:]:
        base = a.original / name
        out = a.out / name
        model = Translator(base)
        x, scores, targets, ranks = teacher(model, items, refs)
        before = report(model, items, refs, targets, ranks)
        w, b = adjust(x, scores, targets)
        with torch.no_grad():
            net = model.net
            h = net.lex.weight.shape[1]
            net.output[-1].weight[-2:] += w[:, :h]
            net.lex.weight[-2:] += w[:, h:]
            net.output[-1].bias[-2:] += b
        _, new, labels, after_rank = teacher(model, items, refs)
        torch.testing.assert_close(labels, targets)
        torch.testing.assert_close(
            scores[:, 1:] + F.linear(x, w.double(), b.double()),
            new[:, 1:],
            atol=2e-5,
            rtol=1e-5,
        )
        after = report(model, items, refs, targets, after_rank)
        out.mkdir(exist_ok=False)
        for k in ["es.model", "history.json"]:
            shutil.copyfile(base / k, out / k)
        save_file(net.state_dict(), str(out / "adapter.safetensors"))
        cfg = model.config
        cfg["punctuation"] = {
            "prior": cfg["hashes"]["adapter.safetensors"],
            "max_iter": 100,
            "penalty": 0.001,
        }
        cfg["hashes"]["adapter.safetensors"] = digest(out / "adapter.safetensors")
        write(out / "model.json", cfg)
        records[name] = {"before": before, "after": after}
        print(
            name,
            before["teacher_top1"],
            after["teacher_top1"],
            after["free"]["question"],
            flush=True,
        )
    write(a.out / "diagnostic.json", records)


if __name__ == "__main__":
    main()
