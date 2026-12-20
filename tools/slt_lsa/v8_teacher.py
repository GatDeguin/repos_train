"""Cache the fixed autoregressive teacher only on TRAIN prefixes."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .model import PAD
from .transfer import digest
from .v6 import SEEDS, Translator
from .v7 import START
from .v8_cache import atomic
from .v8_ssl import BLOCKS, batching, waitfile


def compress(logits, target):
    # Exact log normalizer when the adapter is initialized. For training only,
    # keep the reference plus the 47 strongest alternatives and a fixed tail mass.
    true = logits.gather(1, target[:, None])
    other = logits.scatter(1, target[:, None], -torch.inf)
    alt, j = other.topk(47, dim=1)
    rest = other.scatter_(1, j, -torch.inf).logsumexp(1, keepdim=True)
    return torch.cat((target[:, None], j), 1), torch.cat((true, alt, rest), 1)


@torch.no_grad()
def teacher(net, ctx, words):
    records = [None] * len(words)
    for ids in batching(words, 32, 16):
        x, c, l = zip(*(ctx[i] for i in ids), strict=True)
        h = pad_sequence(x, batch_first=True).float()
        valid = (
            torch.arange(h.shape[1])[None] < torch.tensor(list(map(len, x)))[:, None]
        )
        memory = h, torch.stack(c).float(), torch.stack(l).float(), valid
        y = pad_sequence([words[i] for i in ids], batch_first=True)
        keep = y[:, 1:] != PAD
        z = net.step(y[:, :-1], memory, memory[1][None].contiguous(), keep)[0]
        targets = y[:, 1:][keep]
        ix, scores = compress(z, targets)
        torch.testing.assert_close(
            -scores.log_softmax(-1)[:, 0],
            F.cross_entropy(z, targets, reduction="none"),
            atol=1e-5,
            rtol=1e-5,
        )
        counts = keep.sum(1).tolist()
        for i, k, t in zip(ids, ix.split(counts), scores.split(counts), strict=True):
            records[i] = (k.short(), t.half())
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("marks", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--wait", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(1)
    models = [Translator(a.marks / f"B{s}") for s in SEEDS]
    if tuple(m.config["hashes"]["adapter.safetensors"] for m in models) != START:
        raise ValueError("frozen teacher identity")
    target = a.cache / "targets.pt"
    tags = torch.load(target, weights_only=True)
    start = 0
    for stop in BLOCKS:
        for seed, model in zip(SEEDS, models, strict=True):
            path = a.cache / f"P{seed}-{stop}.pt"
            waitfile(path, a.wait)
            features = torch.load(path, weights_only=True)
            recorded = teacher(model.net, features["ctx"], tags["words"][start:stop])
            atomic(
                a.cache / f"teacher{seed}-{stop}.pt",
                {"prefix": recorded, "targets": digest(target), "source": digest(path)},
            )
        print(stop, flush=True)
        start = stop


if __name__ == "__main__":
    main()
