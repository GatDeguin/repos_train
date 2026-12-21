"""Paired temporal learning on the frozen V8 representation. Never loads DEV or TEST features."""

import argparse
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .model import EOS, PAD
from .train import write
from .transfer import digest
from .units import collate
from .v6 import SEEDS
from .v8 import Translator as Previous
from .v9 import ARMS, START, Pipeline, Readout, Vocabulary, extension
from .v9_data import groups, inputs, save

EPOCHS = 18


@torch.no_grad()
def memories(base, items):
    records = []
    for k in range(0, len(items), 16):
        x, n = collate(items[k : k + 16])
        h, c, z, _ = base.encode(x, n)[0]
        for j, t in enumerate(n):
            records.append((h[j, :t].clone(), c[j].clone(), z[j].clone()))
    return records


def batch(records, ids):
    h, c, z = zip(*(records[i] for i in ids), strict=True)
    x, n = collate(h)
    valid = torch.arange(x.shape[1])[None, :] < n[:, None]
    return (x, torch.stack(c), torch.stack(z), valid), n


def shuffled(memory, n, g):
    h, c, z, v = memory
    mixed = h.clone()
    for j, t in enumerate(n.tolist()):
        order = torch.randperm(t, generator=g)
        mixed[j, :t] = h[j, order]
    # Hold global and lexical cues fixed. Only the ordered pathway can discriminate.
    return (mixed, c, z, v)


def losses(head, f, n, targets, g, contrast):
    y = pad_sequence(targets, batch_first=True)
    x, t = y[:, :-1], y[:, 1:]
    valid = t != PAD
    memory = head.encode(f, n)[0]
    logits = head.step(x, memory, memory[1][None].contiguous(), valid)[0]
    pos = -F.cross_entropy(logits, t[valid], reduction="none")
    b = valid.nonzero(as_tuple=True)[0]
    ce = -(pos / valid.sum(1)[b]).sum() / len(n)
    zero = ce.detach() * 0
    if not contrast:
        return ce, torch.stack((ce.detach(), zero, zero))
    other = (
        torch.arange(len(n)) ^ 1 if len(n) % 2 == 0 else torch.arange(len(n)).roll(1)
    )
    keep = (t >= 4) & (t != EOS)
    different = keep & ~(t[:, :, None] == t[other, None, :]).any(-1)
    # Compare the same correct prefix on a foil. Disable decoder dropout
    # identically on both sides of the margin, while retaining gradients.
    head.eval()
    try:
        own = head.encode(f, n)[0]
        foil = tuple(v[other] for v in own)
        perturbed = head.encode(shuffled(f, n, g), n)[0]

        def score(mem, mask):
            z = head.step(x, mem, mem[1][None].contiguous(), mask)[0]
            return -F.cross_entropy(z, t[mask], reduction="none")

        def rank(m, mask, gap):
            if not mask.any():
                return zero
            delta = score(own, mask) - score(m, mask)
            return F.softplus(gap - delta).mean()

        paired = rank(foil, different, 1.0)
        order = rank(perturbed, keep & (n[:, None] > 1), 0.6)
    finally:
        head.train()
    return ce + 0.18 * paired + 0.13 * order, torch.stack([ce, paired, order]).detach()


def batches(count, focus, seed):
    # Keep each of the 180 matched historical pairs together. Add the five
    # extra rows once, then one deliberate six-clip focus batch per epoch.
    if count != 365 or len(focus) != 6:
        raise ValueError("fit support")
    g = torch.Generator().manual_seed(seed)
    pairs = torch.randperm(180, generator=g)
    for j in range(0, 180, 12):
        yield [q for i in pairs[j : j + 12].tolist() for q in (2 * i, 2 * i + 1)]
    yield list(range(360, 365))
    yield focus


def train(a, base, records, rows, focus, arm, lex, pieces=None):
    seed = a.seed
    torch.manual_seed(seed)
    extra = lex if arm != "K" else []
    root = a.v8 / "run8" / f"V{seed}"
    if pieces is not None:
        from .v9 import Pieces

        vocab = Pieces(root / "es.model", pieces)
    else:
        vocab = Vocabulary(root / "es.model", extra)
    y = [torch.tensor(vocab.encode(r["text"])) for r in rows]
    if extra and any((v == 3).any() for v in y):
        raise ValueError("incomplete training vocabulary")
    net = Readout(base.net, len(vocab) - len(base.vocab)).train()
    old = []
    new = []
    for name, w in net.named_parameters():
        if w.requires_grad:
            (
                old
                if name.startswith(("decoder.", "query.", "output.0", "output.1"))
                else new
            ).append(w)
    opt = torch.optim.AdamW(
        [{"params": old, "lr": 0.0007}, {"params": new, "lr": 0.0035}],
        weight_decay=0.015,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00035)
    history = []
    g = torch.Generator().manual_seed(seed + 600)
    for epoch in range(EPOCHS):
        stats = []
        for ids in batches(len(rows), focus, seed + epoch):
            f, n = batch(records, ids)
            opt.zero_grad(set_to_none=True)
            loss, parts = losses(net, f, n, [y[i] for i in ids], g, arm == "C")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            stats.append(parts)
        scheduler.step()
        scores = torch.stack(stats).mean(0).tolist()
        history.append({"ce": scores[0], "swap": scores[1], "order": scores[2]})
        print(seed, arm, epoch + 1, *[round(x, 5) for x in scores], flush=True)
    dest = a.out / f"{arm}{seed}"
    dest.mkdir(exist_ok=False)
    pipe = Pipeline(base.net, net.eval())
    save_file(pipe.state_dict(), str(dest / "adapter.safetensors"))
    shutil.copyfile(root / "es.model", dest / "es.model")
    write(dest / "history.json", history)
    cfg = {k: base.config[k] for k in ("seed", "unit_ids", "width", "active")}
    cfg.update(
        version=9,
        arm=arm,
        epochs=EPOCHS,
        extra=extra,
        manifest=digest(a.out / "training.json"),
        source=START[SEEDS.index(seed)],
        trainable=sum(w.numel() for w in net.parameters() if w.requires_grad),
        hashes={
            f: digest(dest / f)
            for f in ["es.model", "adapter.safetensors", "history.json"]
        },
    )
    if pieces is not None:
        (dest / "pieces.model").write_bytes(pieces)
        cfg["hashes"]["pieces.model"] = digest(dest / "pieces.model")
    write(dest / "model.json", cfg)


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "v8", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--wait", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    g, source = groups(a.csv, a.v8, a.root)
    rows = g["fit"]
    items, audit = inputs(rows, a.root, source, a.wait)
    a.out.mkdir(exist_ok=True, parents=True)
    save(a.out / "training.json", audit)
    base = Previous(a.v8 / "run8" / f"V{a.seed}")
    if base.config["hashes"]["adapter.safetensors"] != START[SEEDS.index(a.seed)]:
        raise ValueError("different V8")
    records = memories(base.net, items)
    focus = [rows.index(r) for r in g["focus"]]
    lex = extension(base.vocab, rows)
    if len(lex) != 270:
        raise ValueError("wrong extension")
    for arm in ARMS:
        train(a, base, records, rows, focus, arm, lex)


if __name__ == "__main__":
    main()
