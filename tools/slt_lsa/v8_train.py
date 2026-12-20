"""Controlled six-epoch training on paired geometry, RGB when available, and Spanish."""

import argparse
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from .train import write
from .transfer import digest
from .units import collate
from .v6 import SEEDS, Translator
from .v6_score import load
from .v7 import START
from .v8 import ARMS, Evidence, VideoTranslator
from .v8_cache import atomic
from .v8_ssl import BLOCKS, Motion, batching, visual, waitfile

EPOCHS = 6


def motion_cache(cache, out):
    state = load(out / "pretrain.json")
    modelpath = out / "motion.safetensors"
    if state["sha"] != digest(modelpath):
        raise ValueError("motion hash")
    m = Motion()
    m.load_state_dict(load_file(str(modelpath)))
    m.eval().requires_grad_(False)
    manifest = load(out / "training.json")
    start = 0
    for stop, h in state["blocks"]:
        path = cache / f"input-{stop}.pt"
        if digest(path) != h:
            raise ValueError("input changed")
        obj = torch.load(path, weights_only=True)
        if obj["keys"] != [d["key"] for d in manifest[start:stop]]:
            raise ValueError("different motion training sequence")
        items = obj["items"]
        result = [None] * len(items)
        for ids in batching(items, 48, 100):
            x, n = collate([visual(items[i].float()) for i in ids])
            mv, c = m.encode(x, n)
            both = torch.cat([mv, c], -1)
            for j, i in enumerate(ids):
                result[i] = both[j, : n[j]].half()
        atomic(cache / f"motion-{stop}.pt", {"items": result, "source": state["sha"]})
        start = stop
    if start != 6744:
        raise ValueError("incomplete pretraining")
    write(out / "targets.json", load(cache / "targets.json"))


def data(cache, out, seed):
    prior = load(out / "training.json")
    target = cache / "targets.pt"
    targethash = digest(target)
    tag = torch.load(target, weights_only=True)
    records = []
    start = 0
    motionhash = digest(out / "motion.safetensors")
    for stop in BLOCKS:
        path = cache / f"P{seed}-{stop}.pt"
        base = torch.load(path, weights_only=True)
        teacher = torch.load(cache / f"teacher{seed}-{stop}.pt", weights_only=True)
        motion = torch.load(cache / f"motion-{stop}.pt", weights_only=True)
        if (
            base["keys"] != [r["key"] for r in prior[start:stop]]
            or teacher["source"] != digest(path)
            or teacher["targets"] != targethash
            or motion["source"] != motionhash
            or base["source"] != digest(cache / f"input-{stop}.pt")
        ):
            raise ValueError("changed inputs")
        for (h, c, _), (ids, scores), z in zip(
            base["ctx"], teacher["prefix"], motion["items"], strict=True
        ):
            if len(h) != len(z) or not torch.equal(
                ids[:, 0].long(), tag["words"][len(records)][1:]
            ):
                raise ValueError("mismatched targets")
            records.append((torch.cat([h, z], 1), c, ids, scores))
        start = stop
    if len(records) != 6744:
        raise ValueError("training support")
    presence = torch.zeros(len(records), 2502)
    for i, v in enumerate(tag["words"]):
        presence[i, v] = 1
    tag["bag"] = presence[:, tag["active"]]
    freq = tag["bag"].sum(0)
    tag["balance"] = (len(records) - freq) / freq.clamp_min(1)
    tag["slotweight"] = [
        (len(records) / t.sum(0).clamp_min(1)).sqrt().clamp(max=10)
        for t in tag["roles"]
    ]
    return tag, records


def batch(records, ids):
    seq, ctx, ix, scores = zip(*(records[i] for i in ids), strict=True)
    x, n = collate(seq)
    h, motion, codes = x.split([128, 80, 160], dim=-1)
    valid = torch.arange(x.shape[1])[None] < n[:, None]
    b = torch.repeat_interleave(
        torch.arange(len(ids)), torch.tensor([len(t) for t in ix])
    )
    return (
        (h, torch.stack(ctx).float(), valid, motion, codes),
        b,
        torch.cat(ix).long(),
        torch.cat(scores).float(),
    )


def losses(module, tags, records, ids):
    f, b, idx, values = batch(records, ids)
    delta, aux = module(*f)
    changes = delta[b[:, None], idx]
    values = values + F.pad(changes, (0, 1))
    ce = -values.log_softmax(-1)[:, 0]
    ce = (ce / torch.bincount(b)[b]).sum() / len(ids)
    # Role slots share a temporal representation and interact before lexical readout.
    if module.arm == "Z":
        return ce, torch.stack([ce.detach(), *([ce.new_zeros(())] * 4)])
    comp = []
    for logits, t, w in zip(
        aux["roles"], tags["roles"], tags["slotweight"], strict=True
    ):
        y = t[ids] * w
        comp.append(-((logits.log_softmax(-1) * y).sum(1) / y.sum(1)).mean())
    roles = torch.stack(comp).mean()
    bag = tags["bag"][ids]

    def presence(z):
        return F.binary_cross_entropy_with_logits(z, bag, pos_weight=tags["balance"])

    align = presence(aux["alignment"])
    support = presence(aux["evidence"])
    # A positive token is contrasted with a different video in the same duration
    # bucket only if absent in the latter. The paired loss never inserts a word.
    pos = bag * (1 - bag.roll(1, 0))
    margin = aux["evidence"] - aux["evidence"].roll(1, 0)
    pair = (F.softplus(0.6 - margin) * pos).sum() / pos.sum().clamp_min(1)
    loss = ce + 0.24 * roles + 0.4 * align + 0.55 * support + 0.24 * pair
    return loss, torch.stack([ce, roles, align, support, pair]).detach()


def train(seed, arm, tag, records):
    torch.manual_seed(seed)
    width = [t.shape[1] for t in tag["roles"]]
    module = Evidence(2502, tag["active"], width, arm)
    opt = torch.optim.AdamW(module.parameters(), lr=0.0023, weight_decay=0.035)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00023)
    history = []
    began = time.monotonic()
    for epoch in range(EPOCHS):
        stats = []
        for ids in batching([r[0] for r in records], 48, seed + epoch):
            opt.zero_grad(set_to_none=True)
            loss, terms = losses(module, tag, records, ids)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                module.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
            stats.append(terms)
        sched.step()
        means = torch.stack(stats).mean(0).tolist()
        history.append(
            dict(
                zip(
                    ["translation", "roles", "local", "support", "counterfactual"],
                    means,
                    strict=True,
                )
            )
        )
        print(
            seed,
            arm,
            epoch + 1,
            [round(v, 4) for v in means],
            round(time.monotonic() - began, 2),
            flush=True,
        )
    return module, history, width


def freeze(a, base, seed, arm, tags, module, history, width):
    net = VideoTranslator(
        len(base.vocab), base.config["unit_ids"], tags["active"], width, arm
    )
    state = dict(base.net.state_dict())
    state.update({"adapter." + k: v for k, v in module.state_dict().items()})
    state.update(
        {
            "motion." + k: v
            for k, v in load_file(str(a.out / "motion.safetensors")).items()
        }
    )
    net.load_state_dict(state)
    dst = a.out / f"{arm}{seed}"
    dst.mkdir(exist_ok=False)
    save_file(net.state_dict(), str(dst / "adapter.safetensors"))
    shutil.copyfile(a.marks / f"B{seed}" / "es.model", dst / "es.model")
    write(dst / "history.json", history)
    write(
        dst / "model.json",
        {
            "version": 8,
            "seed": seed,
            "arm": arm,
            "epochs": EPOCHS,
            "width": width,
            "active": tags["active"],
            "unit_ids": base.config["unit_ids"],
            "source": START[SEEDS.index(seed)],
            "motion": digest(a.out / "motion.safetensors"),
            "manifest": digest(a.out / "training.json"),
            "parameters": sum(p.numel() for p in module.parameters()),
            "hashes": {
                n: digest(dst / n)
                for n in ("adapter.safetensors", "es.model", "history.json")
            },
        },
    )


def main():
    p = argparse.ArgumentParser()
    for k in ("cache", "marks", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--wait", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.prepare:
        for f in ("training.json", "pretrain.json"):
            waitfile(a.out / f, a.wait)
        motion_cache(a.cache, a.out)
        return
    waitfile(a.out / "targets.json", a.wait)
    for seed in SEEDS:
        if a.seed is not None and a.seed != seed:
            continue
        waitfile(a.cache / f"teacher{seed}-6744.pt", a.wait)
        tags, records = data(a.cache, a.out, seed)
        base = Translator(a.marks / f"B{seed}")
        if (
            base.config["hashes"]["adapter.safetensors"] != START[SEEDS.index(seed)]
            or len(base.vocab) != 2502
        ):
            raise ValueError("wrong decoder")
        for arm in ARMS:
            module, history, width = train(seed, arm, tags, records)
            freeze(a, base, seed, arm, tags, module, history, width)


if __name__ == "__main__":
    main()
