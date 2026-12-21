"""Paired motion regularization, gated by the original V17 out-of-group splits."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v13_train import configure
from .v14_local import windows
from .v16_model import pool
from .v17_features import features
from .v17_train import (
    EPOCHS,
    FEATURE,
    PLAN,
    SEEDS,
    SOURCE,
    Head,
    cohort,
    cutoff,
    infer,
    local_matrix,
    part,
    pose,
    readnet,
    window_weights,
)

RULE = Path(__file__).resolve().parents[2] / "research/SLT_V18_PROTOCOL.md"
STAMP = "40bcaf274325c82a086efb2a85858f424fe22856cef691c35cbec3c277649ff2"
MODES = ("v18", "sham")


def posture(x):
    if x.ndim != 2 or x.shape[1] != 432:
        raise ValueError("invalid local measurement")
    out = x.clone()
    out[:, 72:] = 0
    return out


def pairs(rows, plan, mode):
    by_key = {}
    offset = 0
    for r in rows:
        grid = windows(r["samples"])
        by_key[r["key"]] = (r, grid, np.arange(offset, offset + len(grid)))
        offset += len(grid)
    rng = np.random.default_rng(1801)
    wx = []
    bg = []
    indices = []
    swaps = 0
    for q in plan:
        p = q["placebo"]
        if not p or q["key"] not in by_key:
            continue
        if p["key"] not in by_key:
            raise ValueError("missing paired observation")
        a, b = by_key[q["key"]][0], by_key[p["key"]][0]
        if (
            a["y"][0] != 1
            or b["y"][0] != 0
            or any(a[t] != b[t] for t in ("fold", "episode", "group"))
        ):
            raise ValueError("invalid pair")
        if mode == "sham" and rng.random() < 0.5:
            q, p = p, q
            swaps += 1
        _, grid, ix = by_key[q["key"]]
        weights = window_weights(grid, q["target"])
        this = np.flatnonzero(weights)
        begin = len(indices)
        indices.extend(ix[this])
        wx.append((begin, weights[this]))
        neg = by_key[p["key"]][2]
        bg.append(np.arange(len(indices), len(indices) + len(neg)))
        indices.extend(neg)
    if not wx:
        raise ValueError("no paired support")
    w = torch.zeros(len(wx), len(indices))
    for j, (offset, v) in enumerate(wx):
        w[j, offset : offset + len(v)] = torch.tensor(v, dtype=torch.float32)
    return (
        torch.tensor(indices, dtype=torch.long),
        w,
        torch.from_numpy(np.concatenate(bg)),
        torch.tensor(list(map(len, bg))),
        swaps,
    )


def specificity(d, weights, background, lengths_bg):
    largest = torch.segment_reduce(d[background].abs(), "max", lengths=lengths_bg)
    return (
        F.softplus(1 - weights @ d + largest)
        + F.smooth_l1_loss(largest, torch.zeros_like(largest), reduction="none")
    ).mean()


def train(rows, inputs, plan, mode, seed):
    if mode not in MODES or len(inputs) != len(rows):
        raise ValueError("mode or count")
    torch.manual_seed(seed)
    net = Head()
    x = torch.from_numpy(np.vstack(inputs))
    lengths = torch.tensor(list(map(len, inputs)))
    if not x.isfinite().all() or len(x) != int(lengths.sum()):
        raise ValueError("invalid batch")
    net.center.copy_(x.mean(0))
    net.scale.copy_(x.std(0, unbiased=False).clamp_min(1e-5))
    y = np.array([r["y"] for r in rows], dtype="f")
    rank = local_matrix(rows, plan)
    ix, weights, background, lengths_bg, swaps = pairs(rows, plan, mode)
    orig = x.index_select(0, ix)
    static = posture(orig)
    y = torch.from_numpy(y)
    pos = (y == 0).sum(0) / (y == 1).sum(0).clamp_min(1)
    opt = torch.optim.AdamW(net.parameters(), lr=0.008, weight_decay=0.04)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.0005)
    history = []
    for _ in range(EPOCHS):
        opt.zero_grad(set_to_none=True)
        local = net(x)
        z = pool(local, lengths)
        err = F.binary_cross_entropy_with_logits(
            z, y.clamp_min(0), reduction="none", pos_weight=pos
        )
        loss = err[y >= 0].mean()
        if len(rank):
            loss = loss + 0.4 * F.softplus(-(rank @ local[:, 0])).mean()
        net.eval()
        full, still = net(torch.cat((orig, static)))[:, 0].chunk(2)
        net.train()
        loss = loss + 0.3 * specificity(full - still, weights, background, lengths_bg)
        if not torch.isfinite(loss):
            raise ValueError("training divergence")
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        history.append(round(loss.item(), 8))
    return net.eval(), history, len(weights), swaps


def fit(root, out, check=False):
    configure()
    if (
        digest(RULE) != STAMP
        or digest(Path(__file__).with_name("v17_features.py")) != FEATURE
    ):
        raise ValueError("changed design")
    rows = cohort(root)["clips"]
    plan = verified_json(root / "refs17/plan.json", PLAN)["train"]["neg"]
    a = [features(pose(root, c)) for c in rows]
    results = []
    out.mkdir(exist_ok=True)
    for j in range(5):
        tr, cal, ev = part(rows, j)
        card = {
            "fold": j,
            "train": tr.tolist(),
            "cal": cal.tolist(),
            "eval": ev.tolist(),
            "models": {},
            "cuts": {},
            "seedcuts": {},
        }
        ys = np.array([rows[i]["y"] for i in cal])
        for mode in MODES:
            vals = []
            card["seedcuts"][mode] = {}
            for seed in SEEDS:
                net, h, n, swaps = train(
                    [rows[i] for i in tr], [a[i] for i in tr], plan, mode, seed
                )
                f = out / f"{j}-{mode}-{seed}.safetensors"
                if not check and not f.exists():
                    save_file(net.state_dict(), str(f))
                old = readnet(f)
                if not all(
                    torch.equal(v, old.state_dict()[k])
                    for k, v in net.state_dict().items()
                ):
                    raise ValueError("weight drift")
                _, z = infer(old, [a[i] for i in cal])
                vals.append(z)
                card["models"][f.name] = {
                    "sha": digest(f),
                    "loss": h,
                    "pairs": n,
                    "swapped": swaps,
                }
                card["seedcuts"][mode][str(seed)] = cutoff(z, ys)
            card["cuts"][mode] = cutoff(np.mean(vals, 0), ys)
        results.append(card)
        print(j, "sealed", len(tr), len(cal), len(ev), flush=True)
    seal = {
        "source": SOURCE,
        "plan": PLAN,
        "protocol": STAMP,
        "features": FEATURE,
        "train_code": digest(Path(__file__)),
        "cards": results,
        "release": False,
    }
    p = out / "weights.json"
    if not check and not p.exists():
        save(p, seal)
    if verified_json(p, digest(p)) != seal:
        raise ValueError("training manifest drift")
    print(digest(p))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--check", action="store_true")
    fit(**vars(p.parse_args()))
