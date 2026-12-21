"""V17. Cross-fit visual heads for local evidence from one reviewed sequence."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v13_model import permute
from .v13_train import configure
from .v14_data import load_pose
from .v14_local import windows
from .v15_train import SOURCE
from .v16_model import pool
from .v16_train import DEV, cutoff, part
from .v17_features import WIDTH, measure, track

PLAN = "fdd003d1ee09bb01b9f4d2b707965bf4e4998fbf872710c6dec7620b5162eecc"
RULE = Path(__file__).resolve().parents[2] / "research/SLT_V17_PROTOCOL.md"
STAMP = "53ddae85cef386f2c69bbcd4c804a8e09e41017cbdd3c4fde4eb68bc2f71555b"
MODES = ("stable", "raw", "permuted", "global")
SEEDS = (1701, 1702)
EPOCHS = 36
FEATURE = "221d6abb47e113ea36cd771dff19f6afcc9f7e8018cf75a92c963df5a256ad5d"


def cohort(root, dev=False):
    area = root / ("held15" if dev else "work")
    ds = verified_json(
        root / ("held15/data.json" if dev else "r14/data.json"), DEV if dev else SOURCE
    )
    review = verified_json(
        area / "review.json", ds["inputs"]["review.json"] if dev else ds["review"]
    )
    rows = ds["clips"]
    if len({r["key"] for r in rows}) != len(rows) or not all(
        review[r["key"]]["ok"] is True for r in rows
    ):
        raise ValueError("admission")
    return ds


def pose(root, c, dev=False):
    key = c["key"]
    x = load_pose(
        root / ("held15" if dev else "work") / "x" / (key + ".npz"), key, c["pose"]
    )
    if len(x) != c["samples"]:
        raise ValueError("clock drift")
    return x


def window_weights(starts, span):
    a, b = span
    ok = (np.asarray(starts) >= a) & (np.asarray(starts) + WIDTH <= b)
    if not ok.any():
        raise ValueError("no contained window")
    return ok / ok.sum()


def local_matrix(rows, plan):
    matched = {q["key"]: q for q in plan}
    sizes = [len(windows(r["samples"])) for r in rows]
    a = np.zeros((len(rows), sum(sizes)), dtype="f")
    i = 0
    for j, r in enumerate(rows):
        q = matched.get(r["key"])
        if q:
            if (
                q["group"] != r["group"]
                or q["fold"] != r["fold"]
                or r["y"][0] != 1
                or not (
                    q["target"][1] <= q["control"][0]
                    or q["control"][1] <= q["target"][0]
                )
            ):
                raise ValueError("local annotation mismatch")
            grid = windows(r["samples"])
            a[j, i : i + sizes[j]] = window_weights(grid, q["target"]) - window_weights(
                grid, q["control"]
            )
        i += sizes[j]
    return torch.from_numpy(a[np.any(a != 0, axis=1)])


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(432))
        self.register_buffer("scale", torch.ones(432))
        self.net = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(432, 48),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(48, 2),
        )

    def normalize(self, x):
        return ((x - self.center) / self.scale).clamp(-4, 4)

    def forward(self, x):
        return self.net(self.normalize(x))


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
    if mode == "permuted":
        y = permute(y, np.array([r["episode"] for r in rows]), 17010)
        orientation = np.random.default_rng(17011).choice([-1.0, 1.0], size=len(rank))
        rank = rank * torch.tensor(orientation[:, None], dtype=torch.float32)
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
        if mode != "global" and len(rank):
            loss = loss + 0.4 * F.softplus(-(rank @ local[:, 0])).mean()
        if not torch.isfinite(loss):
            raise ValueError("training divergence")
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        history.append(round(loss.item(), 8))
    return net.eval(), history


@torch.inference_mode()
def infer(net, items):
    if net.training:
        raise ValueError("eval only")
    lengths = torch.tensor([len(a) for a in items])
    x = torch.from_numpy(np.vstack(items))
    logits = net(x)
    return logits.double().numpy(), pool(logits, lengths).double().numpy()


def readnet(p):
    net = Head()
    net.load_state_dict(load_file(p))
    return net.eval()


def fit(root, out, check=False):
    configure()
    if (
        digest(RULE) != STAMP
        or digest(Path(__file__).with_name("v17_features.py")) != FEATURE
    ):
        raise ValueError("changed design")
    rows = cohort(root)["clips"]
    plan = verified_json(root / "refs17/plan.json", PLAN)["train"]["neg"]
    data = [track(pose(root, c)) for c in rows]
    mats = {b: [measure(a, b) for a in data] for b in [True, False]}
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
            a = mats[mode != "raw"]
            for seed in SEEDS:
                net, h = train(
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
                card["models"][f.name] = {"sha": digest(f), "loss": h}
                if mode == "stable":
                    card["seedcuts"][str(seed)] = cutoff(z, ys)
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
