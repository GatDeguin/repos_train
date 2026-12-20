"""Temporal inpainting and prediction without text, then spherical motion clusters."""

import argparse
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from .corpus import key, sha
from .train import write
from .transfer import digest
from .units import FEATURES, POSE, collate, neighbor
from .v6 import DYN
from .v6_score import load
from .v8_data import jobs, verified

BLOCKS = (*range(500, 6501, 500), 6744)
CHANNELS = 202 + 236 + 101 + 168
WIDTH = 80
CODES = 160
SEED = 80817


def visual(x):
    """Shared geometric input, deliberately excluding SHuBERT and GNM."""
    f = x[..., FEATURES : FEATURES + DYN].reshape(*x.shape[:-1], 4, 168).mean(-2)
    return torch.cat([x[..., :438], x[..., POSE - 185 : POSE - 84], f], -1)


def waitfile(file, wait):
    until = time.monotonic() + wait
    while not file.exists() and time.monotonic() < until:
        time.sleep(2)
    if not file.is_file():
        raise FileNotFoundError(file)


def chunk(selected, root, stop, wait):
    plan = root / f"through-{stop:04d}.json"
    waitfile(plan, wait)
    audit = load(plan)
    if len(audit) != stop:
        raise ValueError("wrong block size")
    start = stop - 500 if stop % 500 == 0 else 6500
    for (r, h), d in zip(selected[start:stop], audit[start:], strict=True):
        k = key(r)
        if (
            r["split"] != "train"
            or d["key"] != k
            or d["pose"] != h
            or d["episode"] != sha(r["video_ref"].encode())
        ):
            raise ValueError("unexpected training clip")
        x = verified(root / "train" / (k + ".npz"), r, h)
        if sha(x.tobytes()) != d["x_sha"] or len(x) != d["samples"]:
            raise ValueError("corrupt training pose")
        yield d, x


class Motion(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(CHANNELS))
        self.register_buffer("sd", torch.ones(CHANNELS))
        self.register_buffer("centers", torch.zeros(CODES, WIDTH))
        self.proj = nn.Sequential(
            nn.Linear(CHANNELS, WIDTH), nn.LayerNorm(WIDTH), nn.GELU()
        )
        self.context = nn.Sequential(
            nn.Linear(WIDTH * 3, WIDTH),
            nn.LayerNorm(WIDTH),
            nn.GELU(),
            nn.Linear(WIDTH, WIDTH),
        )
        self.out = nn.LayerNorm(WIDTH)
        self.reconstruct = nn.Linear(WIDTH, CHANNELS)
        self.future = nn.Linear(WIDTH, 118)

    def scale(self, x):
        return ((x - self.mu) / self.sd).clamp(-4, 4)

    def embed(self, z, sizes):
        h = self.proj(z)
        return self.out(h + self.context(neighbor(h, sizes)))

    def encode(self, x, sizes):
        h = self.embed(self.scale(x), sizes)
        sim = F.normalize(h, dim=-1) @ self.centers.T
        v, i = sim.topk(4, dim=-1)
        codes = torch.zeros_like(sim).scatter_(-1, i, (v * 16).softmax(-1))
        return h, codes

    def loss(self, x, sizes, generator):
        z = self.scale(x)
        ix = torch.arange(z.shape[1])[None]
        valid = ix < sizes[:, None]
        mask = torch.rand(z.shape[:2], generator=generator) < 0.24
        # Adjacent bins are context. The future target lies one step beyond that context.
        mask = (
            mask
            | (
                ix
                == torch.floor(
                    torch.rand(len(z), 1, generator=generator) * sizes[:, None]
                )
            )
        ) & valid
        noisy = z.masked_fill(mask[..., None], 0)
        noisy = noisy * (torch.rand(len(z), 1, CHANNELS, generator=generator) > 0.12)
        h = self.embed(noisy, sizes)
        now = F.smooth_l1_loss(self.reconstruct(h[mask]), z[mask])
        future = (ix + 2 < sizes[:, None]) & ~mask
        a, b = future.nonzero(as_tuple=True)
        nxt = (
            F.smooth_l1_loss(self.future(h[a, b]), z[a, b + 2, 202:320])
            if len(a)
            else now * 0
        )
        return now, nxt


def batching(items, batch, seed):
    rng = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(items), generator=rng).tolist()
    for k in range(0, len(order), batch * 10):
        block = sorted(order[k : k + batch * 10], key=lambda i: len(items[i]))
        for j in range(0, len(block), batch):
            yield block[j : j + batch]


@torch.no_grad()
def cluster(m, items, episodes):
    # Subsample uniformly per clip so long messages cannot dominate the inventory.
    bank = []
    idx = []
    for ids in batching(items, 32, SEED):
        x, sizes = collate([items[i] for i in ids])
        h = m.embed(m.scale(x), sizes)
        for j, i in enumerate(ids):
            bank.append(
                h[
                    j,
                    torch.linspace(0, len(items[i]) - 1, min(12, len(items[i])))
                    .round()
                    .long(),
                ]
            )
            idx.extend([i] * len(bank[-1]))
    z = F.normalize(torch.cat(bank), dim=1)
    rng = torch.Generator().manual_seed(SEED)
    centers = z[torch.randperm(len(z), generator=rng)[:CODES]].clone()
    for _ in range(14):
        a = (z @ centers.T).argmax(1)
        s = torch.zeros_like(centers).index_add_(0, a, z)
        centers = torch.where(
            s.norm(dim=1, keepdim=True) > 0, F.normalize(s, dim=1), centers
        )
    m.centers.copy_(centers)
    top = (z @ centers.T).argmax(1).tolist()
    per_code = [set() for _ in range(CODES)]
    for j, c in zip(idx, top, strict=True):
        per_code[c].add(j)
    return [
        {"code": i, "clips": len(ids), "episodes": len({episodes[j] for j in ids})}
        for i, ids in enumerate(per_code)
    ]


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "prior", "root", "cache", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--wait", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    rows = jobs(a.csv, a.prior / "units5/training.json")
    a.out.mkdir(parents=True, exist_ok=True)
    items = []
    episodes = []
    history = []
    traces = []
    m = Motion()
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.03)
    g = torch.Generator().manual_seed(SEED)
    for stop in BLOCKS:
        path = a.cache / f"input-{stop}.pt"
        waitfile(path, a.wait)
        v = torch.load(path, weights_only=True, map_location="cpu")
        begin = len(items)
        if v["keys"] != [key(r) for r, h in rows[begin:stop]]:
            raise ValueError("block key mismatch")
        episodes.extend([r["video_ref"] for r, h in rows[begin:stop]])
        items.extend([visual(q.float()).half() for q in v["items"]])
        traces.append([stop, digest(path)])
        del v
        if stop == 500:
            init = torch.cat(items).float()
            m.mu.copy_(init.mean(0))
            m.sd.copy_(init.std(0).clamp_min(0.04))
            save_file(m.state_dict(), str(a.out / "initial.safetensors"))
        # One pass per incoming block, then three passes over all TRAIN.
        for first in [begin, 0, 0, 0] if stop == 6744 else [begin]:
            if first == 0 and stop == 6744:
                opt.param_groups[0]["lr"] *= 0.65
            parts = []
            for ids in batching(items[first:stop], 48, SEED + len(history)):
                x, sizes = collate([items[first + i] for i in ids])
                opt.zero_grad(set_to_none=True)
                now, nxt = m.loss(x, sizes, g)
                (now + 0.5 * nxt).backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
                opt.step()
                parts.append(torch.stack((now, nxt)).detach())
            score = torch.stack(parts).mean(0).tolist()
            history.append(
                {"begin": first, "end": stop, "mask": score[0], "future": score[1]}
            )
            print(len(history), history[-1], flush=True)
    support = cluster(m, items, episodes)
    write(a.out / "prototypes.json", support)
    save_file(m.state_dict(), str(a.out / "motion.safetensors"))
    write(
        a.out / "pretrain.json",
        {
            "seed": SEED,
            "history": history,
            "blocks": traces,
            "frames": sum(map(len, items)),
            "sha": digest(a.out / "motion.safetensors"),
        },
    )


if __name__ == "__main__":
    main()
