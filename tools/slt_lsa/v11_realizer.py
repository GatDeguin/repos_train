"""Learn word order and question punctuation from unordered event multisets.

Each occurrence is selected exactly once. The pointer can copy an unknown form
without attaching position metadata to it. Labels in a teacher-forced batch
refer to the canonical multiset, using the first unused occurrence on ties.
"""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .corpus import key, sha
from .transfer import digest
from .v6_score import load
from .v8_data import jobs
from .v9_data import save
from .v10_within import partition
from .v11_roles import ROLES, intervene

SEEDS = (61101, 61102, 61103)
EPOCHS = 16
PROTOCOL = Path(__file__).resolve().parents[2] / "research/SLT_V11_PROTOCOL.md"
EVENTS = "85c38207997d1b9a51095347977e39b6991dd11fcc7676dc9ed6006ba1932752"
ARMS = ("real", "bag")
H = 80
D = 40
BS = 64


def source(csv, training, root):
    if digest(root / "events.json") != EVENTS:
        raise ValueError("unexpected event extraction")
    rows = [r for r, h in jobs(csv, training)]
    folds = partition([r["video_ref"] for r in rows])
    fit, held = [
        [r for r, use in zip(rows, mask, strict=True) if use]
        for mask in (folds != 0, folds == 0)
    ]
    if (len(fit), len(held)) != (5191, 1553) or {r["video_ref"] for r in fit} & {
        r["video_ref"] for r in held
    }:
        raise ValueError("unexpected split")
    return fit, held, load(root / "events.json")


def observation(events, vocab):
    values = sorted(events)
    n = len(values)
    if not n:
        raise ValueError("need words to realize")
    ids = {w: i + 1 for i, w in enumerate(sorted({w for w, _, _ in values}))}
    matrix = np.asarray(
        [
            [
                vocab.get(w, 1),
                ROLES.index(r),
                vocab.get(h, 1) if h else 0,
                ids[w],
                ids[h] if h else 0,
            ]
            for w, r, h in values
        ],
        dtype=np.int64,
    )
    return matrix


def example(events, vocab, text):
    events = sorted(events)
    matrix = observation(events, vocab)
    by_word = defaultdict(list)
    for j, (w, _, _) in reversed(list(enumerate(events))):
        by_word[w].append(j)
    target = []
    opened = False
    for token in re.findall(r"\w+|[¿?]", text.lower()):
        if token == "¿":
            opened = True
        elif token == "?":
            if target:
                target[-1][2] = 1
        else:
            if not by_word[token]:
                raise ValueError("different event inventory")
            target.append([by_word[token].pop(), int(opened), 0])
            opened = False
    if len(target) != len(events):
        raise ValueError("occurrences missing")
    return matrix, np.array(target, dtype=np.int64)


def collate(items):
    b = len(items)
    t = max(len(x) for x, _ in items)
    m = np.zeros((b, t, 5), np.int64)
    labels = np.zeros((b, t, 3), np.int64)
    for i, (x, y) in enumerate(items):
        m[i, : len(x)] = x
        if y is not None:
            labels[i, : len(x)] = y
    return torch.from_numpy(m), torch.from_numpy(labels)


def batches(items, seed=None):
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    rng = np.random.default_rng(seed)
    if seed is not None:
        for i in range(0, len(order), BS * 2):
            part = order[i : i + BS * 2]
            rng.shuffle(part)
            order[i : i + BS * 2] = part
    groups = [order[i : i + BS] for i in range(0, len(items), BS)]
    if seed is not None:
        rng.shuffle(groups)
    return groups


class Realizer(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.word = nn.Embedding(n, D, padding_idx=0)
        self.role = nn.Embedding(len(ROLES), 20)
        self.node = nn.Sequential(
            nn.Linear(D * 2 + 20, H), nn.LayerNorm(H), nn.GELU(), nn.Dropout(0.10)
        )
        self.mix = nn.Sequential(nn.Linear(3 * H, H), nn.LayerNorm(H), nn.GELU())
        self.start = nn.Parameter(torch.zeros(1, 1, H))
        self.initial = nn.Linear(H, H)
        self.order = nn.GRU(H, H, batch_first=True)
        self.q = nn.Linear(H, H)
        self.k = nn.Linear(H, H)
        self.connections = nn.Embedding(4, 1, padding_idx=0)
        self.sign = nn.Sequential(nn.Linear(H * 2, H), nn.GELU(), nn.Linear(H, 2))
        nn.init.zeros_(self.connections.weight)

    def encode(self, m):
        w, r, h, ix, head = m.unbind(2)
        valid = w != 0
        x = (
            self.node(torch.cat((self.word(w), self.role(r), self.word(h)), 2))
            * valid[:, :, None]
        )
        # Directed adjacency and shared heads depend only on exact word equality.
        parent = (head[:, :, None] == ix[:, None, :]) & (head[:, :, None] > 0)
        child = parent.transpose(1, 2)
        sibling = (head[:, :, None] == head[:, None, :]) & (head[:, :, None] > 0)

        def aggregate(mask):
            v = mask.to(x.dtype)
            return (v / v.sum(2, keepdim=True).clamp_min(1)) @ x

        z = (
            x + self.mix(torch.cat((x, aggregate(parent), aggregate(child)), 2))
        ) * valid[:, :, None]
        initial = self.initial(z.sum(1) / valid.sum(1, keepdim=True)).tanh()[None]
        kind = torch.where(parent, 1, torch.where(child, 2, sibling.long() * 3))
        return z, initial, self.k(z), self.connections(kind).squeeze(3)

    def loss(self, m, target):
        n, t, _ = m.shape
        valid = m[:, :, 0] != 0
        z, hidden, keys, rel = self.encode(m)
        idx = target[:, :, 0]
        a = torch.arange(n)[:, None]
        truth = z[a, idx]
        previous = torch.cat((self.start.expand(n, -1, -1), truth[:, :-1]), 1)
        states, _ = self.order(previous, hidden)
        scores = self.q(states) @ keys.transpose(1, 2) / H**0.5 + F.pad(
            rel[a, idx[:, :-1]], (0, 0, 1, 0)
        )
        used = F.one_hot(idx, t).cumsum(1)
        mask = F.pad(used[:, :-1], (0, 0, 1, 0)).bool() | ~valid[:, None, :]
        loss = F.cross_entropy(scores.masked_fill(mask, -1e6)[valid], idx[valid])
        marks = self.sign(torch.cat((states, truth), 2))
        return loss + 0.65 * F.binary_cross_entropy_with_logits(
            marks[valid], target[:, :, 1:].float()[valid]
        )


def train(csv, training, root, arm, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    fit, held, events = source(csv, training, root)
    ids = [key(r) for r in fit]
    counts = Counter(w for k in ids for w, _, _ in events[k])
    forms = ["<pad>", "<unk>"] + sorted(w for w, v in counts.items() if v >= 2)
    vocab = {w: i for i, w in enumerate(forms)}
    inputs = [example(intervene(events[key(r)], arm), vocab, r["text"]) for r in fit]
    dest = root / f"{arm}-{seed}"
    dest.mkdir(exist_ok=True)
    info = {
        "seed": seed,
        "arm": arm,
        "epochs": EPOCHS,
        "train": sha("".join(ids).encode()),
        "held": sha("".join(map(key, held)).encode()),
        "events": EVENTS,
        "protocol": digest(PROTOCOL),
        "vocab": forms,
    }
    save(dest / "plan.json", info)
    if (dest / "model.json").exists():
        load_model(dest)
        return
    net = Realizer(len(forms))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.0003)
    trace = []
    print(
        arm,
        seed,
        len(forms),
        len(inputs),
        sum(p.numel() for p in net.parameters()),
        flush=True,
    )
    for epoch in range(EPOCHS):
        losses = []
        for ix in batches(inputs, seed + epoch):
            m, y = collate([inputs[j] for j in ix])
            opt.zero_grad(set_to_none=True)
            loss = net.loss(m, y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach().item())
        sched.step()
        trace.append(float(np.mean(losses)))
        print(epoch + 1, trace[-1], flush=True)
    path = dest / "order.safetensors"
    tmp = path.with_suffix(".part")
    save_file(net.state_dict(), str(tmp))
    tmp.replace(path)
    save(
        dest / "model.json",
        {"sha": digest(path), "plan": digest(dest / "plan.json"), "trace": trace},
    )


def load_model(dest):
    plan = load(dest / "plan.json")
    card = load(dest / "model.json")
    model = dest / "order.safetensors"
    if (
        card["plan"] != digest(dest / "plan.json")
        or card["sha"] != digest(model)
        or plan["protocol"] != digest(PROTOCOL)
        or plan["events"] != EVENTS
    ):
        raise ValueError("realizer changed")
    net = Realizer(len(plan["vocab"]))
    net.load_state_dict(load_file(str(model)))
    return plan, net.eval()


def main():
    p = argparse.ArgumentParser()
    for f in ("csv", "training", "out"):
        p.add_argument(f, type=Path)
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--seed", required=True, type=int, choices=SEEDS)
    a = p.parse_args()
    train(a.csv, a.training, a.out, a.arm, a.seed)


if __name__ == "__main__":
    main()
