"""Bounded, resumable selection of weak visual detectors. TRAIN + DEV only."""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .corpus import catalog, key, sha
from .train import tokens
from .transfer import digest
from .v6 import SEEDS
from .v6_data import labels
from .v6_score import COMMON, load
from .v8_data import jobs, verified
from .v9_data import TRAIN, save
from .v10_mil import Detector

BUDGETS = (500, 1500, 3000, 6744)
EPOCHS = 18
DEV = "7f65542552081177084910480794b855b117136ce0a7edcaa17c937fe94facab"
CONTRACT = "SLT_V10_PROTOCOL.md"


def concepts(rows):
    counts = Counter()
    episodes = defaultdict(set)
    for r in rows:
        if r["split"] != "train":
            raise ValueError("training texts required")
        words = set(tokens(r["text"])) - COMMON
        counts.update(words)
        for w in words:
            episodes[w].add(r["video_ref"])
    return [
        "@neg",
        "@q",
        *sorted(w for w, n in counts.items() if n >= 30 and len(episodes[w]) >= 5),
    ]


def targets(rows, vocab):
    ix = {k: i for i, k in enumerate(vocab)}
    y = torch.zeros(len(rows), len(vocab))
    for j, r in enumerate(rows):
        y[j, :2] = torch.tensor(labels(r["text"]))
        for w in set(tokens(r["text"])):
            if w in ix:
                y[j, ix[w]] = 1
    return y


def packed(root, d):
    f = root / "packed" / (d["key"] + ".npz")
    if digest(f) != d["packed"]:
        raise ValueError("wrong packed data")
    with np.load(f, allow_pickle=False) as obj:
        if obj["source"].item() != d["source"]:
            raise ValueError("wrong source")
        x = obj["x"]
    if x.ndim != 2 or x.shape[1] != 1276 or not len(x) or not np.isfinite(x).all():
        raise ValueError("invalid video")
    return x


def aligned(csv, audit, split):
    rows = {key(r): r for r in catalog(csv).values() if r["split"] == split}
    if len({d["key"] for d in audit}) != len(audit):
        raise ValueError("duplicate keys")
    found = [rows[d["key"]] for d in audit]
    if any(
        sha(r["video_ref"].encode()) != d["episode"]
        for r, d in zip(found, audit, strict=True)
    ):
        raise ValueError("recording drift")
    return found


def design(a):
    tasks = jobs(a.csv, a.v8 / "prior/units5/training.json")
    vocab = concepts([r for r, _ in tasks])
    if len(vocab) != 363:
        raise ValueError("wrong vocabulary")
    a.out.mkdir(parents=True, exist_ok=True)
    save(a.out / "concepts.json", vocab)
    fit = load(a.run9 / "training.json")
    if sha("".join(d["key"] for d in fit).encode()) != TRAIN:
        raise ValueError("wrong V9 fit")
    v9 = {d["key"]: d for d in fit}
    allowed = {key(r): h for r, h in tasks}
    if any(allowed[k] != d["pose"] for k, d in v9.items()):
        raise ValueError("changed training identity")
    return tasks, vocab, v9


def cohort(tasks, v9, budget):
    if budget not in BUDGETS:
        raise ValueError("unregistered budget")
    return [(r, h) for j, (r, h) in enumerate(tasks) if j < budget or key(r) in v9]


def cache(xs):
    n = torch.tensor([len(x) for x in xs])
    z = Detector.prepare(
        pad_sequence(
            [torch.as_tensor(x[:, :505], dtype=torch.float32) for x in xs],
            batch_first=True,
        ),
        n,
    )
    return [
        (x[: (t + 3) // 4].half().clone(), t)
        for x, t in zip(z, n.tolist(), strict=True)
    ]


def buckets(items, seed=None, bs=48):
    ids = sorted(range(len(items)), key=lambda i: items[i][1])
    if seed is not None:
        rng = np.random.default_rng(seed)
        for k in range(0, len(ids), bs * 4):
            part = ids[k : k + bs * 4]
            rng.shuffle(part)
            ids[k : k + bs * 4] = part
    batches = [ids[i : i + bs] for i in range(0, len(ids), bs)]
    if seed is not None:
        rng.shuffle(batches)
    return batches


def batch(items, ix):
    return pad_sequence(
        [items[i][0] for i in ix], batch_first=True
    ).float(), torch.tensor([items[i][1] for i in ix])


def prepare(a, subset, v9, mem):
    rows = [r for r, h in subset]
    keys = [key(r) for r in rows]
    todo = sorted(
        ((r, h) for r, h in subset if key(r) not in mem),
        key=lambda v: int(v[0]["n_frames"]),
    )
    for start in range(0, len(todo), 24):
        chunk = todo[start : start + 24]
        xs = []
        for r, h in chunk:
            k = key(r)
            if k in v9:
                x = packed(a.data, v9[k])[:, :505]
            else:
                x = verified(a.poses / "train" / (k + ".npz"), r, h)[:, :505]
            xs.append(x)
        for (r, h), x, rec in zip(chunk, xs, cache(xs), strict=True):
            k = key(r)
            mem[k] = (
                rec,
                {
                    "key": k,
                    "episode": sha(r["video_ref"].encode()),
                    "pose": h,
                    "frames": len(x),
                    "geometry": sha(x.tobytes()),
                },
            )
    return rows, [mem[k][0] for k in keys], [mem[k][1] for k in keys]


def dev(a, vocab):
    idx = load(a.run9 / "summary.json")["dev_filtered"]["indices"]
    audit = load(a.run9 / "dev/audit.json")
    panel = [audit[i] for i in idx]
    if sha("".join(d["key"] for d in panel).encode()) != DEV:
        raise ValueError("unexpected selection panel")
    rows = aligned(a.csv, panel, "dev")
    return cache([packed(a.data, d) for d in panel]), targets(rows, vocab)


def ranks(y, logits):
    if (
        len(y) % 2
        or not len(y)
        or y.shape != logits.shape
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("invalid pairs")
    dy = y[::2] - y[1::2]
    delta = (logits[::2] - logits[1::2]) * dy
    correct = (delta.sign() + 1) * 0.5
    eligible = dy != 0
    result = {}
    for name, sl in [
        ("negative", slice(0, 1)),
        ("question", slice(1, 2)),
        ("words", slice(2, None)),
    ]:
        mask = eligible[:, sl]
        count = mask.sum(-1)
        values = (correct[:, sl] * mask).sum(-1) / count.clamp_min(1)
        result[name] = {
            "n": int((count > 0).sum()),
            "labels": int(count.sum()),
            "score": values[count > 0].double().mean().item() if count.any() else None,
        }
    return result


@torch.no_grad()
def run(net, items, bias):
    net.eval()
    out = torch.empty(len(items), len(bias))
    for ix in buckets(items):
        x, n = batch(items, ix)
        out[ix] = net.from_prepared(x, n)[0] - bias
    return out


def fit(dest, items, y, variant, seed, permute, cohort_sha):
    dest.mkdir(exist_ok=True, parents=True)
    args = {
        "variant": variant,
        "seed": seed,
        "shuffled": permute,
        "cohort": cohort_sha,
        "epochs": EPOCHS,
        "size": len(items),
    }
    path = dest / "weights.safetensors"
    torch.manual_seed(seed)
    net = Detector(y.size(1), variant)
    meta = dest / "fit.json"
    if meta.exists():
        cfg = load(meta)
        if cfg["args"] != args or digest(path) != cfg["sha"]:
            raise ValueError("incompatible resumption")
        w = load_file(str(path))
        bias = w.pop("calibration")
        net.load_state_dict(w)
        return net.eval(), bias
    if permute:
        y = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(91857))]
    freq = (y.sum(0) + 0.5) / (len(y) + 1)
    weight = ((1 - freq) / freq).sqrt().clamp(1, 12)
    bias = weight.log()
    with torch.no_grad():
        net.lex.bias.copy_(freq.logit() + bias)
    scale = torch.ones_like(weight)
    scale[:2] = 4
    optim = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, EPOCHS, eta_min=0.00025)
    trace = []
    for epoch in range(EPOCHS):
        net.train()
        losses = []
        for idx in buckets(items, seed + epoch):
            x, n = batch(items, idx)
            pred, _ = net.from_prepared(x, n)
            loss = F.binary_cross_entropy_with_logits(
                pred, y[idx], weight=scale, pos_weight=weight
            )
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            optim.step()
            losses.append(float(loss.detach()))
        sched.step()
        trace.append(float(np.mean(losses)))
        if (epoch + 1) % 6 == 0:
            print(dest.name, epoch + 1, trace[-1], flush=True)
    tmp = path.with_suffix(".part")
    save_file({**net.state_dict(), "calibration": bias}, str(tmp))
    tmp.replace(path)
    save(meta, {"args": args, "sha": digest(path), "trace": trace})
    return net.eval(), bias


def accept(old, new):
    if old is None:
        return True
    gain = new["words"]["score"] - old["words"]["score"]
    delta = sum(new[k]["score"] - old[k]["score"] for k in ("negative", "question")) / 2
    return gain >= 0.01 and delta >= -0.03


def cycle(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    tasks, vocab, v9 = design(a)
    valid, truth = dev(a, vocab)
    mem = {}
    events = []
    best = None
    architecture = None
    for budget in BUDGETS:
        if budget > a.limit:
            break
        marker = a.poses / f"through-{budget:04}.json"
        while not marker.is_file() and time.monotonic() - start < a.wait:
            time.sleep(3)
        if not marker.is_file():
            if best is None:
                raise FileNotFoundError(marker)
            break
        if [r["key"] for r in load(marker)] != [key(r) for r, _ in tasks[:budget]]:
            raise ValueError("acquisition block")
        subset = cohort(tasks, v9, budget)
        rows, items, audit = prepare(a, subset, v9, mem)
        trainfile = a.out / f"train-{budget}.json"
        save(trainfile, audit)
        y = targets(rows, vocab)
        trials = []
        for arm in [architecture] if architecture else ["mil", "pool"]:
            name = f"{arm}-{budget}-{SEEDS[0]}"
            print("train", name, len(rows), flush=True)
            net, bias = fit(
                a.out / name, items, y, arm, SEEDS[0], False, digest(trainfile)
            )
            pred = run(net, valid, bias)
            decision = ranks(truth, pred)
            save(
                a.out / name / "dev.json",
                {"metrics": decision, "logits": pred.tolist()},
            )
            trials.append(
                {
                    "name": name,
                    "budget": budget,
                    "arm": arm,
                    "n": len(rows),
                    "metrics": decision,
                }
            )
        winner = max(trials, key=lambda v: v["metrics"]["words"]["score"])
        if architecture is None:
            architecture = winner["arm"]
        keep = accept(best["metrics"] if best else None, winner["metrics"])
        if keep:
            best = winner
        evt = {
            "level": budget,
            "trials": trials,
            "retained": keep,
            "incumbent": best["name"],
        }
        events.append(evt)
        save(a.out / f"decision-{budget}.json", evt)
        print(json.dumps(evt), flush=True)
    if a.screen:
        return
    if best is None:
        raise ValueError("no fit")
    b = best["budget"]
    rows, items, audit = prepare(a, cohort(tasks, v9, b), v9, mem)
    fingerprint = digest(a.out / f"train-{b}.json")
    y = targets(rows, vocab)
    models = {}
    for seed in (*SEEDS, -1):
        name = f"{architecture}-{b}-{seed}" if seed > 0 else "permuted"
        net, bias = fit(
            a.out / name,
            items,
            y,
            architecture,
            seed if seed > 0 else SEEDS[0],
            seed < 0,
            fingerprint,
        )
        models[name] = digest(a.out / name / "fit.json")
    save(
        a.out / "selected.json",
        {
            "selected": best,
            "events": events,
            "models": models,
            "concepts": digest(a.out / "concepts.json"),
            "train": fingerprint,
            "protocol": digest(
                Path(__file__).resolve().parents[2] / "research" / CONTRACT
            ),
        },
    )
    print("chosen", best["name"], flush=True)


def main():
    p = argparse.ArgumentParser()
    for k in ["csv", "v8", "run9", "data", "poses", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--limit", type=int, choices=BUDGETS, default=BUDGETS[-1])
    p.add_argument("--wait", type=int, default=0)
    p.add_argument("--screen", action="store_true")
    cycle(p.parse_args())


if __name__ == "__main__":
    main()
