"""Paired out-of-sample motion losses and TRAIN prototype recurrence. No fitting."""

from statistics import mean, median

import torch
from safetensors.torch import load_file

from .corpus import catalog, key, sha
from .transfer import digest
from .units import FEATURES, collate
from .v6 import DYN
from .v6_score import load
from .v7_folds import keep
from .v8_predict import args, save, select
from .v8_ssl import BLOCKS, CODES, SEED, Motion, visual

MASK_SEEDS = tuple(range(81817, 81821))
TRAIN_SHA = "2c780ed9295bd8324668d45ad0aa0ede2994fb82e2ee3c4411536944c25dca01"


def models(root):
    record = load(root / "pretrain.json")
    if (
        record["seed"] != SEED
        or record["sha"] != digest(root / "motion.safetensors")
        or [n for n, _ in record["blocks"]] != list(BLOCKS)
    ):
        raise ValueError("incomplete pretraining or wrong weights")
    torch.manual_seed(SEED)
    initial = Motion()
    state = load_file(str(root / "initial.safetensors"))
    if any(not torch.equal(p, state[k]) for k, p in initial.named_parameters()):
        raise ValueError("initial checkpoint already changed")
    initial.load_state_dict(state)
    trained = Motion()
    trained.load_state_dict(load_file(str(root / "motion.safetensors")))
    if not (
        torch.equal(initial.mu, trained.mu)
        and torch.equal(initial.sd, trained.sd)
        and bool((trained.sd > 0).all())
    ):
        raise ValueError("different scaling")
    return initial.eval(), trained.eval()


def recurrence(root, episodes):
    # Summarize existing assignments from the uniform-per-clip sample, without reclustering.
    support = load(root / "prototypes.json")
    if [r["code"] for r in support] != list(range(CODES)) or any(
        not 0 <= r["episodes"] <= min(episodes, r["clips"]) for r in support
    ):
        raise ValueError("invalid prototype support")
    counts = [r["episodes"] for r in support]
    return {
        "training_episodes": episodes,
        "prototypes": len(counts),
        "observed": sum(v > 0 for v in counts),
        "multiple_episodes": sum(v >= 2 for v in counts),
        "episode_count_min_median_max": [min(counts), median(counts), max(counts)],
    }


@torch.inference_mode()
def evaluate(pair, items):
    # One batch per cohort, so the reductions in Motion.loss weight bins, not batches.
    # The dense face stream is unused. Avoid padding thousands of unused channels.
    x, n = collate([q[:, : FEATURES + DYN] for q in items])
    z = visual(x)
    del x
    runs = []
    for seed in MASK_SEEDS:
        scores = []
        for model in pair:
            g = torch.Generator().manual_seed(seed)
            scores.append(torch.stack(model.loss(z, n, g)))
        runs.append(torch.stack(scores))
    losses = torch.stack(runs)
    if not bool(torch.isfinite(losses).all()):
        raise ValueError("nonfinite held-out loss")
    metrics = {"clips": len(items), "bins": int(n.sum())}
    for i, name in enumerate(("masked", "future")):
        before, after = losses[:, :, i].T.tolist()
        initial, trained = mean(before), mean(after)
        metrics[name] = {
            "initial": initial,
            "trained": trained,
            "relative_drop": (initial - trained) / initial if initial else None,
            "improved_draws": sum(v < u for u, v in zip(before, after, strict=True)),
        }
    return metrics


def diagnostic(a):
    pair = models(a.out)
    train = load(a.out / "training.json")
    keys = [r["key"] for r in train]
    if len(keys) != 6744 or sha("".join(keys).encode()) != TRAIN_SHA:
        raise ValueError("unverified training support")
    episodes = {r["episode"] for r in train}
    by_key = {key(r): r for r in catalog(a.csv).values()}
    refs = [by_key[k] for k in keys]
    if any(
        r["split"] != "train" or sha(r["video_ref"].encode()) != d["episode"]
        for r, d in zip(refs, train, strict=True)
    ):
        raise ValueError("training episode mismatch")
    panels = {}
    seen = set(keys)
    for panel in ("dev", "test", "unseen"):
        rows, items, audit = select(a, panel)
        selected = {r["key"] for r in audit}
        if (
            len(selected) != len(rows)
            or selected & seen
            or episodes & {r["episode"] for r in audit}
        ):
            raise ValueError("held-out overlap")
        seen.update(selected)
        panels[panel] = evaluate(pair, items)
        if panel != "unseen":
            ids = keep(rows, refs)
            panels[panel + "_filtered"] = evaluate(pair, [items[i] for i in ids])
        del items
    return {
        "mask_seeds": list(MASK_SEEDS),
        "loss": "mean Smooth L1 over masked bins or eligible motion targets at t+2, then mean over draws",
        "sha256": {
            f: digest(a.out / f)
            for f in (
                "training.json",
                "pretrain.json",
                "prototypes.json",
                "motion.safetensors",
                "initial.safetensors",
            )
        },
        "recurrence": recurrence(a.out, len(episodes)),
        "panels": panels,
    }


def main():
    a = args().parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    report = diagnostic(a)
    save(a.out / "diagnostic.json", report)
    print(report["recurrence"])
    for panel, data in report["panels"].items():
        print(panel, data["clips"], data["masked"], data["future"])


if __name__ == "__main__":
    main()
