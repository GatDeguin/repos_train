"""After all prediction seals, measure transfer, free text and critical regressions."""

import argparse
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
from statistics import mean

import torch

from .assessment import lexical_f1
from .corpus import sha
from .evaluate import edit
from .train import tokens
from .transfer import digest
from .v6 import SEEDS
from .v6_score import COMMON, indicators, load
from .v8_score import parse
from .v9 import words
from .v9_data import save
from .v9_score import canonical, metrics
from .v10_loop import aligned, ranks, targets
from .v10_predict import MODES, PANELS, panels, verify_decisions
from .v10_specific import specific


def unit_stats(y, z, episode, paired=True):
    if len(episode) != len(y) or z.shape != y.shape:
        raise ValueError("labels")
    groups = defaultdict(list)
    for j, e in enumerate(episode):
        groups[e].append(j)
    if paired:
        idx = list(range(len(episode)))
        if len(idx) % 2 or any(episode[i] != episode[i ^ 1] for i in idx):
            raise ValueError("dyad mismatch")
    else:
        # Descriptive only. Every unordered within-recording combination.
        idx = [
            j
            for group in groups.values()
            for pair in combinations(group, 2)
            for j in pair
        ]
    if not idx:
        return None
    result = ranks(y[idx], z[idx])
    for name, sl in (
        ("negative", slice(0, 1)),
        ("question", slice(1, 2)),
        ("words", slice(2, None)),
    ):
        diff = y[idx][::2, sl] - y[idx][1::2, sl]
        margin = diff * (z[idx][::2, sl] - z[idx][1::2, sl])
        counts = diff.abs().sum(1)
        values = margin.sign().double().sum(1) / counts.clamp_min(1) / 2
        by = defaultdict(list)
        for j in range(len(values)):
            if counts[j] > 0:
                by[episode[idx[2 * j]]].append(float(values[j]))
        if by:
            # Sensitivity to reversing the sign of all votes within a source.
            ties = margin.abs() <= 1e-5
            signs = margin.masked_fill(ties, 0).sign().double()
            tolerant = 0.5 + signs.sum(1) / counts.clamp_min(1) / 2
            series = {}
            for ep, votes in by.items():
                others = [v for key, vs in by.items() if key != ep for v in vs]
                series[sha(ep.encode())] = {
                    "n": len(votes),
                    "score": 0.5 + mean(votes),
                    "without": 0.5 + mean(others) if others else None,
                }
            sums = [sum(x) for x in by.values()]
            gains = [
                sum(x * v for x, v in zip(sums, s, strict=True))
                for s in product((-1, 1), repeat=len(sums))
            ]
            result[name].update(
                {
                    "episodes": len(by),
                    "tolerant": float(tolerant[counts > 0].mean()),
                    "near_ties": int((ties & (diff != 0)).sum()),
                    "by_episode": series,
                    "episode_macro": 0.5 + mean(mean(q) for q in by.values()),
                    "source_flip_tail": sum(g >= sum(sums) - 1e-10 for g in gains)
                    / len(gains),
                }
            )
    if y.size(1) > 2:
        result["specific"] = specific(y, z, episode, paired)
    return result


def binary(y, z):
    out = {}
    for j, k in enumerate(("negative", "question")):
        pred = z[:, j] > 0
        ref = y[:, j] > 0
        tp = int((pred & ref).sum())
        out[k] = {
            "tp": tp,
            "fp": int((pred & ~ref).sum()),
            "fn": int((~pred & ref).sum()),
            "f1": 2 * tp / max(1, int(pred.sum() + ref.sum())),
        }
    return out


def simple(ref, outputs):
    if len(ref) != len(outputs) or not ref:
        raise ValueError("missing hypotheses")
    pairs = list(zip(ref, [x["text"] for x in outputs], strict=True))
    result = {
        "n": len(ref),
        "content": mean(lexical_f1(t, h, COMMON) for t, h in pairs),
        "wer": sum(edit(tokens(t), tokens(h)) for t, h in pairs)
        / max(1, sum(len(tokens(t)) for t in ref)),
        "exact_clips": sum(bool(words(t)) and words(t) == words(h) for t, h in pairs),
        "terminated": sum(x["terminated"] for x in outputs),
        "distinct": len({h for _, h in pairs}),
    }
    for name, i, j in [("neg", 0, 0), ("complete_question", 1, 2)]:
        actual = [indicators(t)[i] for t, h in pairs]
        pred = [indicators(h)[j] for t, h in pairs]
        tp = sum(a * b for a, b in zip(actual, pred, strict=True))
        result[name] = {
            "tp": tp,
            "fp": sum(pred) - tp,
            "fn": sum(actual) - tp,
            "f1": 2 * tp / max(1, sum(actual) + sum(pred)),
        }
    return result


def evaluate(panel, rows, q, vocab):
    paired = panel != "novel"
    ref = [r["text"] for r in rows]
    ep = [r["video_ref"] for r in rows]
    y = targets(rows, vocab)
    candidates = {
        **q["modes"],
        **q["seeds"],
        **{k: {"outputs": v} for k, v in q["secondary"].items()},
    }
    texts = set(ref)
    for item in candidates.values():
        texts.update(d["text"] for d in item["outputs"])
    if paired:
        texts.update(canonical(t) for t in list(texts))
        old, desc = parse(sorted(texts))
    good = [
        m >= 0.125 and n >= 12 for m, n in zip(q["support"], q["samples"], strict=True)
    ]
    ok = [i for i, t in enumerate(good) if t and (not paired or good[i ^ 1])]
    result = {
        "n": len(ref),
        "supported": sum(good),
        "eligible_indices": ok,
        "conditions": {},
    }
    for name, item in candidates.items():
        pred = item["outputs"]
        d = metrics(ref, pred, old, desc) if paired else simple(ref, pred)
        d["distinct"] = len({x["text"] for x in pred})
        d["same_as_real"] = sum(
            x["text"] == t["text"]
            for x, t in zip(pred, q["modes"]["real"]["outputs"], strict=True)
        )
        if "logits" in item:
            z = torch.tensor(item["logits"], dtype=torch.float64)
            d["rank"] = unit_stats(y, z, ep, paired)
            d["threshold"] = binary(y, z)
            k = 5
            top = z[:, 2:].topk(k, dim=1).indices
            match = y[:, 2:].gather(1, top)
            d["top5"] = {
                "matches": int(match.sum()),
                "clips": int((match.sum(1) > 0).sum()),
                "total": int(y[:, 2:].sum()),
            }
            if ok:
                d["supported_rank"] = unit_stats(
                    y[ok], z[ok], [ep[i] for i in ok], paired
                )
        if ok:
            refs = [ref[i] for i in ok]
            out = [pred[i] for i in ok]
            d["supported"] = (
                metrics(refs, out, old, desc) if paired else simple(refs, out)
            )
        result["conditions"][name] = d
    if paired:
        baseline = metrics(
            ref, [{"text": t, "terminated": True} for t in ref], old, desc
        )
        wrong = metrics(
            ref,
            [{"text": ref[i ^ 1], "terminated": True} for i in range(len(ref))],
            old,
            desc,
        )
        if (
            baseline["semantic"]["successes"] != baseline["semantic"]["eligible_pairs"]
            or wrong["semantic"]["successes"]
        ):
            raise ValueError("semantic positive or negative control failed")
        result["checks"] = {
            "identity": baseline["semantic"]["successes"],
            "inverted": wrong["semantic"]["successes"],
        }
    individual = [result["conditions"][str(seed)] for seed in SEEDS]
    result["individual_mean"] = {
        key: mean(d[key] for d in individual)
        for key in ("content", "wer", "exact_clips")
    }
    if paired:
        result["individual_mean"]["successes"] = mean(
            d["semantic"]["successes"] for d in individual
        )
    result["operator"] = {}
    for mode, vals in q["specialist"].items():
        z = torch.tensor(vals, dtype=torch.float64)
        result["operator"][mode] = {
            "rank": unit_stats(y[:, :2], z, ep, paired),
            "threshold": binary(y, z),
        }
    return result


def verify(root, panel, audit, seals):
    file = root / (panel + ".json")
    if digest(file) != seals[panel]:
        raise ValueError("modified predictions")
    q = load(file)
    if q["frozen"] != digest(root / "frozen.json") or q["keys"] != [
        d["key"] for d in audit
    ]:
        raise ValueError("mismatched inputs")
    modes = q["modes"]
    expected = set(MODES) | {"availability", "permuted", "prior"}
    if panel != "novel":
        expected.add("swap")
        if any(
            modes["swap"][k] != [v[j ^ 1] for j in range(len(v))]
            for k, v in modes["real"].items()
        ):
            raise ValueError("bad exchange")
    if set(modes) != expected or set(q["seeds"]) != set(map(str, SEEDS)):
        raise ValueError("missing comparison")
    mean_logits = torch.stack(
        [torch.tensor(q["seeds"][str(k)]["logits"]) for k in SEEDS]
    ).mean(0)
    if not torch.equal(mean_logits, torch.tensor(modes["real"]["logits"])):
        raise ValueError("unverified ensemble")
    return q


def verdict(summary, history):
    criteria = {}
    for panel in ["fresh_dev", "test"]:
        d = summary[panel]["conditions"]
        vote = {
            k: d[k]["rank"]["words"]["score"]
            for k in ("real", "availability", "permuted", "shuffle", "reverse")
        }
        criteria[panel + "_words"] = vote["real"] > max(
            0.5, vote["availability"], vote["permuted"]
        )
        criteria[panel + "_order"] = vote["real"] > max(
            vote["shuffle"], vote["reverse"]
        )
    for panel, label in [("test", "test_filtered"), ("unseen", "unseen")]:
        base = history[label]["arms"]["C"]["real"]
        d = summary[panel]["conditions"]
        r = d["real"]
        criteria[panel + "_semantic"] = r["semantic"]["successes"] > max(
            d[k]["semantic"]["successes"] for k in ["swap", "shuffle"]
        )
        criteria[panel + "_language"] = (
            r["content"] > base["content"] and r["wer"] <= base["wer"]
        )
        if panel == "test":
            for k in ["neg", "neg_head", "q_topic", "complete_question"]:
                criteria[k] = r[k]["f1"] >= base[k]["f1"]
    return {
        "criteria": criteria,
        "lexical_transfer": criteria["fresh_dev_words"] and criteria["test_words"],
        "semantic_screen": all(criteria.values()),
        "unseen_recording_replication": False,
        "release": False,
        "reason": "No certification on new recordings or by signer. Human validation disabled.",
    }


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "run9", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    s = load(a.out / "selected.json")
    verify_decisions(a.out, s)
    freeze = load(a.out / "frozen.json")
    if (
        digest(a.out / "selected.json") != freeze["selection"]
        or digest(a.out / "concepts.json") != s["concepts"]
    ):
        raise ValueError("changed selection")
    seals = load(a.out / "seals.json")
    if set(seals) != set(PANELS):
        raise ValueError("unsealed panel")
    vocab = load(a.out / "concepts.json")
    report = {}
    groups = panels(a)
    truth = targets(aligned(a.csv, groups["dev"], "dev"), vocab)
    for event in s["events"]:
        for t in event["trials"]:
            data = load(a.out / t["name"] / "dev.json")
            if ranks(truth, torch.tensor(data["logits"])) != t["metrics"]:
                raise ValueError("failed to reproduce development selection")
    for name, audit in groups.items():
        q = verify(a.out, name, audit, seals)
        rows = aligned(a.csv, audit, "dev" if name.endswith("dev") else "test")
        report[name] = evaluate(name, rows, q, vocab)
        for m, d in report[name]["conditions"].items():
            print(
                name,
                m,
                round(100 * d["content"], 3),
                round(100 * d["wer"], 3),
                d["exact_clips"],
                d.get("semantic", {}).get("successes"),
                [r["score"] for r in d.get("rank", {}).values()],
                flush=True,
            )
    history = load(a.run9 / "summary.json")
    decision = verdict(report, history)
    for file, data in [("summary.json", report), ("verdict.json", decision)]:
        if a.check and not (a.out / file).exists():
            raise ValueError("missing result")
        save(a.out / file, data)
    print(decision, flush=True)


if __name__ == "__main__":
    main()
