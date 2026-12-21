"""Cross-seed occlusion sensitivity on sealed clips. No supervised localization."""

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .train import tokens
from .transfer import digest
from .v6 import SEEDS
from .v6_score import load
from .v9_data import save
from .v10 import Translator, ensemble
from .v10_loop import aligned, batch, cache, packed
from .v10_predict import PANELS, panels

SPAN = 12
STEP = 4
RATIO = 1.5
HAND_GAP = 0.25
FIELDS = (
    "drop",
    "control_drop",
    "gain",
    "other_gain",
    "specificity",
    "rest_gain",
    "rest_specificity",
)


def choose(x, peak):
    """Match the proposed window on motion and manual coverage, not labels."""
    n = len(x)
    if not 0 <= peak < (n + STEP - 1) // STEP:
        raise ValueError("peak outside clip")
    if n < 2 * SPAN:
        return {"status": "too_short"}
    start = min(max(0, peak * STEP - STEP), n - SPAN)
    seen = x[:, 404:505] > 0.5
    delta = np.abs(np.diff(x[:, :202].astype("f").reshape(n, 101, 2), axis=0))
    motion = (delta * (seen[1:] & seen[:-1])[:, :, None]).mean((1, 2))
    hands = seen[:, 17:59].mean(1)

    def attributes(i):
        return float(motion[i : i + SPAN - 1].mean()), float(hands[i : i + SPAN].mean())

    m, h = attributes(start)
    target = {"start": start, "activity": m, "hands": h}
    if m <= 0:
        return {"status": "inactive", "target": target}
    ranked = []
    for i in range(start % STEP, n - SPAN + 1, STEP):
        if abs(start - i) < SPAN:
            continue
        v, u = attributes(i)
        ratio = v / m
        if 1 / RATIO <= ratio <= RATIO and abs(h - u) <= HAND_GAP:
            ranked.append((abs(math.log(ratio)) + abs(h - u), i, v, u))
    if not ranked:
        return {"status": "unmatched", "target": target}
    _, j, v, u = min(ranked)
    return {
        "status": "matched",
        "target": target,
        "control": {"start": j, "activity": v, "hands": u},
    }


def erase(x, start):
    if start < 0 or start + SPAN > len(x):
        raise ValueError("invalid interval")
    out = x.copy()
    out[start : start + SPAN] = 0
    # Detector.prepare recomputes motion from positions and masks only.
    out[:, 202:404] = 0
    return out


def effect(before, proposal, control, ids):
    """Difference of logit drops for a preselected form and four alternatives."""
    if (
        before.shape != proposal.shape
        or before.shape != control.shape
        or before.ndim != 1
    ):
        raise ValueError("bad score shape")
    if len(set(ids)) != 5 or min(ids) < 2 or max(ids) >= len(before):
        raise ValueError("expected five distinct lexical forms")
    diff = control.double() - proposal.double()
    target = ids[0]
    gain = float(diff[target])
    others = float(diff[ids[1:]].mean())
    rest = (float(diff[2:].sum()) - gain) / (len(diff) - 3)
    return {
        "drop": float(before[target]) - float(proposal[target]),
        "control_drop": float(before[target]) - float(control[target]),
        "gain": gain,
        "other_gain": others,
        "specificity": gain - others,
        "rest_gain": rest,
        "rest_specificity": gain - rest,
    }


@torch.inference_mode()
def probe(networks, xs, scores):
    """Use seed one for both choices and measure effects with the other seeds.

    scores contains sealed corrected logits in SEEDS order, without captions.
    """
    if (
        len(networks) != 3
        or scores.ndim != 3
        or scores.shape[:2] != (3, len(xs))
        or scores.shape[2] < 7
        or not torch.isfinite(scores).all()
    ):
        raise ValueError("invalid seed predictions")
    rows = []
    for start in range(0, len(xs), 32):
        part = xs[start : start + 32]
        items = cache(part)
        ix = sorted(range(len(part)), key=lambda j: items[j][1])
        z, n = batch(items, ix)
        peaks = [None] * len(part)
        for seed, (net, bias) in enumerate(networks):
            logits, local = net.from_prepared(z, n)
            if not torch.equal(
                logits - bias, scores[seed, start : start + len(part)][ix]
            ):
                raise ValueError("original seed replay failed")
            if seed == 0:
                for pos, j in enumerate(ix):
                    ids = (
                        torch.argsort(
                            (logits[pos] - bias)[2:], descending=True, stable=True
                        )[:5]
                        + 2
                    )
                    peak = int(local[pos, :, ids[0]].argmax())
                    peaks[j] = (peak, ids.tolist())
        accepted = []
        masked = []
        for x, (peak, ids) in zip(part, peaks, strict=True):
            design = choose(x, peak)
            record = {"samples": len(x), "peak": peak, "classes": ids, **design}
            if design["status"] == "matched":
                accepted.append(len(rows))
                masked.extend(
                    erase(x, design[k]["start"]) for k in ("target", "control")
                )
            rows.append(record)
        if not accepted:
            continue
        changes = ensemble(networks[1:], masked)
        if not torch.isfinite(changes).all():
            raise ValueError("nonfinite detector response")
        for j, i in enumerate(accepted):
            rows[i]["effects"] = {
                str(s): effect(
                    scores[t + 1, i],
                    changes[t, 2 * j],
                    changes[t, 2 * j + 1],
                    rows[i]["classes"],
                )
                for t, s in enumerate(SEEDS[1:])
            }
    return rows


def stats(rows):
    if not rows:
        return None
    by_seed = {str(s): [d["effects"][str(s)] for d in rows] for s in SEEDS[1:]}
    combined = [
        {k: mean(y[k] for y in d["effects"].values()) for k in FIELDS} for d in rows
    ]
    sources = defaultdict(list)
    for row, values in zip(rows, combined, strict=True):
        sources[row["episode"]].append(values)
    return {
        "n": len(rows),
        "episodes": len(sources),
        "episode_macro": {
            k: mean(mean(d[k] for d in group) for group in sources.values())
            for k in ("gain", "specificity")
        },
        "by_seed": {
            s: {k: mean(r[k] for r in group) for k in FIELDS}
            for s, group in by_seed.items()
        },
        "mean": {k: mean(r[k] for r in combined) for k in FIELDS},
        "gain_positive": sum(r["gain"] > 0 for r in combined),
        "specific_positive": sum(r["specificity"] > 0 for r in combined),
        "both_seeds_positive": sum(
            all(
                min(v["gain"], v["drop"], v["specificity"]) > 0
                for v in d["effects"].values()
            )
            for d in rows
        ),
        "mean_activity_ratio": mean(
            d["control"]["activity"] / d["target"]["activity"] for d in rows
        ),
        "mean_abs_hand_gap": mean(
            abs(d["target"]["hands"] - d["control"]["hands"]) for d in rows
        ),
    }


def summarize(rows, refs, vocab):
    words = [vocab[d["classes"][0]] for d in rows]
    hist = Counter(words)
    lexical = set(vocab[2:])
    sets = [set(tokens(t)) for t in refs]
    counts = defaultdict(Counter)
    episodes = Counter(d["episode"] for d in rows)
    for d, bag in zip(rows, sets, strict=True):
        counts[d["episode"]].update(bag)
    expected = mean(
        counts[d["episode"]][w] / episodes[d["episode"]]
        for d, w in zip(rows, words, strict=True)
    )
    matched = [d for d in rows if d["status"] == "matched"]
    present = [d for d, w, bag in zip(rows, words, sets, strict=True) if w in bag]
    found = {d["key"] for d in present}
    hit = [d for d in matched if d["key"] in found]
    return {
        "clips": len(rows),
        "status": dict(Counter(d["status"] for d in rows)),
        "matched_fraction": len(matched) / len(rows),
        "distinct_forms": len(hist),
        "most_common": [[w, n] for w, n in hist.most_common(5)],
        "reference_with_vocab": sum(bool(bag & lexical) for bag in sets),
        "present": len(present),
        "prevalence": len(present) / len(rows),
        "within_episode_expected": expected,
        "present_matched": len(hit),
        "present_coverage": len(hit) / len(present) if present else None,
        "matched_prevalence": len(hit) / len(matched) if matched else None,
        "all": stats(matched),
        "hit": stats(hit),
        "miss": stats([d for d in matched if d["key"] not in found]),
    }


def check(root):
    seals = load(root / "seals.json")
    if set(seals) != set(PANELS) or any(
        digest(root / (name + ".json")) != h for name, h in seals.items()
    ):
        raise ValueError("all sealed panels required")
    return seals


def collect(a, model, cohorts, seals):
    frozen = digest(a.out / "frozen.json")
    result = {}
    for name, audit in cohorts.items():
        path = a.out / (name + ".json")
        if digest(path) != seals[name]:
            raise ValueError("changed panel")
        packet = load(path)
        if packet["frozen"] != frozen or packet["keys"] != [d["key"] for d in audit]:
            raise ValueError("changed panel identity")
        scores = torch.tensor(
            [packet["seeds"][str(s)]["logits"] for s in SEEDS], dtype=torch.float32
        )
        xs = [packed(a.data, d)[:, :505] for d in audit]
        effects = probe(model.networks, xs, scores)
        result[name] = [
            {"key": d["key"], "episode": d["episode"], **v}
            for d, v in zip(audit, effects, strict=True)
        ]
    return {
        "freeze": frozen,
        "seals": seals,
        "selector": SEEDS[0],
        "evaluators": list(SEEDS[1:]),
        "window": SPAN,
        "max_ratio": RATIO,
        "max_hand_gap": HAND_GAP,
        "panels": result,
    }


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "v8", "run9", "data", "poses", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seals = check(a.out)
    model = Translator(a.out)
    cohorts = panels(a)
    data = collect(a, model, cohorts, seals)
    raw = a.out / "localization.json"
    save(raw, data)
    # Only now read any held-out caption, after persisting all decisions.
    report = {"sha256": digest(raw), "panels": {}}
    all_rows, all_refs = [], []
    test_rows, test_refs = [], []
    for name, audit in cohorts.items():
        refs = [
            r["text"]
            for r in aligned(a.csv, audit, "dev" if name.endswith("dev") else "test")
        ]
        items = data["panels"][name]
        panel = summarize(items, refs, model.concepts)
        report["panels"][name] = panel
        all_refs.extend(refs)
        all_rows.extend(items)
        if not name.endswith("dev"):
            test_rows.extend(items)
            test_refs.extend(refs)
        print(
            name,
            len(items),
            panel["status"],
            panel["present"],
            panel["present_matched"],
            flush=True,
        )
    if len({d["key"] for d in all_rows}) != len(all_rows):
        raise ValueError("overlapping panels")
    report["global"] = summarize(all_rows, all_refs, model.concepts)
    report["test_all"] = summarize(test_rows, test_refs, model.concepts)
    save(a.out / "localization_summary.json", report)


if __name__ == "__main__":
    main()
