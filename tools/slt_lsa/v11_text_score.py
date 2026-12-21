"""Sealed, reference-assisted V11 generation on the first V10.1 TRAIN fold.

No visual predictions or language parser are used in scoring. Both arms get
the complete reference word multiset. These scores only concern realization.
"""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

from .corpus import key, sha
from .transfer import digest
from .v6_data import seconds
from .v6_score import load
from .v8_data import jobs
from .v9_data import save
from .v10_within import pair_indices, partition
from .v11_roles import MODES, ROLES, intervene
from .v11_surface import SIGNED, WORD, surface

SEEDS = ("61101", "61102", "61103")
CONTROL = ("swap_roles", "move_neg", "strip_heads")
ARMS = ("real", "bag")
EVENTS = "85c38207997d1b9a51095347977e39b6991dd11fcc7676dc9ed6006ba1932752"
CATALOG = "4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb"
PROTOCOL = Path(__file__).resolve().parents[2] / "research/SLT_V11_PROTOCOL.md"


def words(text):
    return tuple(WORD.findall(text.lower()))


def split(rows):
    if any(r["split"] != "train" for r in rows):
        raise ValueError("TRAIN only")
    folds = partition([r["video_ref"] for r in rows])
    fit = [r for r, f in zip(rows, folds, strict=True) if f != 0]
    held = [r for r, f in zip(rows, folds, strict=True) if f == 0]
    a, b = ({r["video_ref"] for r in part} for part in (fit, held))
    if a & b or (len(a), len(b), len(fit), len(held)) != (40, 10, 5191, 1553):
        raise ValueError("unexpected cohort")
    return fit, held


def five(sequence):
    return {sequence[i : i + 5] for i in range(len(sequence) - 4)}


def overlap(fit_texts, refs):
    known = {words(t) for t in fit_texts}
    spans = set().union(*(five(t) for t in known))
    same, shared = set(), set()
    for i, text in enumerate(refs):
        t = words(text)
        if t in known:
            same.add(i)
        if spans.intersection(five(t)):
            shared.add(i)
    clean = set(range(len(refs))) - (same | shared)
    return clean, {
        "identical": len(same),
        "shared_five": len(shared),
        "either": len(same | shared),
    }


def verify(keys, refs, events, packet):
    if (
        packet["keys"] != keys
        or len(set(keys)) != len(keys)
        or set(packet["seeds"]) != set(SEEDS)
    ):
        raise ValueError("holdout order or seeds changed")
    bag = [sorted(words(t)) for t in refs]
    for k, expected in zip(keys, bag, strict=True):
        e = events[k]
        if (
            e != sorted(e)
            or [w for w, _, _ in e] != expected
            or any(r not in ROLES or h and h not in expected for _, r, h in e)
        ):
            raise ValueError("invalid unordered reference")

    def check(data, modes):
        if set(data) != set(modes):
            raise ValueError("unexpected prediction modes")
        for texts in data.values():
            if (
                not isinstance(texts, list)
                or len(texts) != len(keys)
                or any(
                    not isinstance(t, str) or sorted(words(t)) != g
                    for t, g in zip(texts, bag, strict=True)
                )
            ):
                raise ValueError("wrong word multiset or missing clip")

    check(packet["modes"], MODES)
    for rec in packet["seeds"].values():
        check(rec, ARMS)


def subset(refs, outputs, idx, paired=False):
    if not idx:
        return None
    targets = [refs[i] for i in idx]
    return {
        name: surface(targets, [texts[i] for i in idx], paired)
        for name, texts in outputs.items()
    }


def delta(metrics):
    if not metrics:
        return {"gain": None, "wer_delta": None}
    a, b = (metrics[k] for k in ARMS)
    return {
        "gain": a["bigram"] - b["bigram"],
        "wer_delta": a["wer"] - b["wer"] if a["words"] else None,
    }


def episode_effects(refs, outputs, groups):
    # Recombine the additive edit counts and per-clip bigram sums. No pairing
    # or reranking across emissions is introduced by leaving a source out.
    rows = {}
    for ep, indices in groups.items():
        d = subset(refs, {k: outputs[k] for k in ARMS}, indices)
        rows[ep] = {**d, **delta(d)}
    for ep, entry in rows.items():
        rest = [v for e, v in rows.items() if e != ep]
        if not rest:
            entry["without"] = None
            continue
        reduced = {}
        for k in ARMS:
            cnt = sum(v[k]["n"] for v in rest)
            nwords = sum(v[k]["words"] for v in rest)
            reduced[k] = {
                "n": cnt,
                "words": nwords,
                "bigram": sum(v[k]["n"] * v[k]["bigram"] for v in rest) / cnt,
                "wer": sum(v[k]["edits"] for v in rest) / nwords if nwords else None,
            }
        entry["without"] = {**reduced, **delta(reduced)}
    return rows


def decision(metrics, episodes):
    dif = delta(metrics)
    wins = sum(d["gain"] > 0 for d in episodes.values())
    checks = {
        "bigram": dif["gain"] >= 0.02 - 1e-12,
        "wer": dif["wer_delta"] is not None and dif["wer_delta"] < 0,
        "emissions": len(episodes) == 10 and wins >= 7,
    }
    return {
        **dif,
        "required_gain": 0.02,
        "episodes_won": wins,
        "episodes_total": len(episodes),
        "checks": checks,
        "passed": all(checks.values()),
    }


def intervention(keys, refs, events, outputs, mode):
    eligible = []
    for i, k in enumerate(keys):
        if intervene(events[k], mode) != events[k]:
            eligible.append(i)
        elif outputs["real"][i] != outputs[mode][i]:
            raise ValueError("text changed for unchanged input")
    if not eligible:
        return {"n": 0, "real": None, "altered": None}
    before, after = outputs["real"], outputs[mode]
    two = subset(refs, {"real": before, "altered": after}, eligible)
    a, b = two["real"], two["altered"]
    counts = Counter()
    changed = changed_words = 0
    for i in eligible:
        changed += SIGNED.findall(before[i].lower()) != SIGNED.findall(after[i].lower())
        changed_words += words(before[i]) != words(after[i])
        x = surface([refs[i]], [before[i]], False)["bigram"]
        y = surface([refs[i]], [after[i]], False)["bigram"]
        counts["wins" if x > y else ("losses" if y > x else "ties")] += 1
    return {
        **two,
        "n": len(eligible),
        "changed": changed,
        "changed_words": changed_words,
        "bigram_drop": a["bigram"] - b["bigram"],
        "wer_increase": b["wer"] - a["wer"],
        "wins": counts["wins"],
        "ties": counts["ties"],
        "losses": counts["losses"],
    }


def evaluate(fit, held, events, packet):
    keys = [key(r) for r in held]
    refs = [r["text"] for r in held]
    episode = [r["video_ref"] for r in held]
    if set(episode) & {r["video_ref"] for r in fit} or set(keys) & {
        key(r) for r in fit
    }:
        raise ValueError("overlapping cohort")
    verify(keys, refs, events, packet)
    groups = {}
    for i, e in enumerate(episode):
        groups.setdefault(sha(e.encode()), []).append(i)
    pair = pair_indices(episode, [seconds(r) for r in held], keys).tolist()
    clean, overlap_counts = overlap([r["text"] for r in fit], refs)
    # Restrict the original pairs, never find replacements after exclusions.
    clean_pair = [p for p in pair if all(i in clean for i in p)]
    outputs = packet["modes"]
    every = list(range(len(keys)))
    overall = subset(refs, outputs, every)
    episodes = episode_effects(refs, outputs, groups)
    rule = decision(overall, episodes)
    clean_all = subset(refs, outputs, sorted(clean))
    replicas = {}
    for seed in SEEDS:
        mode = packet["seeds"][seed]
        measures = subset(refs, mode, every)
        by_ep = episode_effects(refs, mode, groups)
        replicas[seed] = {
            **measures,
            **decision(measures, by_ep),
            "episode_gains": {e: d["gain"] for e, d in by_ep.items()},
            "clean": delta(subset(refs, mode, sorted(clean))),
        }
    gains = [d["gain"] * d["real"]["n"] for d in episodes.values()]
    signal = sum(gains)
    tail = sum(
        sum(s * g for s, g in zip(signs, gains, strict=True)) >= signal - 1e-10
        for signs in product((-1, 1), repeat=len(gains))
    ) / (2 ** len(gains))
    return {
        "assisted": True,
        "release": False,
        "n": len(keys),
        "fit_n": len(fit),
        "fit_episodes": len({r["video_ref"] for r in fit}),
        "passed": rule["passed"],
        "decision": rule,
        "all": overall,
        "pairs": len(pair),
        "paired": subset(refs, outputs, [j for p in pair for j in p], True),
        "seeds": replicas,
        "episodes": episodes,
        "episode_mean_gain": mean(v["gain"] for v in episodes.values()),
        "sign_flip_tail": tail,
        "clean": {
            "n": len(clean),
            "pairs": len(clean_pair),
            "excluded": overlap_counts,
            "all": clean_all,
            "paired": subset(refs, outputs, [j for p in clean_pair for j in p], True),
            **delta(clean_all),
        },
        "interventions": {
            m: intervention(keys, refs, events, outputs, m) for m in CONTROL
        },
        "pair_indices": pair,
        "clean_indices": sorted(clean),
    }


def read_sealed(root):
    path = root / "holdout.json"
    seal = load(root / "holdout_seal.json")
    if digest(path) != seal["sha"]:
        raise ValueError("modified holdout")
    return load(path), seal["sha"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("csv", "training", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    packet, stamp = read_sealed(a.out)
    if digest(a.csv) != CATALOG:
        raise ValueError("different references")
    rows = [r for r, _ in jobs(a.csv, a.training)]
    fit, held = split(rows)
    path = a.out / "events.json"
    if digest(path) != EVENTS:
        raise ValueError("unverified event extraction")
    events = load(path)
    if set(events) != {key(r) for r in rows}:
        raise ValueError("incomplete events")
    result = evaluate(fit, held, events, packet)
    result["hashes"] = {
        "holdout": stamp,
        "events": digest(path),
        "training": digest(a.training),
        "catalog": CATALOG,
        "protocol": digest(PROTOCOL),
        "surface": digest(Path(__file__).with_name("v11_surface.py")),
    }
    f = a.out / "text_summary.json"
    if a.check and not f.exists():
        raise ValueError("missing text result")
    save(f, result)
    print(
        "assisted text",
        result["decision"],
        "clean",
        result["clean"]["gain"],
        flush=True,
    )


if __name__ == "__main__":
    main()
