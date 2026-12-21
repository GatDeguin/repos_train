"""Build weak labels and evaluation pairs independently of the V13 network."""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .corpus import catalog, key, sha
from .transfer import digest
from .v6_data import seconds
from .v6_score import load
from .v9_data import save
from .v11_text_score import overlap
from .v11_vision import EVENTS
from .v12_components import SPLIT, validate_split
from .v12_train import CAPTURE, PROTOCOL

RULE = PROTOCOL.with_name("SLT_V13_PROTOCOL.md")
TRACK = "4e7691b41075bc09ce791343ceda3258cd99d9f573940527510cfb2ecbd7cc08"
EVAL = "38e3aed918cef08b1b98a15081958406fb552ea6066a0ec7327354485df3c8a2"
AXES = ("neg", "question")
TONIC = {
    "qué",
    "quién",
    "quiénes",
    "cuál",
    "cuáles",
    "dónde",
    "adónde",
    "cuándo",
    "cómo",
    "cuánto",
    "cuántos",
    "cuánta",
    "cuántas",
}


def verified_json(path, stamp):
    if digest(path) != stamp:
        raise ValueError(f"unexpected source {path}")
    return load(path)


def question(text):
    signs = "".join(c for c in text if c in "¿?")
    if signs:
        return 1 if re.fullmatch(r"(?:¿\?)+", signs) else -1
    return -1 if TONIC.intersection(re.findall(r"\w+", text.lower())) else 0


def codes(z):
    roles = {r for _, r, _ in z}
    return [int("neg" in roles), int(bool({"question", "question_root"} & roles))]


def matches(keys, ep, y, clean, rows, axis):
    classes = defaultdict(lambda: [[], []])
    dur = [seconds(r) for r in rows]
    for i, (label, valid) in enumerate(zip(y, clean, strict=True)):
        if valid and min(label) >= 0:
            classes[ep[i], label[1 - axis]][label[axis]].append(i)
    order = []
    for negatives, positives in classes.values():
        for i in positives:
            for j in negatives:
                ratio = max(dur[i], dur[j]) / min(dur[i], dur[j])
                if ratio > 1.25 or min(float(rows[k]["end"]) for k in (i, j)) > max(
                    float(rows[k]["start"]) for k in (i, j)
                ):
                    continue
                order.append((ratio, keys[i], keys[j], i, j))
    out = []
    used = set()
    for *_, i, j in sorted(order):
        if i not in used and j not in used:
            out.append([i, j])
            used.update((i, j))
    return out


def build(src, prior, out):
    split = verified_json(prior / "components12.json", SPLIT)
    v11 = prior / "SLT-LSA-V11/r11"
    gold = verified_json(v11 / "events.json", EVENTS)
    old = verified_json(v11 / "test.json", EVAL)
    cap = verified_json(prior / "capture12/evidence.json", CAPTURE)["observations"]
    track = verified_json(prior / "pose12/through-reextracted-6744.json", TRACK)
    cat = {key(r): r for r in catalog(src).values()}
    keys = split["keys"]
    rows = [cat[k] for k in keys]
    ep = [r["video_ref"] for r in rows]
    f = validate_split(split, keys, ep)
    ep = [sha(k.encode()) for k in ep]
    groups = {s: i for i, g in enumerate(split["components"]) for s in g["episodes"]}
    g = [groups[s] for s in ep]
    if (
        keys != [v["key"] for v in track]
        or ep != [v["episode"] for v in track]
        or set(keys) != set(gold)
        or any(r["split"] != "train" for r in rows)
    ):
        raise ValueError("bad TRAIN")
    clean = np.zeros(len(keys), bool)
    for j in range(5):
        fit, val = np.flatnonzero(f != j), np.flatnonzero(f == j)
        keep, _ = overlap(
            [rows[i]["text"] for i in fit], [rows[i]["text"] for i in val]
        )
        clean[val[sorted(keep)]] = True
    if clean.sum() != 5763:
        raise ValueError("changed overlap")
    y = [[codes(gold[k])[0], question(cat[k]["text"])] for k in keys]
    pairs = {name: matches(keys, ep, y, clean, rows, j) for j, name in enumerate(AXES)}
    support = {k: [len(v), len({g[i] for i, j in v})] for k, v in pairs.items()}
    out.mkdir(parents=True, exist_ok=True)
    if not all(n >= 100 and m >= 10 for n, m in support.values()):
        raise ValueError(f"insufficient pairs {support}")
    save(
        out / "train.json",
        {
            "protocol": digest(RULE),
            "components": SPLIT,
            "keys": keys,
            "episodes": ep,
            "groups": g,
            "fold": f.tolist(),
            "samples": [q["samples"] for q in track],
            "clean": clean.tolist(),
            "y": y,
            "pairs": pairs,
            "support": support,
        },
    )
    test = old["keys"]
    test_ep = [sha(cat[k]["video_ref"].encode()) for k in test]
    if (
        len(set(test)) != 78
        or set(test_ep) & set(ep)
        or test != [z["key"] for z in cap]
        or test_ep != [z["episode"] for z in cap]
        or any(cat[k]["split"] != "test" for k in test)
    ):
        raise ValueError("invalid MP4 panel")
    labels = [
        [codes(z)[0], question(cat[k]["text"])]
        for k, z in zip(test, old["reference_events"], strict=True)
    ]
    save(
        out / "panel.json",
        {
            "keys": test,
            "episodes": test_ep,
            "y": labels,
            "usable": [q["usable"] for q in cap],
            "historical": True,
        },
    )
    print(
        support,
        dict(
            zip(
                AXES,
                [
                    [int(sum(np.array(y)[:, i] == k)) for k in [-1, 0, 1]]
                    for i in (0, 1)
                ],
                strict=True,
            )
        ),
        digest(out / "train.json"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("csv", "prior", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    build(a.csv, a.prior, a.out)


if __name__ == "__main__":
    main()
