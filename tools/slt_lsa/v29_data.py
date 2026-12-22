"""Pinned development and evaluation panels for V29. A unit is one continuous guide."""

import re
from pathlib import Path

import numpy as np

from .transfer import digest
from .v15_text_score import read
from .v26_data import RESEARCH, verify
from .v27b import prefix
from .v28_data import audit, streams
from .v28_integrated import FIT
from .v28_tasks import NEW, OLD

PROTOCOL = "78d4468d8431fe0d2f7de474ec63c46763614c85598cf5e387b7eda06e1162ac"
CAPTIONS = "ad1984b0fe569eea863936687671ec2e04260e25d6fcc3d232af22c224816be4"
GREET = ("ig1", "ig2", "lo0", "na0", "na3", "na7", "ti0", "ti1")
CAL = ("na4", "ig0", "lo1", "na5", "ti3", "na6", "lo5")
UNSEEN = ("ig3", "lo2", "lo3", "lo4", "na8", "na9")
STUDY = ("na1", "na2")
TEST = ("ti2", "ti4")
TAGS = ("even", "odd")
# Intervals describe candidates inspected ONLY in training guides. They may contain adjacent signs.
FOCUS = {
    "laguna negra": ("ti0", 2736, 2778),
    "bahía lapataia": ("ti1", 3116, 3158),
    "pampa linda": ("na3", 2596, 2650),
    "el cerro tronador": ("na3", 246, 304),
}
BROAD = {
    "laguna negra": ("ti0", 2646, 2778),
    "bahía lapataia": ("ti1", 3019, 3158),
    "pampa linda": ("na3", 2401, 2678),
    "el cerro tronador": ("na3", 91, 314),
}
LITERAL = {
    "laguna negra": ("ti0", 2646, 2677),
    "bahía lapataia": ("ti1", 3019, 3094),
    "pampa linda": ("na3", 2401, 2578),
    "el cerro tronador": ("na3", 91, 214),
}


def words(s):
    return " ".join(re.findall(r"[^\W_]+", s.lower()))


def inspect(root):
    verify(digest(RESEARCH / "SLT_V29_PROTOCOL.md") == PROTOCOL)
    v = read(root / "lab28/all.json", FIT)
    verify(audit(root, OLD + NEW) == v)
    partitions = GREET + CAL + UNSEEN + STUDY + TEST
    verify(
        set(partitions) == set(OLD + NEW) and len(partitions) == len(set(partitions))
    )
    caps = read(root / "par29/confirmed.json", CAPTIONS)
    for r in caps:
        verify(
            r["match"]
            and r["first_y_estimate"] > 840
            and v[r["source"]]["source"] == r["sha"]
        )
    verify(
        all(
            t[0] in GREET and t[1] < t[2] <= v[t[0]]["frames"]
            for bank in (LITERAL, FOCUS, BROAD)
            for t in bank.values()
        )
    )
    verify({r["source"] for r in caps if "consulta" in r["role"]} == set(TEST))
    known = read(
        root / "lab27/apn.json",
        "ec99b0142259302ae64428779fce14003eac94f591b2907b6b6f64fea18ef37e",
    )["rows"]
    known.update(
        read(
            root / "lab27/fresh.json",
            "3049c49fb033930bdeac1407227c4b1881e3438b2367779100237c4dcdad48d8",
        )["rows"]
    )
    known.update(
        read(
            root / "reject28/manifest.json",
            "491d538f3150667efb487379e4b36a39f2759b539bd59cb8f0d9eac98e59125f",
        )
    )
    openings = [
        words(known[k + "a"].get("text", known[k + "a"].get("subtitle"))) for k in GREET
    ]
    stem = prefix(openings)
    verify(
        all(not any(s in x.replace(" al ", " a el ") for s in FOCUS) for x in openings)
    )
    verify(
        all(
            s
            in words(
                next(
                    v["text"]
                    for v in caps
                    if v["source"] == k and v["frames"] == [a, b]
                )
            )
            for s, (k, a, b) in list(LITERAL.items())[:2]
        )
    )
    return stem, v


def data(root, keys):
    return {k: streams(Path(root), k) for k in keys}


def panel(tracks, positives):
    out = {}
    for k, pair in tracks.items():
        out[k + "_first"] = [x[:75] for x in pair]
        if k not in positives:
            continue
        for i, q in enumerate((0.2, 0.4, 0.6, 0.8)):
            a = int(q * min(map(len, pair))) - 37
            out[k + "_" + str(i)] = [x[a : a + 75] for x in pair]
    return out


def held_frames(root):
    rows = read(root / "par29/confirmed.json", CAPTIONS)
    return {r["source"]: r["frames"] for r in rows if r["source"] in TEST}


def resample(pair, a, b):
    return [x[(a + 1 - i) // 2 : (b + 1 - i) // 2] for i, x in enumerate(pair)]


def compare_sources(root):
    stamps = read(root / "lab28/all.json", FIT)
    return {k: stamps[k]["source"] for k in sorted(stamps)}


def static(x):
    return np.repeat(x[len(x) // 2 : len(x) // 2 + 1], len(x), 0)


def controls(x):
    return {
        "blank": np.zeros_like(x),
        "static": static(x),
        "reverse": x[::-1].copy(),
        "shuffle": x[np.random.default_rng(2901).permutation(len(x))],
    }
