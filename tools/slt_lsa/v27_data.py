"""Private inputs pinned before fitting. No decoded text sent to inference."""

from pathlib import Path

import numpy as np

from .transfer import digest
from .v14_single import permits, statistics
from .v15_text_score import read
from .v26_data import RESEARCH, ROUTES, validate, verify

PROTOCOL = "5e521fc8388d02c1bb391d141f09b1810b1b3f8fcb447e57e4e16822cefc2be6"
OLD = "b71bb8e77dad3b69a6f355ac6ff928f64d2fe24f94ea88e417c1fd6058906c63"
SCORE = "3ef9c7c17769964b779607d332227ab97c00e576edfa9c086cc999a6e7c9c1fc"
DATA = {
    "cn": "42cab897f7b7ef5d4e12cdd735fb9f982e48c0a3ac07aa6600763b37a9899423",
    "apn": "ec99b0142259302ae64428779fce14003eac94f591b2907b6b6f64fea18ef37e",
}
REVIEW = "381600a0461f9513575c1e28f7b3b5314223661fe4b02decb906bc7bba15418c"
HELD = {"cn": (("24",), ("39",), ("42",)), "apn": (("ig0", "lo0", "na8"),)}


def split(rows, held):
    train = sorted(k for k, r in rows.items() if r["group"] not in held)
    query = sorted(set(rows) - set(train))
    verify({rows[k]["group"] for k in query} == set(held))
    verify(
        not {rows[k]["file"] for k in train}.intersection(
            rows[k]["file"] for k in query
        )
    )
    verify(
        all(
            sorted(
                rows[k]["job"]
                for k in query
                if rows[k]["group"] == g and rows[k]["job"]
            )
            == ["a", "b"]
            for g in held
        )
    )
    return train, query


def inputs(root, bank):
    root = Path(root)
    verify(
        digest(RESEARCH / "SLT_V27_PROTOCOL.md") == PROTOCOL
        and digest(root / "study27/score.py") == SCORE
    )
    read(root / "r26/decision.json", OLD)
    task = read(root / f"lab27/{bank}.json", DATA[bank])
    verify(not read(root / f"lab27/{bank}_overlap.json", task["overlap"])["matches"])
    rows = task["rows"]
    views = {tag: {} for tag in ROUTES}
    raw = {}
    seconds = {}
    rev = read(root / "apn27/review.json", REVIEW) if bank == "apn" else {}
    for k, r in rows.items():
        a, b = r["frames"]
        s = read(root / r["path"], r["scan"])
        verify(s["video"] == r["file"] and 0 <= a < b <= s["n"] and b - a >= 32)
        if bank == "apn":
            j = rev[r["group"]]
            verify(j["sha"] == r["scan"] and b <= j["end"])
            for n in j["hands"]:
                verify(
                    len(s["faces"][n]) == 2
                    and s["faces"][n][1][1] > s["faces"][n][0][1] + 0.1
                )
                s["faces"][n] = s["faces"][n][:1]
            verify(permits(statistics(s["faces"][: j["end"]], s["delta"][: j["end"]])))
        verify(permits(statistics(s["faces"][a:b], s["delta"][a:b])))
        for tag in ROUTES:
            with np.load(root / f"tracks27/{tag}/{k}.npz", allow_pickle=False) as f:
                x = f["x"]
            views[tag][k] = validate(
                x, r["views"][tag], 32 if tag == "fixed" else b - a
            )
            if tag == "native":
                raw[k] = x
        seconds[k] = (b - a) / r["fps"]
    for q in HELD[bank]:
        split(rows, q)
    return rows, views, seconds, raw
