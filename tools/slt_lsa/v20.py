"""Offline V20. An experimental forced choice, never a Spanish translation."""

import argparse
import functools
import json
import operator
import re
from pathlib import Path

from . import v20_pairs, v20_time
from .transfer import digest
from .v9_data import save
from .v20_data import DATA, NATIVE, PLAN, ROUTES, STAMP, inventory, load
from .v20_model import predict, templates


def check_segments(rows, records):
    result = []
    for p in records:
        i = p["idx"]
        r = rows[i]
        if not p["fold"].startswith("ep") or len(r["spans"]) == 1:
            continue
        matches = [
            (a, b)
            for text, a, b in r["spans"]
            if re.search(r"\b(?:hoy|próxim[oa]s?)\b", text.casefold())
        ]
        if len(matches) != 1:
            continue
        a, b = matches[0]
        row = {
            "idx": i,
            "expected": [a, b],
            "start": r["clock_start"],
            "duration": r["duration"],
        }
        for tag in ROUTES:
            y = p[tag]
            if y is None:
                row[tag] = None
                continue
            t = r["clock_start"] + (y["main"]["peak"] + 7.5) / 63 * r["duration"]
            row[tag] = {
                "center": t,
                "in_span": a <= t < b,
                "correct": (y["main"]["margin"] > 0) == bool(r["cue"]),
            }
        result.append(row)
    return result


def run(root):
    rows, plan = inventory(root)
    banks = {tag: load(root, rows, tag == "native") for tag in ROUTES}
    out = root / "r20"
    tc, t = v20_time.run(rows, plan, banks)
    pc, p = v20_pairs.run(rows, plan, banks)
    view = [
        {
            "idx": r["idx"],
            **{tag: r[tag]["main"] if r[tag] is not None else None for tag in ROUTES},
        }
        for r in t
        if r["fold"].startswith("topic")
    ]
    scores = {
        "time": v20_time.report(rows, plan, t),
        "pairs": v20_pairs.report(p),
        "spans": check_segments(rows, t),
        "unavailable": [i for i, x in banks["native"].items() if x is None],
        "release": False,
        "meaning_verified": False,
    }
    weights = {"time": tc, "pairs": pc}
    files = {"weights": weights, "time": t, "pairs": p, "metrics": scores, "view": view}
    for name, content in files.items():
        save(out / (name + ".json"), content)
    seal = {
        "protocol": STAMP,
        "data": DATA,
        "plan": PLAN,
        "native": NATIVE,
        "files": {name: digest(out / (name + ".json")) for name in files},
        "code": {
            f: digest(Path(__file__).with_name(f + ".py"))
            for f in (
                "v20",
                "v20_data",
                "v20_time",
                "v20_pairs",
                "v20_model",
                "v19_model",
            )
        },
    }
    save(out / "seal.json", seal)
    print(digest(out / "seal.json"))
    print(scores["time"]["gates"], scores["pairs"]["gates"])
    print("unavailable", scores["unavailable"])


def inspect(root, i, native):
    rows, plan = inventory(root)
    if i not in functools.reduce(operator.iadd, plan["topics"], []):
        raise ValueError("outside registered temporal panel")
    name, _, ids = next((a, b, c) for a, b, c in v20_time.jobs(rows, plan) if i in b)
    bank = load(root, rows, False, ids)
    model = v20_time.fit(bank, ids, [rows[j]["cue"] for j in ids])
    signal = load(root, rows, native, {i})[i]
    out = predict(signal, templates(bank, ids), model)
    return {
        "idx": i,
        "fold": name,
        "native": native,
        "release": False,
        "meaning_verified": False,
        "text": None,
        "status": "abstain" if out is None else "experimental",
        "evidence": None if out is None else out["main"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--take", type=int)
    parser.add_argument("--native", action="store_true")
    a = parser.parse_args()
    if a.take is not None:
        print(json.dumps(inspect(a.root, a.take, a.native), allow_nan=False))
    elif a.native:
        parser.error("native requires a take")
    else:
        run(a.root)
