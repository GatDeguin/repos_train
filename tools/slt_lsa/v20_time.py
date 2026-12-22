"""Fit on archive only. Paired temporal reference, unseen program sources and all cues."""

import functools
import operator

import numpy as np

from .v20_data import ROUTES, train_only
from .v20_model import fit, predict, templates


def jobs(rows, plan):
    cues = [i for i, r in rows.items() if r["cue"] is not None]
    for j, pair in enumerate(plan["topics"]):
        yield f"topic{j}", pair, train_only(rows, cues, pair)
    core = functools.reduce(operator.iadd, plan["topics"], [])
    yield "joint", core, train_only(rows, cues, core)
    for ep in sorted({rows[i]["episode"] for i in cues}):
        ev = [i for i in cues if rows[i]["episode"] == ep]
        yield "ep" + ep, ev, train_only(rows, cues, ev)


def run(rows, plan, banks):
    train = banks["archive"]
    cards = {}
    records = []
    for name, ev, ids in jobs(rows, plan):
        model = fit(train, ids, [rows[i]["cue"] for i in ids])
        cards[name] = model
        a = templates(train, ids)
        for i in ev:
            result = {"idx": i, "fold": name}
            for tag, b in banks.items():
                locks = result["archive"]["positions"] if tag == "native" else None
                result[tag] = predict(b[i], a, model, locks)
            records.append(result)
    return cards, records


def overlap(a, b):
    i = max(0, 16 - abs(a - b))
    return i / (32 - i)


def report(rows, plan, records):
    summary = {}
    for group in ["topic", "joint", "ep"]:
        selected = [r for r in records if r["fold"].startswith(group)]
        lookup = {r["idx"]: r for r in selected}
        panel = {}
        for tag in ROUTES:
            stats = {}
            for name in selected[0]["archive"]["margins"]:

                def margin(i, version=tag, method=name, bank=lookup):
                    res = bank[i][version]
                    return None if res is None else res["margins"][method]

                n = []
                hits = []
                for j in [0, 1]:
                    ix = [i for i in lookup if rows[i]["cue"] == j]
                    n.append(len(ix))
                    hits.append(
                        sum(
                            margin(i) is not None and (margin(i) > 0) == bool(j)
                            for i in ix
                        )
                    )
                ok = []
                rank = []
                for a, b in plan["topics"]:
                    valid = margin(a) is not None and margin(b) is not None
                    ok.append(valid and margin(a) <= 0 < margin(b))
                    rank.append(valid and margin(a) < margin(b))
                stats[name] = {
                    "n": n,
                    "hits": hits,
                    "balanced": float(np.mean(np.array(hits) / n)),
                    "both": ok,
                    "order": rank,
                }
            panel[tag] = stats
        support = []
        for i, r in lookup.items():
            x, y = r["archive"], r["native"]
            if not y:
                continue
            s = 2 * rows[i]["cue"] - 1
            iou = overlap(x["main"]["peak"], y["main"]["peak"])
            effects = [
                [s * (p["main"]["margin"] - v) for v in p["erased"]] for p in [x, y]
            ]
            correct = all(
                (p["main"]["margin"] > 0) == bool(rows[i]["cue"]) for p in [x, y]
            )
            robust = correct and iou >= 0.5 and all(a > max(0, b) for a, b in effects)
            support.append(
                {
                    "idx": i,
                    "iou": iou,
                    "correct": correct,
                    "effects": effects,
                    "robust": robust,
                }
            )
        panel["support"] = support
        summary[group] = panel
    primary = summary["topic"]
    gates = {
        "both": all(all(primary[t]["v20"]["both"]) for t in ROUTES),
        "controls": all(
            sum(primary[t]["v20"]["both"]) > sum(s["both"])
            for t in ROUTES
            for m, s in primary[t].items()
            if m != "v20"
        ),
        "stable": sum(x["robust"] for x in primary["support"]) >= 4,
        "joint": all(sum(summary["joint"][t]["v20"]["both"]) >= 2 for t in ROUTES),
    }
    summary["gates"] = gates
    summary["passed"] = all(gates.values())
    return summary
