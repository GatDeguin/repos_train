"""Exploratory four-name spotter. All streams were exposed before integration."""

import argparse
import json
from pathlib import Path

import numpy as np

from .v15_text_score import read
from .v21_data import save
from .v24_motion import block
from .v26_data import verify
from .v28 import alter, model_input, restore
from .v28_confirm import MODELS, consensus
from .v28_data import audit, streams
from .v28_probe import edit
from .v28_reject import Filter
from .v28_sequence import curves, events
from .v28_tasks import NEW, OLD

FIT = "273a66e34013dfc4e8b6290b81aa17a5382e9738d7993d0fcc72b3efc6330d7b"
GATE = "1a52bdb7d1d255508f8fd3eb4808936d7e5e54b1015b5fb91bf055144c2c1598"
HISTORY = ("ig0", "ig1", "ig2", "ig3", "lo0", "lo5")


def compatible(a, b, ratio=2.0):
    return max(a, b) <= ratio * min(a, b) and min(a, b) > 0


class Integrated:
    def __init__(self, root):
        meta = read(root / "r28/models.json", MODELS)
        self.banks = {}
        for name in ("inverse", "focused"):
            for kind in ("joint", "change"):
                key = name + "_" + kind
                spec = meta["tasks"][key]
                self.banks[name, kind] = (
                    restore(root, key, spec),
                    spec["cut"],
                    spec["support"],
                )
        self.welcome = Filter(root, root / "r28", GATE)

    def inspect(self, pair, opening=None):
        verify(len(pair) == 2 and len(pair[0]) - len(pair[1]) in (0, 1))
        for x in pair:
            verify(
                x.ndim == 2
                and x.shape[1] == 505
                and x.dtype == np.float16
                and np.isfinite(x).all()
                and not x[:, 202:404].any()
                and np.isin(x[:, 404:], [0, 1]).all()
            )
            verify(
                x[:, 463:].any(1).mean() >= 0.8
                and x[:, 411:413].all(1).mean() >= 0.8
                and x[:, 421:463].any(1).mean() >= 0.25
            )
        detail = {}
        discarded = []
        for kind in ("joint", "change"):
            query = model_input(pair, kind)
            for group in ("inverse", "focused"):
                model, cut, support = self.banks[group, kind]
                y = curves(model, query)
                peaks = events(query, y, cut)
                allowed = []
                for p in peaks:
                    name = p["label"]
                    a, b = p["span"]
                    ix = int(np.flatnonzero((query["span"] == p["span"]).all(1))[0])
                    j = y[name][1][ix]
                    r, s = model[name]["span"][j].tolist()
                    p["support"] = [support[name][model[name]["bag"][j]][0], r, s]
                    p["cut"] = cut
                    if compatible(b - a, s - r):
                        allowed.append(p)
                    else:
                        discarded.append(dict(p, reason="duration", kind=kind))
                detail[group, kind] = allowed
        candidates = []
        for name in ("inverse", "focused"):
            y = detail[name, "change"]
            for p in consensus(detail[name, "joint"], y):
                r = min(
                    (t for t in y if t["label"] == p["label"]),
                    key=lambda e: abs(sum(e["span"]) - sum(p["span"])),
                )
                candidates.append(dict(p, change=r))
        w = None
        if opening is not None:
            length, views = opening
            w = self.welcome.call(views)["G"]
            verify(0 < length <= sum(map(len, pair)))
        kept = []
        for c in candidates:
            if any(
                c["label"] != d["label"] and abs(sum(c["span"]) - sum(d["span"])) < 120
                for d in candidates
            ):
                discarded.append(dict(c, reason="conflict"))
            elif (
                w is not None
                and sum(c["span"]) < 2 * length
                and c["label"].lower() not in w
            ):
                discarded.append(dict(c, reason="welcome"))
            else:
                kept.append(c)
        return {
            "events": sorted(kept, key=lambda e: e["span"]),
            "rejected": discarded,
            "welcome": w,
            "release": False,
            "subtitle": None,
        }


def analyze(root):
    from .v28_reject import clips

    check = read(root / "lab28/all.json", FIT)
    verify(audit(root, NEW + OLD) == check)
    model = Integrated(root)
    rec, data = clips(root, True)
    report = {}
    for key in ("na3", *NEW, *HISTORY):
        pair = streams(root, key)
        x = model.inspect(pair)
        x["controls"] = {
            op: model.inspect(alter(pair, op))["events"]
            for op in ("reverse", "shuffle")
        }
        if key in NEW:
            k = key + "a"
            x["with_opening"] = model.inspect(pair, (rec[k]["frames"][1], data[k]))
        print(
            key,
            [(e["label"], e["span"]) for e in x["events"]],
            [(op, len(v)) for op, v in x["controls"].items()],
            flush=True,
        )
        report[key] = x
    print(
        save(
            root / "r28/integrated.json",
            {
                "data": FIT,
                "model": MODELS,
                "gate": GATE,
                "recordings": report,
                "release": False,
            },
        )
    )


def probe(root):
    from .v28_confirm import activity

    model = Integrated(root)
    pair = streams(root, "lo2")
    base = model.inspect(pair)["events"]
    if len(base) != 1:
        return
    a, b = base[0]["span"]
    n = (b - a) // 2
    e = activity(pair)

    def level(i):
        return e[i : i + n - 1].sum(0)

    ref = level(a // 2)
    ranking = sorted(
        range(0, len(e) - n, 2),
        key=lambda i: np.linalg.norm((level(i) - ref) / np.maximum(ref, 0.001)),
    )
    chosen = [a // 2]
    for i in ranking:
        if all(abs(j - i) >= n + 10 for j in chosen):
            chosen.append(i)
        if len(chosen) == 11:
            break
    ok = [block(x)[:, 1, -1] > 0 for x in pair]
    results = []
    for j in chosen:
        ix = [np.flatnonzero(v[j : j + n]) + j for v in ok]
        z = {
            "span": [2 * j, 2 * (j + n)],
            "travel": level(j).tolist(),
            "observed": [len(i) for i in ix],
            "edits": {},
        }
        for part in ("wrist", "digits", "both"):
            for op in ("freeze", "reverse", "shuffle"):
                y = [edit(x, i, part, op) for x, i in zip(pair, ix, strict=True)]
                z["edits"][part + "_" + op] = model.inspect(y)["events"]
        results.append(z)
    print(
        save(
            root / "r28/probe_external.json",
            {"base": base, "records": results, "release": False},
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("panel", "probe", "scan"))
    p.add_argument("--even", type=Path)
    p.add_argument("--odd", type=Path)
    p.add_argument("--reviewed-single", action="store_true")
    a = p.parse_args()
    root = Path(".")
    if a.op == "panel":
        return analyze(root)
    if a.op == "probe":
        return probe(root)
    if not (a.reviewed_single and a.even and a.odd):
        p.error("Se requieren dos series verificadas de una guía de una sola persona.")
    x = []
    for track in (a.even, a.odd):
        with np.load(track, allow_pickle=False) as data:
            x.append(data["x"])
    out = Integrated(root).inspect(x)
    out.pop("rejected")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
