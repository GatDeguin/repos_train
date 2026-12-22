"""Exploratory, same-program sequence matching. Never authorize subtitles."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from . import v24_motion as m
from . import v25_local as loc
from . import v25_train as train
from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v24_extent import comparator
from .v25 import MODES, evidence, probes

PARENT = "711a9b21b1fc0f015c344f88a9d83fe2031a99b0669afbfafc505e5cf62cf427"
LABELS = "374bfa2563f2d62d45fa44b49b62f0c028df1c4a1b88d2be825861243e1bf904"
PROTOCOL = "de44c3ed7f35d2e798e28bcd3095c108a7fd0f4b861e75fb8f8494e10ae9f9ca"


def normalize(q, steps=24):
    if len(q) == 0:
        raise ValueError("empty trajectory")
    at = np.linspace(0, len(q) - 1, steps)
    a = at.astype(int)
    return q[a] + (at - a)[:, None] * (q[np.minimum(len(q) - 1, a + 1)] - q[a])


def dtw(a, b):
    if len(a) != len(b):
        raise ValueError("normalized windows required")
    cost = cdist(a, b, "sqeuclidean")
    n = len(a)
    dp = np.full((n + 1, n + 1), np.inf)
    dp[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - 6), min(n, i + 6) + 1):
            dp[i, j] = cost[i - 1, j - 1] + min(
                dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1]
            )
    return float(dp[-1, -1] / n)


def sides(x, c):
    # Exclude the central 13 frames before extracting any features.
    return tuple(
        normalize(loc.tracks(q)) if len(q) >= 19 else None
        for q in (x[: max(0, c - 6)], x[c + 7 :])
    )


def distance(a, b):
    vals = [
        dtw(x, y) if x is not None and y is not None else (0.0 if x is y else 12.0)
        for x, y in zip(a, b, strict=True)
    ]
    return float(np.mean(vals))


def entity_features(x):
    q = normalize(x, 12)
    delta = q[3:] - q[:-3]
    return np.r_[
        q.flatten() / np.sqrt(len(q)), 0.68 * delta.flatten() / np.sqrt(len(delta))
    ]


def windows(n, ratio):
    # Search inside the prefix using the training support's relative position.
    return [
        (a, a + w)
        for w in (12, 16, 20, 24, 28, 32)
        for a in range(0, n - w + 1, 2)
        if abs((a + w / 2) / n - ratio) <= 0.22
    ]


class Align:
    def __init__(self, t, z, lab):
        self.bank = {}
        self.length = {}
        self.ref = {}
        self.ratio = {}
        self.editor = loc.Support(t, z)
        if set(lab["templates"]) != set(t["support"]) or set(lab["objects"]) != set(
            t["objects"]
        ):
            raise ValueError("changed supports")
        for i, (a, b) in lab["templates"].items():
            word = t["support"][i][0]
            self.bank[word] = sides(z[i], (a + b) // 2)
            self.length[word] = len(z[i])
            if t["templates"][i][1]:
                h, lo, hi = lab["objects"][i][0]
                if h != t["templates"][i][1]:
                    raise ValueError("reference")
                self.ratio[word] = (lo + hi) / (a + b)
        for i, entries in lab["objects"].items():
            f = loc.tracks(z[i], True)
            for word, a, b in entries:
                if word not in loc.tokens(t["texts"][i]) or not 0 <= a < b <= len(f):
                    raise ValueError("alignment")
                self.ref.setdefault(word, []).append(entity_features(f[a:b]))
        self.cut = None

    def score(self, x, c):
        q = sides(x, c)
        return {w: distance(q, p) for w, p in self.bank.items()}

    def estimate(self, x, c, by_length=False):
        cost = self.score(x, c)
        unit = (
            min(self.length, key=lambda w: abs(len(x) - self.length[w]))
            if by_length
            else min(cost, key=cost.get)
        )
        ref = ""
        span = None
        d = {}
        if unit in self.ratio and c >= 25:
            f = loc.tracks(x[: c - 6], True)
            win = windows(len(f), self.ratio[unit])
            if win:
                q = np.stack([entity_features(f[a:b]) for a, b in win])
                grids = {
                    name: cdist(q, np.array(ws), "sqeuclidean").min(1)
                    for name, ws in self.ref.items()
                }
                d = {name: float(w.min()) for name, w in grids.items()}
                ref = min(d, key=d.get)
                span = list(win[int(grids[ref].argmin())])
        return {
            "unit": unit,
            "ref": ref,
            "ref_span": span,
            "rd": d,
            "ud": cost,
            "accept": min(cost.values()) < self.cut,
        }

    def read(self, x, c, n, by_length=False):
        e = self.estimate(x, c, by_length)
        s = self.editor.render(n, e)
        return {**e, "number": n, "adapted": s, "gated": s if e["accept"] else ""}


def perturb(x, span, op):
    a, b = span
    if op == "erase":
        return m.hide(x, span)
    u = x.copy()
    if op == "mix":
        u[a:b] = x[a:b][np.random.default_rng(2501).permutation(b - a)]
    elif op == "center":
        u[a:b] = x[(a + b) // 2]
    elif op == "invert":
        u[a:b] = x[a:b][::-1]
    else:
        raise ValueError("intervention")
    return u


def audit(align, x, net, floor, r, spans):
    out = {}
    c = r["span"][0] + 4
    for tag, span in spans.items():
        if span is None:
            continue
        alt = comparator(x, {"span": span, "centers": []})
        if alt is None:
            continue
        result = {"span": span, **alt}
        for where, s in [("inside", span), ("outside", alt["control"])]:
            result[where] = {}
            for op in ["erase", "mix", "center", "invert"]:
                v = perturb(x, s, op)
                p, _ = evidence(net, v)
                n = train.decision(p, floor)
                e = align.read(v, p["M"]["span"][0] + 4, n)
                fixed = align.read(v, c, r["number"])
                result[where][op] = {
                    "number": n,
                    "span": p["M"]["span"],
                    "unit": e["unit"],
                    "ref": e["ref"],
                    "adapted": e["adapted"],
                    "fixed": fixed["adapted"],
                }
        out[tag] = result
    return out


def run(root, out):
    if digest(train.DOC.with_name("SLT_V25_FOLLOWUP.md")) != PROTOCOL:
        raise ValueError("contract")
    t, z, _u, _rows, _spans, tr, test, x, y = train.intake(root)
    seal = read(out / "seal.json", PARENT)
    lock = read(out / "lock.json", seal["lock"])
    floor = read(out / "train.json", lock["trained"])["floor"]
    trace = read(out / "trace.json", seal["records"]["trace"])
    align = Align(t, z, read(root / "lab25/align.json", LABELS))
    net = train.nets(root / "r24/weights.safetensors")
    costs = {
        i: min(align.score(x[i], evidence(net, x[i])[0]["M"]["span"][0] + 4).values())
        for i in tr
    }
    align.cut = float(np.quantile(list(costs.values()), 0.05))
    dest = out / "b"
    h = save(
        dest / "fit.json",
        {
            "costs": costs,
            "cut": align.cut,
            "contract": PROTOCOL,
            "parent": PARENT,
            "release": False,
            "labels": LABELS,
        },
    )
    results = {}
    view = {}
    checks = {}
    for i in map(str, test):
        if int(i) in t["skip"]:
            continue
        results[i] = {}
        view[i] = {}
        for name, bank in [("archive", x), ("native", y)]:
            if int(i) not in bank:
                continue
            v = bank[int(i)]
            p, raw = evidence(net, v)
            modes, meta = probes(v, p, raw)
            row = trace[i][name]
            if meta["mask_span"] != row["mask_span"] or p != row["real"]["readers"]:
                raise ValueError("changed clock")
            events = {}
            for key, seq in modes.items():
                if seq is None:
                    continue
                r = row[key]
                c = r["span"][0] + 4
                if r["number"] or key == "real":
                    events[key] = align.read(seq, c, r["number"])
                else:
                    events[key] = {"adapted": "", "gated": "", "number": ""}
            r = row["real"]
            e = events["real"]
            events["duration"] = align.read(v, r["span"][0] + 4, r["number"], True)
            results[i][name] = events
            view[i][name] = {
                **e,
                **meta,
                "span": r["span"],
                **{k: events.get(k, {}).get("adapted", "") for k in MODES[1:]},
            }
            if r["number"]:
                checks.setdefault(i, {})[name] = audit(
                    align,
                    v,
                    net,
                    floor,
                    r,
                    {"amount": meta["mask_span"], "entity": e["ref_span"]},
                )
    swaps = {}
    for i, item in results.items():
        for j, other in results.items():
            if i == j:
                continue
            for route in sorted(set(item) & set(other)):
                p = item[route]["real"]
                q = other[route]["real"]
                if p["number"] and q["number"]:
                    swaps[f"{i}-{j}-{route}"] = {
                        "quantity": align.editor.render(q["number"], p),
                        "referent": align.editor.render(
                            p["number"], {**p, "ref": q["ref"]}
                        ),
                        "context": align.editor.render(p["number"], q),
                    }
    files = {
        k: save(dest / (k + ".json"), v)
        for k, v in [
            ("view", view),
            ("events", results),
            ("checks", checks),
            ("swaps", swaps),
        ]
    }
    print(save(dest / "seal.json", {"fit": h, "files": files, "release": False}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("r25"))
    a = p.parse_args()
    run(a.root, a.out)
