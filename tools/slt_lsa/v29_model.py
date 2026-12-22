"""Weakly supervised phrase detector and localized time-normalized visual lexicon."""

import numpy as np
from sklearn.linear_model import LogisticRegression

from .v26_data import verify
from .v27_context import channels
from .v27b import combine
from .v28_sequence import distance, sample
from .v29_data import CAL, GREET

KINDS = {
    "joint": (0.16, 0.29, 0.25, 0.30),
    "change": (0.0, 0.5, 0.0, 0.5),
    "posture": (0.3, 0.0, 0.7, 0.0),
    "mask": (0.0, 0.0, 0.0, 0.0),
}


def win(n, widths, step=1):
    p = np.array([(a, a + w) for w in widths for a in range(0, n - w + 1, step)], int)
    verify(p.ndim == 2)
    return p


def describe(x, addr, kind="joint", both=False):
    q = addr[:, :1] + np.linspace(0, 1, 9) * (addr[:, 1:] - addr[:, :1] - 1)
    feats = []
    mask = []
    for side in (1, 0) if both or kind == "mask" else (1,):
        p, f, ok = x.hands[side] if hasattr(x, "hands") else channels(x, side)
        mask.append(ok[np.rint(q).astype(int)].mean(1))
        if kind == "mask":
            feats.append(ok[np.rint(q).astype(int)] * 0.4)
            continue
        for j, r in enumerate((p, f)):
            u = sample(r, q)
            av = u.mean(1)
            for k, y in enumerate((av, (u - av[:, None, :]).reshape(len(av), -1))):
                idx = j * 2 + k
                scale = (0.50, 0.72, 2.6, 3.95)[idx]
                weight = KINDS[kind][idx]
                if weight > 0:
                    feats.append(y * (weight**0.5 / scale) * (0.67 if side == 0 else 1))
    return np.hstack(feats).astype("f"), mask[0] if kind != "mask" else np.ones(len(q))


def greet_bank(x):
    addr = win(min(len(x), 45), (10, 14, 19, 24))
    desc, _ = describe(x, addr, both=True)
    return addr, desc


def train_verb(bank):
    # Each guide is a bag. Select a local motif from each, sensitive to matched internal negatives.
    bags = [greet_bank(bank[k][0][:75])[1] for k in GREET]
    neg = [
        greet_bank(b[0][j : j + 75])[1][::5]
        for b in bank.values()
        for j in (180, 550, 800)
    ]
    background = np.concatenate(neg)
    patterns = []
    for i, u in enumerate(bags):
        others = np.array([distance(u, v).min(1) for j, v in enumerate(bags) if i != j])
        risk = np.quantile(distance(u, background), 0.008, axis=1)
        criterion = np.median(others, axis=0) / (risk + 0.01)
        patterns.append(u[criterion.argmin()])
    ref = np.stack(patterns)

    def score(x):
        z = greet_bank(x)[1]
        return np.exp(-0.65 * distance(z, ref).min(0))

    pos = []
    neg = []
    for k in GREET:
        for x in bank[k]:
            pos.append(score(x[:75]))
            neg.extend(score(x[a : a + 75]) for a in (150, 320, 500, 740, 990))
            neg.append(score(x[:75][::-1]))
    pos = np.array(pos)
    neg = np.array(neg)
    clf = LogisticRegression(C=8, random_state=2901, class_weight="balanced").fit(
        np.vstack((pos, neg)), [1] * len(pos) + [0] * len(neg)
    )
    return {"welcome": ref, "coef": clf.coef_[0], "bias": clf.intercept_}


def verb(params, x):
    a, z = greet_bank(x)
    sim = np.exp(-0.65 * distance(z, params["welcome"]))
    gate = float(sim.max(0) @ params["coef"] + params["bias"][0])
    return gate, a[sim.mean(1).argmax()].tolist()


def reference(pair, a, b, kind):
    desc = []
    add = []
    for i, x in enumerate(pair):
        u = x[(a + 1 - i) // 2 : (b + 1 - i) // 2]
        spans = win(len(u), [n for n in (9, 13, 17, 21, 26) if n <= len(u)], 2)
        z, ok = describe(u, spans, kind)
        valid = ok >= 0.55
        if not valid.any():
            valid = ok == ok.max()
        desc.append(z[valid])
        add.append(((a + 1 - i) // 2) * 2 + i + spans[valid] * 2)
    return np.vstack(desc), np.vstack(add)


def name_bank(bank, spec, kind):
    bg = []
    for k in GREET:
        x = bank[k][0]
        spans = win(850, [12, 18, 24], 10)
        f, sk = describe(x[120:970], spans, kind)
        bg.append(f[sk >= 0.55])
    bg = np.concatenate(bg)
    params = {}
    for j, (key, a, b) in enumerate(spec.values()):
        ref, addr = reference(bank[key], a, b, kind)
        matrix = distance(ref, bg)
        scale = np.quantile(matrix, 0.01, axis=1)
        scale = np.maximum(scale, 0.20 * np.median(scale) + 0.001)
        params[f"r{j}"] = ref
        params[f"s{j}"] = scale
        params[f"a{j}"] = addr
    return params


def response(params, x, n, kind, after):
    addr = win(len(x), (9, 12, 15, 18, 21, 25, 29))
    q, ok = describe(x, addr, kind)
    scores = []
    supports = []
    for j in range(n):
        ref = params[f"r{j}"]
        r = params[f"a{j}"]
        lengths = (r[:, 1] - r[:, 0]) / 2
        ratio = (addr[:, 1] - addr[:, 0])[:, None] / lengths
        d = distance(q, ref) / params[f"s{j}"]
        cost = d + 0.23 * np.log(ratio) ** 2
        cost[(ratio < 0.5) | (ratio > 2)] = 100.0
        supports.append(cost.argmin(1))
        scores.append(np.exp(-cost.min(1) - 0.45 * (1 - ok)))
    s = np.stack(scores, axis=1)
    s[(ok < 0.55) | (addr.mean(1) < after)] = 0
    return addr, s, np.stack(supports, axis=1)


def rank(params, x, labels, kind):
    gate, vs = verb(params, x)
    addr, s, ix = response(params, x, len(labels), kind, vs[1] - 1)
    v = s.max(0)
    winners = np.argsort(-v, kind="stable")
    y, other = winners[:2]
    t = int(s[:, y].argmax())
    return {
        "gate": gate,
        "welcome": vs,
        "scores": v.tolist(),
        "gap": float(v[y] - v[other]),
        "peak": float(v[y]),
        "label": labels[y] if v[y] > v[other] else "",
        "span": addr[t].tolist(),
        "reference": params[f"a{y}"][ix[t, y]].tolist(),
    }


def build(bank, spec, stem, kind, verb_params):
    labels = list(spec)
    state = name_bank(bank, spec, kind) | verb_params
    negatives = []
    for key in CAL:
        for x in bank[key]:
            negatives.append(rank(state, x[:75], labels, kind))
    # The joint evidence must exceed nontarget openings even when the prefix is present.
    threshold = max(p["peak"] + 0.75 * p["gap"] for p in negatives)
    return state, {
        "labels": labels,
        "stem": stem,
        "kind": kind,
        "threshold": threshold,
        "ref": spec,
    }


def decide(state, meta, x):
    p = rank(state, x, meta["labels"], meta["kind"])
    p["evidence"] = p["peak"] + 0.75 * p["gap"]
    p["candidate"] = combine(meta["stem"], p["label"]) if p["label"] else ""
    p["said"] = (
        p["candidate"] if p["gate"] > 0 and p["evidence"] > meta["threshold"] else ""
    )
    return p


def agree(pair, field="said"):
    a, b = [p[field] for p in pair]
    return a if a == b else ""
