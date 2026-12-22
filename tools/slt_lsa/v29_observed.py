"""Exploratory V29-C. Require visible bilateral evidence and a subsequent separate motif."""

from pathlib import Path

import numpy as np
from safetensors.numpy import load

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v25_train import write_arrays
from .v26_data import verify
from .v27_context import channels
from .v27b import combine
from .v28_sequence import distance
from .v29 import suite
from .v29_data import CAL, GREET, STUDY, TEST, UNSEEN, data, held_frames, inspect
from .v29_model import agree, describe, win
from .v29_motion import encode, restore_b

FIT_B = "49bf221cd132cd050e7e53612d8e02960254f7193f63630161ee30a919d7a0b7"
OPEN_B = "5a95fcb0364f60a4d0aaba32e1e63e40a89df4e4bebe68a2cc5a7d5c934df40e"
S = {
    "ig1": (14, 30),
    "ig2": (12, 28),
    "lo0": (12, 28),
    "na0": (14, 30),
    "na3": (26, 42),
    "na7": (8, 24),
    "ti0": (32, 48),
    "ti1": (10, 26),
}


class Viewed:
    def __init__(self, x):
        self.hands = [channels(x, k) for k in (0, 1)]

    def __len__(self):
        return len(self.hands[0][0])


def bilateral(x, a):
    q = a[:, :1] + np.linspace(0, 1, 9) * (a[:, 1:] - a[:, :1] - 1)
    masks = np.column_stack([hand[2] for hand in x.hands])
    obs = masks[np.rint(q).astype(int)].mean(1).min(1)
    z, _ = describe(x, a, both=True)
    return z, obs


def prefix(x, templates):
    a = win(min(len(x), 45), [6, 7, 8, 9, 10])
    z, ok = bilateral(x, a)
    sim = np.exp(-0.65 * distance(z, templates))
    s = np.sort(sim, axis=1)[:, -4:].mean(1)
    s[ok < 0.55] = 0
    t = s.argmax()
    return float(s[t]), a[t].tolist(), float(ok[t])


def decide(params, meta, x):
    if not hasattr(x, "hands"):
        x = Viewed(x)
    gate, w, obs = prefix(x, params["welcome"])
    spans = win(len(x), meta["lengths"])
    z, vis = encode(x, spans)
    r = (z @ params["templates"].T).reshape(len(z), len(meta["labels"]), 2)
    r[(vis < 0.7) | (spans[:, 0] < w[1])] = 0.0
    v = r.max((0, 2)).clip(0)
    a, b = np.argsort(-v, kind="stable")[:2]
    t = int(r[:, a].max(1).argmax())
    label = meta["labels"][a] if v[a] > v[b] else ""
    trial = combine(meta["stem"], label) if label else ""
    said = (
        trial
        if gate > meta["welcome_min"]
        and v[a] > meta["threshold"]
        and v[a] - v[b] > meta["margin"]
        else ""
    )
    return {
        "gate": gate,
        "welcome": w,
        "bilateral": obs,
        "scores": v.tolist(),
        "gap": float(v[a] - v[b]),
        "peak": float(v[a]),
        "label": label,
        "span": spans[t].tolist(),
        "reference": list(meta["ref"][meta["labels"][a]][1:]),
        "visible": float(vis[t]),
        "evidence": float(v[a]),
        "candidate": trial,
        "said": said,
    }


def fit(root):
    inspect(root)
    read(root / "r29/open_b.json", OPEN_B)
    bank = data(root, GREET + CAL)
    verify(set(S) == set(GREET))
    refs = []
    for k, (a, b) in S.items():
        for i, x in enumerate(bank[k]):
            z, o = bilateral(
                Viewed(x[:75]), np.array([[(a + 1 - i) // 2, (b + 1 - i) // 2]])
            )
            if o[0] >= 0.55:
                refs.append(z[0])
    templates = np.stack(refs)
    neg = [
        prefix(Viewed(b[0][a : a + 75]), templates)[0]
        for b in bank.values()
        for a in (130, 250, 410, 560, 750, 900, 1000)
    ]
    out = {}
    sources = dict(restore_b(root, FIT_B))
    for key, previous in [("C", "B"), ("history", "hist"), ("all", "extended")]:
        params, m = sources[previous]
        params["welcome"] = templates
        m["welcome_min"] = float(np.quantile(neg, 0.90))
        m["threshold"] = 0.04 + max(
            decide(params, m, x[:75])["peak"] for k in CAL for x in bank[k]
        )
        m["weights"] = write_arrays(root / f"r29/{key}.safetensors", params)
        out[key] = m
    return save(
        root / "r29/fit_c.json",
        {"models": out, "code": digest(Path(__file__)), "after": OPEN_B, "cal": neg},
    )


def restore_c(root, stamp):
    fit = read(root / "r29/fit_c.json", stamp)
    verify(fit["after"] == OPEN_B and fit["code"] == digest(Path(__file__)))
    for name, meta in fit["models"].items():
        path = root / f"r29/{name}.safetensors"
        verify(digest(path) == meta["weights"])
        yield name, (load(path.read_bytes()), meta)


def translate(model, pair):
    verify(
        len(pair) == 2
        and all(x.shape == (75, 505) and np.isfinite(x).all() for x in pair)
    )
    return agree([decide(*model, x) for x in pair])


def predict(root, stamp):
    pred = {}
    for name, model in restore_c(root, stamp):
        keys = STUDY if name == "history" else TEST
        tests = suite(data(root, keys + UNSEEN), keys, held_frames(root))

        def call(pair, model=model):
            return [decide(*model, x) for x in pair]

        pred[name] = {k: call(pair) for k, pair in tests.items()}
        verify(all(call(pair) == pred[name][k] for k, pair in reversed(tests.items())))
        if name == "all":
            pred[name].update(
                {
                    k + "_first": call([x[:75] for x in pair])
                    for k, pair in data(root, STUDY).items()
                }
            )
    return save(
        root / "r29/open_c.json", {"fit": stamp, "pred": pred, "reverse_order": True}
    )


if __name__ == "__main__":
    root = Path(".")
    stamp = fit(root)
    print(stamp, predict(root, stamp))
