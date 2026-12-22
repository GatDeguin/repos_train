"""Post-opening diagnostic. Motion alone selects the name. All support edits are exposed."""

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
from .v28_sequence import distance, sample
from .v29 import restore, suite
from .v29_data import CAL, GREET, STUDY, TEST, UNSEEN, data, held_frames, inspect
from .v29_model import greet_bank, win

FIT = "90692938aa5f3bd3dad492d4253ebd52ddec4fd3cc369613f0402d2cb0e5a673"
OPEN = "800f1c32341f701757f3e3926b921ebab8cd4156f93071f9a0da21eb9149a472"
SHORT = {"laguna negra": ("ti0", 2706, 2716), "bahía lapataia": ("ti1", 3136, 3154)}
EXTRA = {"pampa linda": ("na3", 2612, 2630), "el cerro tronador": ("na3", 274, 292)}


def encode(x, spans):
    p, f, ok = x.hands[1] if hasattr(x, "hands") else channels(x, 1)
    q = spans[:, :1] + np.linspace(0, 1, 9) * (spans[:, 1:] - spans[:, :1] - 1)
    vec = []
    for r, floor in [(p, 0.4), (f, 1.6)]:
        y = sample(r, q)
        d = (y - y.mean(1, keepdims=True)).reshape(len(y), -1)
        vec.append(d / np.linalg.norm(d, axis=1, keepdims=True).clip(floor))
    return np.hstack(vec) / np.sqrt(2), ok[np.rint(q).astype(int)].mean(1)


def prefix(params, x):
    a, v = greet_bank(x)
    sim = np.exp(-0.65 * distance(v, params["welcome"])).mean(1)
    j = sim.argmax()
    return float(sim[j]), a[j].tolist()


def rank(params, meta, x):
    gate, w = prefix(params, x)
    spans = win(len(x), meta["lengths"])
    z, vis = encode(x, spans)
    r = (z @ params["templates"].T).reshape(len(z), len(meta["labels"]), 2)
    r[(vis < 0.7) | (spans[:, 0] < w[1] - 3)] = 0.0
    v = r.max((0, 2)).clip(0)
    a, b = np.argsort(-v, kind="stable")[:2]
    t = int(r[:, a].max(1).argmax())
    return {
        "gate": gate,
        "welcome": w,
        "scores": v.tolist(),
        "gap": float(v[a] - v[b]),
        "peak": float(v[a]),
        "label": meta["labels"][a] if v[a] > v[b] else "",
        "span": spans[t].tolist(),
        "reference": list(meta["ref"][meta["labels"][a]][1:]),
        "visible": float(vis[t]),
    }


def decide(params, meta, x):
    p = rank(params, meta, x)
    p["candidate"] = combine(meta["stem"], p["label"]) if p["label"] else ""
    p["evidence"] = p["peak"]
    p["said"] = (
        p["candidate"]
        if p["gate"] > meta["welcome_min"]
        and p["peak"] > meta["threshold"]
        and p["gap"] > meta["margin"]
        else ""
    )
    return p


def train(bank, spec, shared, lengths):
    templates = []
    for k, a, b in spec.values():
        for i, x in enumerate(bank[k]):
            u = (a + 1 - i) // 2
            v = (b + 1 - i) // 2
            q, ok = encode(x, np.array([[u, v]]))
            verify(ok[0] >= 0.55)
            templates.append(q[0])
    params = {"templates": np.stack(templates), "welcome": shared[0]["welcome"]}
    meta = {
        "labels": list(spec),
        "ref": spec,
        "lengths": lengths,
        "stem": shared[1]["stem"],
        "welcome_min": 0.56,
        "margin": 0.04,
    }
    neg = [rank(params, meta, x[:75])["peak"] for k in CAL for x in bank[k]]
    meta["threshold"] = max(neg) + 0.04
    return params, meta


def fit(root):
    inspect(root)
    read(root / "r29/open.json", OPEN)
    bank = data(root, GREET + CAL)
    shared = dict(restore(root, FIT))["A"]
    out = {}
    for key, spec, ls in [
        ("B", SHORT, [9]),
        ("flex", SHORT, [9, 10, 11]),
        ("extended", SHORT | EXTRA, [9]),
        ("hist", EXTRA, [9]),
        (
            "longer",
            {
                "laguna negra": ("ti0", 2698, 2716),
                "bahía lapataia": SHORT["bahía lapataia"],
            },
            [9],
        ),
    ]:
        params, m = train(bank, spec, shared, ls)
        m["weights"] = write_arrays(root / f"r29/{key}.safetensors", params)
        out[key] = m
    return save(
        root / "r29/fit_b.json",
        {"models": out, "code": digest(Path(__file__)), "after": OPEN},
    )


def restore_b(root, stamp):
    fit = read(root / "r29/fit_b.json", stamp)
    verify(fit["after"] == OPEN and fit["code"] == digest(Path(__file__)))
    for name, meta in fit["models"].items():
        path = root / f"r29/{name}.safetensors"
        verify(digest(path) == meta["weights"])
        yield name, (load(path.read_bytes()), meta)


def predict(root, stamp):
    pred = {}
    for name, model in restore_b(root, stamp):
        keys = STUDY if name == "hist" else TEST
        bank = data(root, keys + UNSEEN)
        tests = suite(bank, keys, held_frames(root))

        def call(pair, model=model):
            return [decide(*model, x) for x in pair]

        pred[name] = {k: call(pair) for k, pair in tests.items()}
        verify(all(call(pair) == pred[name][k] for k, pair in reversed(tests.items())))
        if name == "extended":
            pred[name].update(
                {
                    k + "_first": call([x[:75] for x in pair])
                    for k, pair in data(root, STUDY).items()
                }
            )
    return save(
        root / "r29/open_b.json", {"fit": stamp, "pred": pred, "reverse_order": True}
    )


if __name__ == "__main__":
    root = Path(".")
    stamp = fit(root)
    print(stamp, predict(root, stamp))
