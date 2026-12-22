"""V29-D. Four names, calibrated on the upper tail of each motif in training guides."""

from pathlib import Path

import numpy as np
from safetensors.numpy import load

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v25_train import write_arrays
from .v26_data import verify
from .v27b import combine
from .v29 import suite
from .v29_data import CAL, GREET, STUDY, TEST, UNSEEN, data, held_frames, inspect
from .v29_model import agree, win
from .v29_motion import encode
from .v29_observed import Viewed, prefix, restore_c
from .v29_probe import FIT_C, OPEN_C, intervene

LEVEL = 0.9995
PARENT = "c334670b0247f76a45b2bf7f340275b301a41a75df1c15dd8ccb746a9f6e8b1f"


def fit(root):
    inspect(root)
    read(root / "r29/open_c.json", OPEN_C)
    read(root / "r29/probes.json", PARENT)
    params, meta = dict(restore_c(root, FIT_C))["all"]
    bank = data(root, GREET + CAL)
    background = []
    for k, pair in bank.items():
        for x in pair:
            a = win(len(x), [9])
            z, ok = encode(Viewed(x), a)
            r = (
                (z @ params["templates"].T)
                .reshape(len(z), len(meta["labels"]), 2)
                .max(2)
            )
            valid = (a[:, 0] >= 75) & (ok >= 0.7)
            for q, s, t in meta["ref"].values():
                if k == q:
                    valid &= (a[:, 0] * 2 > t + 50) | (a[:, 1] * 2 < s - 50)
            background.append(r[valid])
    bg = np.vstack(background)
    params["cutoff"] = np.quantile(bg, LEVEL, axis=0)
    meta.update(
        {
            "level": LEVEL,
            "threshold": 0.0,
            "margin": 0.01,
            "n_background": len(bg),
            "after": PARENT,
            "code": digest(Path(__file__)),
            "levels": params["cutoff"].tolist(),
        }
    )
    meta["weights"] = write_arrays(root / "r29/D.safetensors", params)
    return save(root / "r29/fit_d.json", meta)


def restore_d(root, stamp):
    m = read(root / "r29/fit_d.json", stamp)
    p = root / "r29/D.safetensors"
    verify(m["code"] == digest(Path(__file__)) and digest(p) == m["weights"])
    return load(p.read_bytes()), m


def decide(params, meta, x):
    if not hasattr(x, "hands"):
        x = Viewed(x)
    gate, w, obs = prefix(x, params["welcome"])
    spans = win(len(x), meta["lengths"])
    z, vis = encode(x, spans)
    r = (z @ params["templates"].T).reshape(len(z), len(meta["labels"]), 2)
    r[(vis < 0.7) | (spans[:, 0] < w[1])] = 0.0
    peaks = r.max((0, 2)).clip(0)
    v = peaks - params["cutoff"]
    a, b = np.argsort(-v, kind="stable")[:2]
    t = int(r[:, a].max(1).argmax())
    label = meta["labels"][a] if v[a] > v[b] and peaks[a] > 0 else ""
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
        "raw": peaks.tolist(),
        "gap": float(v[a] - v[b]),
        "peak": float(peaks[a]),
        "label": label,
        "span": spans[t].tolist(),
        "reference": list(meta["ref"][meta["labels"][a]][1:]),
        "visible": float(vis[t]),
        "evidence": float(v[a]),
        "candidate": trial,
        "said": said,
    }


def predict(root, stamp):
    m = restore_d(root, stamp)
    keys = TEST + STUDY
    bank = data(root, keys + UNSEEN)
    tests = suite(bank, keys, held_frames(root))

    def call(pair):
        return [decide(*m, x) for x in pair]

    pred = {k: call(pair) for k, pair in tests.items()}
    verify(all(call(pair) == pred[k] for k, pair in reversed(tests.items())))
    effects = {
        k: w
        for pair in (TEST, STUDY)
        for k, w in intervene(pair, bank, pred, decide, m).items()
    }
    return save(
        root / "r29/open_d.json",
        {"fit": stamp, "pred": {"D": pred}, "reverse_order": True, "probes": effects},
    )


def infer(m, pair):
    verify(
        len(pair) == 2
        and all(
            len(x) >= 75 and x.shape[1:] == (505,) and np.isfinite(x[:75]).all()
            for x in pair
        )
    )
    return agree([decide(*m, x[:75]) for x in pair])


if __name__ == "__main__":
    root = Path(".")
    stamp = fit(root)
    print(stamp, flush=True)
