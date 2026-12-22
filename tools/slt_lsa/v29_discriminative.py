"""V29-E. Research-only, abstaining four-name reader fitted after V29-D diagnosis."""

from pathlib import Path

import numpy as np
from safetensors.numpy import load
from sklearn.linear_model import LogisticRegression

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v25_train import write_arrays
from .v26_data import verify
from .v27b import combine
from .v29 import suite
from .v29_check import FIT_D
from .v29_data import CAL, GREET, STUDY, TEST, UNSEEN, data, held_frames, inspect
from .v29_model import agree, win
from .v29_motion import encode
from .v29_observed import S, Viewed, bilateral
from .v29_probe import intervene
from .v29_tail import restore_d

OPEN_D = "9fbe21396b69ae33e8808e99e13ea5f85c792cb2e4df17788e9df00413dd3fbd"
SCAN_D = "098ec9770e9abd0b1101486bda6866dc60560cc96c7430a49e3394169cfd33c1"


def learn(bank):
    pos = []
    neg = []
    for k, p in bank.items():
        for i, x in enumerate(p):
            if k in S:
                a, b = S[k]
                ranges = np.array(
                    [
                        [(a + 1 - i) // 2 + j, (b + 1 - i) // 2 + h]
                        for j in (-1, 0, 1)
                        for h in (-2, -1, 0, 1)
                    ]
                )
                v, o = bilateral(Viewed(x[:75]), ranges)
                pos.extend(v[o >= 0.55])
                z, _ = bilateral(Viewed(x[:75][::-1]), 75 - ranges[:, ::-1])
                neg.extend(z[o >= 0.55])
            if i == 0:
                u = win(len(x) - 75, [6, 8, 10], 11) + 75
                v, o = bilateral(Viewed(x), u)
                neg.extend(v[o >= 0.55])
    reg = LogisticRegression(
        C=20, random_state=2901, class_weight="balanced", max_iter=500
    )
    clf = reg.fit(np.vstack((pos, neg)), [1] * len(pos) + [0] * len(neg))
    return clf.coef_[0], clf.intercept_, [len(pos), len(neg)]


def prefix2(x, U, b):
    a = win(min(len(x), 45), [6, 7, 8, 9, 10])
    z, ok = bilateral(x, a)
    s = z @ U + b
    s[ok < 0.55] = -100
    return float(s.max()), a[s.argmax()].tolist(), float(ok[s.argmax()])


def fit(root):
    inspect(root)
    read(root / "r29/open_d.json", OPEN_D)
    read(root / "r29/scan_D.json", SCAN_D)
    params, meta = restore_d(root, FIT_D)
    bank = data(root, GREET + CAL)
    w, b, n = learn(bank)
    bg = []
    t = params["templates"]
    for k, p in bank.items():
        for x in p:
            a = win(len(x), [9])
            z, ok = encode(Viewed(x), a)
            valid = (a[:, 0] >= 75) & (ok >= 0.7)
            for q, s, end in meta["ref"].values():
                if k == q:
                    valid &= (a[:, 0] * 2 > end + 50) | (a[:, 1] * 2 < s - 50)
            bg.append((z[valid] @ t.T).reshape(-1, len(meta["labels"]), 2).max(2))
    q = np.quantile(np.vstack(bg), 0.999, axis=0)
    consistency = (t[::2] * t[1::2]).sum(1)
    cutoff = q + np.maximum(0, consistency - q) / 3
    state = {"templates": t, "coef": w, "bias": b, "cutoff": cutoff}
    meta.update(
        {
            "weights": write_arrays(root / "r29/E.safetensors", state),
            "code": digest(Path(__file__)),
            "level": 0.999,
            "levels": cutoff.tolist(),
            "agreement": consistency.tolist(),
            "tail": q.tolist(),
            "after": OPEN_D,
            "welcome_min": float(np.log(9)),
            "greeting_examples": n,
            "margin": 0.0,
            "unique": True,
        }
    )
    return save(root / "r29/fit_e.json", meta)


def restore_e(root, stamp):
    meta = read(root / "r29/fit_e.json", stamp)
    path = root / "r29/E.safetensors"
    verify(meta["code"] == digest(Path(__file__)) and digest(path) == meta["weights"])
    return load(path.read_bytes()), meta


def decide(params, meta, x):
    if not hasattr(x, "hands"):
        x = Viewed(x)
    gate, w, obs = prefix2(x, params["coef"], params["bias"][0])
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
    said = trial if gate > meta["welcome_min"] and v[a] > 0 and v[b] <= 0 else ""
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


def infer(m, pair):
    verify(
        len(pair) == 2
        and all(
            len(x) >= 75 and x.shape[1:] == (505,) and np.isfinite(x[:75]).all()
            for x in pair
        )
    )
    return agree([decide(*m, x[:75]) for x in pair])


def predict(root, stamp):
    m = restore_e(root, stamp)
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
        root / "r29/open_e.json",
        {"fit": stamp, "pred": {"E": pred}, "reverse_order": True, "probes": effects},
    )


if __name__ == "__main__":
    print(fit(Path(".")))
