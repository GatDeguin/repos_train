"""V30 training split and time-preserving pose normalization. No external labels."""

import hashlib
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from .transfer import digest
from .v16_model import geometry
from .v21_data import save
from .v22_features import arms
from .v24 import DECODER
from .v24_motion import block
from .v25_train import data, intake, labels, pose, read, separated
from .v26_data import verify
from .v28_data import streams
from .v29_data import CAL, GREET, STUDY, TEST, UNSEEN, inspect

DEV = TEST + STUDY
TRAIN = GREET + CAL + UNSEEN
L = 48


def tokens(t):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", t).lower())


def legacy(root):
    t, z, _, rows, _, _, test, _, _ = intake(root)
    old, _ = data(root)
    spec = read(root / "r24/spanish/fit.json", DECODER)
    corpus = [old[i] for i in spec["train"]]
    extra = [str(i) for i in t["extra"]]
    extended = corpus + [t["rows"][i] for i in extra]
    separated(extended, [rows[i] for i in test])
    ys = labels(root, corpus) + [t["texts"][i] for i in extra]
    verify(len(ys) == 494)
    repeats = Counter(tuple(tokens(y)) for y in ys)
    X = [pose(root, r) for r in corpus] + [z[i] for i in extra]
    for r, x, y in zip(extended, X, ys, strict=True):
        if r.get("risk_dup19") or repeats[tuple(tokens(y))] > 1 or not tokens(y):
            continue
        yield r["key"], [x], y, r["video"]


def historical(root):
    import json

    _, sources = inspect(root)
    verify(set(TRAIN).isdisjoint(DEV) and len(set(TRAIN)) == 21)
    for k in TRAIN:
        v = streams(root, k)
        cues = json.loads((root / f"labels30/train/{k}.json").read_bytes())
        for i, (a, b, t) in enumerate(cues):
            if len(tokens(t)) < 2 or b - a < 21:
                continue
            # Fixed allowance after a subtitle onset. The original boundary is retained for audit.
            u = [
                x[max(0, (a - j) // 2) : min(len(x), (b + 10 - j) // 2)]
                for j, x in enumerate(v)
            ]
            if min(map(len, u)) < 10:
                continue
            yield f"{k}/{i}", u, t, sources[k]["source"]


def features(x):
    verify(x.ndim == 2 and x.shape[1] == 505 and np.isfinite(x).all() and len(x) > 1)
    hand = block(x)
    shape = np.where(hand[:, :, 44:] != 0, hand[:, :, :44], np.nan)
    masks = x[:, 404:].astype("f")
    q = np.column_stack(
        [
            masks[:, s].mean(1)
            for s in (slice(0, 17), slice(17, 38), slice(38, 59), slice(59, 101))
        ]
    )
    a = np.column_stack((arms(x), geometry(x).numpy(), shape.reshape(len(x), -1), q))
    y = np.linspace(0, len(a) - 1, L)
    j = y.astype(int)
    r = (y - j)[:, None]
    b = a[j]
    c = a[np.ceil(y).astype(int)]
    z = (1 - r) * b + r * c
    d = z[1:] - z[:-1]
    return (
        np.column_stack((z, np.vstack([np.zeros_like(d[:1]), d])))
        .clip(-6, 6)
        .astype("f")
    )


def build(root):
    import torch

    torch.set_num_threads(1)
    hist = list(historical(root))
    old = list(legacy(root))
    rows = old + hist
    provenance = {r[0]: r[3] for r in rows}
    verify(len(provenance) == len(rows) and len(old) >= 480)
    examples = []
    texts = []
    for key, pair, t, h in rows:
        a = features(pair[0])
        b = features(pair[-1]) if len(pair) == 2 else a
        examples.append([a, b])
        texts.append(" ".join(tokens(t)))
    x = np.array(examples, dtype="f")
    mu = np.nanmean(x, axis=(0, 1, 2))
    sd = np.nanstd(x, axis=(0, 1, 2)).clip(0.035)
    stats = np.stack([mu, sd])
    verify(np.isfinite(stats).all())
    out = root / "r30"
    out.mkdir(exist_ok=True)
    train = {
        "history": len(old),
        "apn": len(hist),
        "sources": provenance,
        "tokens": sum(len(s.split()) for s in texts),
        "texts": texts,
        "xx": hashlib.sha256(x.tobytes()).hexdigest(),
        "inputs": {k: digest(root / f"labels30/train/{k}.json") for k in TRAIN},
    }
    stamp = save(out / "train.json", train)
    return x, stats, texts, stamp


if __name__ == "__main__":
    x, s, t, h = build(Path("."))
    print(x.shape, h, flush=True)
