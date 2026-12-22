"""Single-clip kernel regression of relative Spanish token emissions.

All templates in the visual representation are unlabeled joint measurements.
The decoder only scores token IDs and transitions, never candidate sentences.
"""

import itertools
import json
from functools import lru_cache

import numpy as np
from scipy.special import softmax

from .v11_surface import SIGNED
from .v17_features import smooth, track

BINS = 12
# global precision, local precision, prior correction, strength of bigram transitions
RECIPES = {
    "joint": (13, 4, 0.29, 0.65),
    "direction": (11, 8, 0.32, 0.55),
    "lexical": (8, 3, 0.17, 0.34),
    "focus": (21, 6, 0.37, 0.73),
    "posture": (14, 0, 0.29, 0.65),
    "masks": (13, 0, 0.29, 0.65),
    "duration": (0, 0, 0.29, 0.65),
    "energy": (0, 0, 0.29, 0.65),
    "unsigned": (13, 0, 0.29, 0.65),
}


def normalized(x):
    return x / np.maximum(1e-7, np.linalg.norm(x, axis=-1, keepdims=True))


def describe(x):
    if (
        x.dtype != np.float16
        or x.ndim != 2
        or x.shape[1] not in (505, 508)
        or len(x) < 24
        or not np.isfinite(x).all()
    ):
        raise ValueError("one compact 16 Hz track required")
    return _features(np.ascontiguousarray(x[:, :505]).tobytes())


@lru_cache(maxsize=2100)
def _features(payload):
    x = np.frombuffer(payload, dtype=np.float16).reshape(-1, 505)
    n = len(x)
    a = track(x)
    ids = [0, 7, 8, 9, 10, 11, 12]
    pos = x[:, :202].astype(float).reshape(n, 101, 2)[:, ids]
    mask = x[:, 404:505].astype(bool)
    pos = np.where(mask[:, ids, None], pos, np.nan)
    axis = pos[:, 1] - pos[:, 2]
    norm = (axis**2).sum(1)
    d = pos[:, [0, 3, 4, 5, 6]] - pos[:, 1:3].mean(1, keepdims=True)
    den = np.where(norm > 0.01, norm, np.nan)[:, None, None]
    p = (
        np.stack(
            [
                (d * axis[:, None]).sum(2),
                d[:, :, 1] * axis[:, 0:1] - d[:, :, 0] * axis[:, 1:2],
            ],
            axis=2,
        )
        / den
    )
    arm = np.column_stack([p, p[:, 3:] - p[:, 1:3], p[:, 3:4] - p[:, 4:5]]).reshape(
        n, -1
    )
    z = smooth(np.column_stack([arm, a]))
    # Compute short directional displacements only within observed runs.
    delta = z[3:] - z[:-3]
    good = np.isfinite(z[1:-2]) & np.isfinite(z[2:-1])
    delta = np.where(good, delta, np.nan)

    def reduce(y, weights):
        valid = np.isfinite(y)
        return (weights @ np.where(valid, y, 0.0)) / (weights @ valid).clip(1.0e-6)

    t = (np.arange(BINS) + 0.5) / BINS
    weights = np.exp(
        -0.5 * ((t[:, None] - (np.arange(n) + 0.5) / n) * BINS / 0.72) ** 2
    )
    w = (weights[:, 3:] + weights[:, :-3]) / 2
    level = reduce(z, weights)
    velocity = reduce(delta, w)
    speed = reduce(abs(delta), w)
    each = np.ones((1, n))
    mu = reduce(z, each)
    sd = np.sqrt(reduce((z - mu) ** 2, each))
    whole = np.column_stack([mu, sd])
    cov = np.array(
        [mask[:, lo:hi].mean() for lo, hi in [(0, 17), (17, 38), (38, 59), (59, 101)]]
    )
    # Order-free control uses raw measurements, without smoothing.
    raw = np.column_stack([arm, a])
    u = reduce(raw, each)
    unordered = np.hstack([u, np.sqrt(reduce((raw - u) ** 2, each))])
    e = reduce(abs(delta[:, :10]), np.ones((1, n - 3)))
    return {
        "level": level,
        "velocity": velocity,
        "speed": speed,
        "mean": whole,
        "posture": unordered,
        "masks": cov[None],
        "energy": e,
        "unsigned": np.hstack([unordered, reduce(abs(delta), np.ones((1, n - 3)))]),
    }


def encode(xs, recipe, stats, fit):
    frames = [describe(x) for x in xs]

    def project(name):
        A = np.stack([r[name] for r in frames])
        if fit:
            stats[name + "_mu"] = A.mean((0, 1))
            stats[name + "_scale"] = A.std((0, 1)).clip(1e-4)
        A = ((A - stats[name + "_mu"]) / stats[name + "_scale"]).clip(-4, 4)
        if name in ("level", "velocity", "speed", "mean", "posture", "unsigned"):
            parts = A.reshape(*A.shape[:-1], -1, 88)
            sub = []
            for lo, hi, weight in [(0, 16, 0.50), (16, 30, 0.16), (30, 88, 0.34)]:
                sub.append(
                    np.sqrt(weight)
                    * normalized(parts[..., lo:hi].reshape(*A.shape[:-1], -1))
                )
            A = np.concatenate(sub, axis=-1)
        return normalized(A)

    if recipe == "duration":
        return np.zeros((len(xs), 1, 1)), np.zeros((len(xs), 1))
    if recipe in {"posture", "masks", "energy", "unsigned"}:
        A = project(recipe)
        return A, A[:, 0]
    w = (0.55, 0.20, 0.25) if recipe != "direction" else (0.28, 0.10, 0.62)
    L = np.concatenate(
        [
            np.sqrt(v) * project(name)
            for v, name in zip(w, ["level", "speed", "velocity"], strict=True)
        ],
        axis=2,
    )
    p = 0.18 if recipe == "direction" else 0.4
    G = np.column_stack(
        [
            np.sqrt(1 - p) * normalized(L.reshape(len(xs), -1)),
            np.sqrt(p) * project("mean")[:, 0],
        ]
    )
    return L, G


def fit(xs, texts, recipe, path):
    if recipe not in RECIPES or len(xs) != len(texts) or len(xs) < 2:
        raise ValueError("invalid fit")
    tokens = [SIGNED.findall(t.lower()) for t in texts]
    vocab = sorted({w for s in tokens for w in s})
    if not all(tokens):
        raise ValueError("empty target")
    ids = {w: i for i, w in enumerate(vocab)}
    length = np.array([len(t) for t in tokens])
    dt = np.log([len(x) for x in xs])
    d = {}
    local, global_ = encode(xs, recipe, d, True)
    # Ridge regression for output length, with a log-duration covariate.
    D = np.column_stack([np.ones(len(xs)), dt - dt.mean(), global_])
    cost = np.full(D.shape[1], 0.75)
    cost[0] = cost[1] = 0.015
    if recipe in ("energy", "posture", "masks", "unsigned"):
        D[:, 1] = 0
    B = D.T / cost[:, None]
    coef = B @ np.linalg.solve(D @ B + np.eye(len(xs)), np.log(length))
    # Sparse relative-time token targets plus aggregate directed bigrams.
    tallies = np.zeros(len(vocab))
    source = []
    transitions = []
    for i, s in enumerate(tokens):
        seq = [ids[w] for w in s]
        for j, w in enumerate(seq):
            tallies[w] += 1
            source.append((i, w, (j + 0.5) / len(seq)))
        transitions.extend(itertools.pairwise(seq))
    bi, cnt = np.unique(
        np.array(transitions, dtype=int).reshape(-1, 2), axis=0, return_counts=True
    )
    d.update(
        local=local.astype("f"),
        global_=global_.astype("f"),
        coef=coef,
        dt=dt,
        length=length,
        tallies=tallies,
        src=np.array(source),
        bi=bi,
        cnt=cnt,
    )
    path.mkdir(exist_ok=True, parents=True)
    (path / "settings.json").write_text(
        json.dumps({"recipe": recipe, "vocab": vocab}, ensure_ascii=False),
        encoding="utf-8",
    )
    np.savez_compressed(path / "kernel.npz", **d)


class Decoder:
    def __init__(self, path):
        conf = json.loads((path / "settings.json").read_bytes())
        self.name = conf["recipe"]
        self.vocab = conf["vocab"]
        with np.load(path / "kernel.npz", allow_pickle=False) as f:
            self.d = {k: f[k] for k in f.files}
        d = self.d
        self.prior = d["tallies"] / d["tallies"].sum()
        self.length = d["length"]
        self.row = d["src"][:, 0].astype(int)
        self.word = d["src"][:, 1].astype(int)
        self.t = d["src"][:, 2]
        self.transition = np.zeros((len(self.vocab),) * 2, dtype="f")
        a, b = d["bi"].T
        self.transition[a, b] = np.log1p(
            d["cnt"] / np.sqrt(d["tallies"][a] * d["tallies"][b]) * 10.0
        )

    def decode(self, g, l, dt):
        d = self.d
        kg, kl, correction, lm = RECIPES[self.name]
        using_time = self.name not in ("posture", "masks", "energy", "unsigned")
        clock = dt - d["dt"].mean() if using_time else 0.0
        size = np.exp(float(np.r_[1, clock, g] @ d["coef"]))
        logits = kg * (d["global_"] @ g)
        if using_time:
            logits -= np.minimum(5, ((dt - d["dt"]) / 0.55) ** 2)
        if self.name == "energy":
            logits -= 10 * ((d["global_"] - g) ** 2).sum(1)
        mass = softmax(logits)
        blend = 0.16 + 0.76 * mass.max()
        N = int(
            np.clip(
                np.rint((1 - blend) * size + blend * (mass @ self.length)),
                1,
                self.length.max(),
            )
        )
        phases = (np.arange(N) + 0.5) / N
        idx = np.minimum((phases * len(l)).astype(int), len(l) - 1)
        affinity = np.einsum("ts,ats->ta", l, d["local"], optimize=False)
        prob = softmax(logits[None] + kl * affinity, axis=1)
        sm = 0.62 / self.length[self.row] + 0.18 / N
        scores = []
        for phase, k in zip(phases, idx, strict=True):
            q = prob[k, self.row] * np.exp(-0.5 * ((phase - self.t) / sm) ** 2)
            hist = np.bincount(self.word, weights=q, minlength=len(self.vocab))
            scores.append(np.log(hist + 1e-8) - correction * np.log(self.prior))
        scores = np.stack(scores)
        # Viterbi over token hypotheses. No sequence is supplied to the decoder.
        top = np.argsort(-scores, axis=1, kind="stable")[:, :24]
        values = scores[0, top[0]]
        back = []
        for j in range(1, N):
            a, b = top[j - 1, :, None], top[j, None, :]
            M = values[:, None] + lm * self.transition[a, b] - 1.5 * (a == b)
            values = scores[j, top[j]] + M.max(0)
            back.append(M.argmax(0))
        path = [values.argmax()]
        for p in reversed(back):
            path.append(p[path[-1]])
        answer = " ".join(
            self.vocab[i[k]] for i, k in zip(top, reversed(path), strict=True)
        )
        return answer.replace("¿ ", "¿").replace(" ?", "?")

    def predict(self, xs):
        if not xs:
            return []
        L, G = encode(xs, self.name, self.d, False)
        return [
            self.decode(g, l, np.log(len(x))) for g, l, x in zip(G, L, xs, strict=True)
        ]
