"""Local, body-relative estimates for a limited vocabulary. No clip metadata at prediction."""

from collections import Counter

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial.distance import cdist

from . import v24_motion as m
from .v23_text import tokens

NUM = {
    "cero",
    "uno",
    "dos",
    "tres",
    "cuatro",
    "cinco",
    "seis",
    "siete",
    "ocho",
    "nueve",
    "diez",
    "once",
    "doce",
    "trece",
    "catorce",
    "quince",
    "dieciséis",
    "diecisiete",
    "dieciocho",
    "diecinueve",
    "veinte",
    "veintiuno",
    "veintiún",
    "veintiuna",
    "veintidós",
    "veintitrés",
    "veinticuatro",
    "veinticinco",
    "veintiséis",
    "veintisiete",
    "veintiocho",
    "veintinueve",
    "treinta",
    "cuarenta",
    "cincuenta",
    "sesenta",
    "setenta",
    "ochenta",
    "noventa",
    "cien",
    "ciento",
    "doscientos",
    "trescientos",
    "cuatrocientos",
    "quinientos",
    "seiscientos",
    "setecientos",
    "ochocientos",
    "novecientos",
    "mil",
    "millón",
    "millones",
}


def numeric(w):
    return w.isdecimal() or w in NUM


def order(t):
    names = sorted({v[0] for v in t["units"].values()})
    count = {w: [0, 0] for w in names}
    for i in t["units"]:
        s = tokens(t["texts"][i])
        for j, w in enumerate(s):
            if w in count:
                count[w][0] += int(j > 0 and numeric(s[j - 1]))
                count[w][1] += int(j < len(s) - 1 and numeric(s[j + 1]))
    return {w: int(b > a) for w, (a, b) in count.items()}


def pair(n, w, position):
    if not n or not w:
        return ""
    return " ".join((w, n) if position[w] else (n, w))


def tracks(x, detail=False):
    if x.ndim != 2 or x.shape[1] != 505 or len(x) < 19 or not np.isfinite(x).all():
        raise ValueError("sequence")
    p = x[:, :202].reshape(len(x), 101, 2).astype(float)
    arm = m.arms(x)
    wrist = arm[:, 6:10].reshape(-1, 2, 2)
    pos = np.column_stack(
        [wrist, wrist - arm[:, None, :2], arm[:, 14:16].reshape(-1, 1, 2)]
    ).reshape(len(x), -1)
    parts = [1.55 * np.nan_to_num(pos).clip(-1.5, 1.5)]
    for h in [17, 38]:
        ok = x[:, 404 + h : 404 + h + 21].all(1)
        base = p[:, h + np.array([5, 9, 13, 17])]
        palm = m.unit(base.mean(1))
        side = m.unit(base[:, 0] - base[:, -1])
        scale = m.norm(base).mean(1).clip(0.01)
        width = m.norm(base[:, 0] - base[:, -1]) / scale
        a = np.column_stack([palm, 0.66 * side, 0.45 * width.clip(0, 2)])
        parts.append(np.where(ok[:, None], a, 0))
    if detail:
        parts.append(0.72 * m.block(x).reshape(len(x), -1))
    return uniform_filter1d(np.column_stack(parts), 3, axis=0, mode="nearest")


def encode(z, centers):
    idx = np.asarray(centers)[:, None] + np.arange(-10, 11)
    a = z[idx.clip(0, len(z) - 1)]
    v = a.reshape(len(idx), 3, 7, -1).mean(2)
    d = a[:, 3:] - a[:, :-3]
    return np.column_stack(
        [
            v.mean(1),
            0.8 * a.std(1),
            0.64 * np.diff(v, axis=1).reshape(len(idx), -1),
            0.70 * np.abs(d).mean(1),
        ]
    )


def exemplar(z, a, b):
    if not 0 <= a < b <= len(z):
        raise ValueError("outside sequence")
    return encode(z, np.arange((a + b) // 2 - 4, (a + b) // 2 + 5, 2))


def kernel(a, b, scale):
    d = cdist(a, b, "sqeuclidean") / scale
    return 0.5 * np.exp(-d * 1.5) + 0.5 * np.exp(-d * 4.0)


class Unit:
    def __init__(self, z, labels):
        self.names = sorted({v[0] for v in labels.values()})
        if len(self.names) < 2:
            raise ValueError("support")
        feats = []
        out = []
        for i, (w, a, b) in sorted(labels.items()):
            for x in [z[i], m.mirror(z[i])]:
                e = exemplar(tracks(x), a, b)
                feats.extend(e)
                out.extend([self.names.index(w)] * len(e))
        self.x = np.array(feats)
        self.scale = max(float(np.median(cdist(self.x, self.x, "sqeuclidean"))), 1e-8)
        y = np.eye(len(self.names))[out]
        w = y.sum(0)[out] / len(y) * len(self.names)
        self.coeff = np.linalg.solve(
            kernel(self.x, self.x, self.scale) + np.diag(0.32 * w), y
        )

    def predict(self, x, c):
        if not 0 <= c < len(x):
            raise ValueError("center")
        f = encode(tracks(x), np.arange(c - 6, c + 7, 2))
        y = kernel(f, self.x, self.scale) @ self.coeff
        score = 0.65 * y.max(0) + 0.35 * y.mean(0)
        return self.names[int(score.argmax())], score.tolist()


def units_oof(t, z):
    rows = t["rows"]
    labels = t["units"]
    result = {}
    for g in sorted({rows[i]["group"] for i in labels}):
        train = {i: q for i, q in labels.items() if rows[i]["group"] != g}
        names = list(train)
        perm = np.random.default_rng(2501).permutation(names)
        scramble = {
            i: [train[j][0], a, b]
            for i, j in zip(names, perm, strict=True)
            for w, a, b in [train[i]]
        }
        model = Unit(z, train)
        wrong = Unit(z, scramble)

        def fraction(x):
            return x[:, 404 + 17 : 404 + 59].mean(0).astype(float)

        for i, (w, a, b) in labels.items():
            if i in train:
                continue
            c = (a + b) // 2
            x = z[i]
            r = {
                "gold": w,
                "group": g,
                "available": w in model.names,
                "duration": train[min(names, key=lambda j: abs(len(x) - len(z[j])))][0],
                "mask": train[
                    min(
                        names,
                        key=lambda j: np.linalg.norm(fraction(x) - fraction(z[j])),
                    )
                ][0],
                "majority": Counter(train[j][0] for j in names).most_common(1)[0][0],
                "permuted": wrong.predict(x, c)[0],
            }
            for tag, v in [
                ("real", x),
                ("static", np.repeat(x[c : c + 1], len(x), axis=0)),
                ("shuffled", m.alter(x, "shuffle")),
                ("lag", np.roll(x, len(x) // 2, 0)),
            ]:
                r[tag] = model.predict(v, c)[0]
            result[i] = r
    return result


class Support:
    """Fit an episode-assisted edit decoder, intentionally separate from free generation."""

    def __init__(self, t, z):
        self.templates = {}
        self.bank = {}
        self.entities = {}
        for i, (word, a, b) in t["support"].items():
            numeral, anchor = t["templates"][i]
            s = tokens(t["texts"][i])
            k = s.index(numeral)
            if abs(s.index(word) - k) != 1:
                raise ValueError("unaligned")
            if anchor is None:
                s = s[min(k, s.index(word)) : max(k, s.index(word)) + 1]
            self.templates[word] = (s, numeral, anchor)
            self.bank[word] = exemplar(tracks(z[i]), a, b)
        for i, annotations in t["objects"].items():
            for name, a, b in annotations:
                if name not in tokens(t["texts"][i]):
                    raise ValueError("anchor")
                self.entities.setdefault(name, []).append(
                    exemplar(tracks(z[i], True), a, b)
                )
        self.entities = {k: np.vstack(v) for k, v in self.entities.items()}

    @staticmethod
    def nearest(query, bank):
        # Smooth over neighboring positions. A template may not supply the numeral.
        d = np.column_stack(
            [
                np.sort(cdist(query, b, "sqeuclidean"), axis=1)[:, :3].mean(1)
                for b in bank.values()
            ]
        )
        d = uniform_filter1d(d, 3, axis=0, mode="nearest")
        p, k = np.unravel_index(d.argmin(), d.shape)
        return list(bank)[k], int(p), dict(zip(bank, d.min(0).tolist(), strict=True))

    def estimate(self, x, c):
        u, _, ud = self.nearest(encode(tracks(x), np.arange(c - 5, c + 6)), self.bank)
        ref = ""
        span = None
        rd = {}
        if self.templates[u][2] and c >= 25:
            ix = np.arange(10, c - 10)
            ref, p, rd = self.nearest(encode(tracks(x[:c], True), ix), self.entities)
            span = [int(ix[p]) - 10, int(ix[p]) + 11]
        return {"unit": u, "ref": ref, "ref_span": span, "ud": ud, "rd": rd}

    def render(self, n, est):
        if not n:
            return ""
        s, num, anchor = self.templates[est["unit"]]
        if anchor and not est["ref"]:
            return ""
        return " ".join(n if w == num else est["ref"] if w == anchor else w for w in s)
