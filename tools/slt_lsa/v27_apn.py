"""Restricted composition. Learn a common beginning, local names and recurrent messages."""

from collections import Counter, defaultdict

import numpy as np
from scipy.spatial.distance import cdist

from .v26_data import verify
from .v27_model import best, curves


def local_features(x):
    a, b, _ = curves(x)
    # Center on the upper body. Each of three resolutions has 7 temporal bins.
    b = b.reshape(32, 2, -1)
    b = np.column_stack(
        [
            b[:, :, 30:40].reshape(32, -1),
            b[:, :, 20:30].reshape(32, -1),
            b[:, :, 10:20].reshape(32, -1),
        ]
    )
    coords = np.column_stack([a[:, :4], a[:, 4:8], a[:, 8:10]])
    rows = []
    for n in [5, 8, 11]:
        t = np.arange(33 - n)[:, None] + np.linspace(0, n - 1, 7)
        lo = t.astype(int)
        hi = np.minimum(lo + 1, 31)
        w = (t - lo)[:, :, None]
        p, q = [z[lo] * (1 - w) + z[hi] * w for z in [coords, b]]
        rows.append((p, q, t.mean(1)))
    a, b, t = [np.concatenate(z) for z in zip(*rows, strict=True)]
    out = []
    for parts in [a, b]:
        for q in [
            parts.mean(1),
            parts - parts.mean(1)[:, None],
            np.diff(parts, axis=1),
        ]:
            out.append(q.reshape(len(q), -1))
    return out, t


def common_prefix(texts):
    counts = Counter()
    for s in texts:
        parts = s.split()
        counts.update(" ".join(parts[:i]) for i in range(2, len(parts)))
    return max(
        (s for s, n in counts.items() if n >= 2),
        key=lambda s: (len(s.split()), counts[s], s),
    )


class Compose:
    def __init__(self, tracks, rows):
        self.rows = rows
        self.frame = common_prefix([r["text"] for r in rows if r["job"] == "a"])
        self.ids = [j for j, r in enumerate(rows) if r["mention"]]
        self.anchors = defaultdict(list)
        for j in self.ids:
            self.anchors[rows[j]["mention"]].append(j)
        verify(len(self.anchors) >= 2)
        self.local = [local_features(x) for x in tracks]
        bg = [j for j, r in enumerate(rows) if not r["mention"]]
        self.scales = []
        for i in range(6):
            z = np.concatenate([u[0][i][::9] for u in self.local])
            self.scales.append(max(float(np.median(cdist(z, z, "sqeuclidean"))), 1e-6))
        self.salience = {}
        for ids in self.anchors.values():
            for j in ids:
                other = [k for k in ids if k != j]
                verify(other)

                def measure(others, j=j):
                    return np.stack(
                        [self.sim(self.local[j], self.local[k]).max(1) for k in others]
                    )

                aff = measure(other)
                pos = 0.4 * aff.mean(0) + 0.6 * aff.max(0)
                out = measure(bg + [h for h in self.ids if h not in ids])
                neg = np.mean(np.sort(out, axis=0)[-3:], axis=0)
                self.salience[j] = pos - neg
        self.template = np.stack(tracks)
        self.background = self.names_vs_background()

    def receipt(self):
        return {
            "background": self.background,
            "prefix": self.frame,
            "scales": self.scales,
            "anchors": dict(self.anchors),
            "salience": {str(k): v.tolist() for k, v in self.salience.items()},
        }

    def sim(self, l, r):
        return np.exp(
            -2.2
            * sum(
                w * cdist(u, v, "sqeuclidean") / s
                for w, u, v, s in zip(
                    [0.25, 0.13, 0.10, 0.29, 0.14, 0.09],
                    l[0],
                    r[0],
                    self.scales,
                    strict=True,
                )
            )
        )

    def names(self, x):
        f = local_features(x)
        scores = {}
        where = {}
        for name, ids in self.anchors.items():
            evidence = []
            for j in ids:
                sim = self.sim(f, self.local[j])
                a = self.salience[j]
                support = np.exp(1.6 * (a - a.max()))
                u = (sim * support[None, :]).max(1)
                evidence.append(u)
            u = np.array(evidence)
            profile = (0.5 * u.mean(0) + 0.5 * u.max(0)) * np.clip((f[1] - 5) / 8, 0, 1)
            scores[name] = float(np.mean(np.sort(profile)[-4:]))
            where[name] = float(f[1][profile.argmax()])
        return scores, where

    def names_vs_background(self):
        train = [
            i
            for i, r in enumerate(self.rows)
            if r["job"] == "a"
            and not r["mention"]
            and not r["text"].startswith(self.frame)
        ]
        verify(len(train) >= 2)
        return {
            name: float(
                max(d[name] for d in [self.names(self.template[j])[0] for j in train])
            )
            for name in self.anchors
        }

    def utterance(self, x, p):
        affinity = p["similarities"]
        eligible = [j for j, r in enumerate(self.rows) if r["job"] == p["job"]]
        ref = max(eligible, key=lambda i: affinity[i])
        text = self.rows[ref]["text"]
        ns, where = self.names(x)
        adjusted = {k: ns[k] - self.background[k] for k in ns}
        choice = best(adjusted)
        # The onset is trained separately. Only replace the complement if a
        # learned multi-mention score beats the non-park support or the
        # selected training greeting uses the common location prefix.
        compose = p["job"] == "a" and (
            adjusted[choice] > 0 or text.startswith(self.frame)
        )
        if compose:
            text = self.frame + " " + choice
        return text, {
            "name": choice,
            "scores": ns,
            "adjusted": adjusted,
            "peak": where,
            "source_index": ref,
            "recombined": bool(compose),
        }

    def predict(self, x, trace, only=False):
        p = trace["align"]
        text, info = self.utterance(x, p)
        outputs = {"compose": text if p["open"] else "", "compose_always": text}
        if not only:
            from .v27 import transform

            for k, t in transform(x).items():
                alt, _ = self.utterance(t, trace[k])
                outputs["compose_" + k] = alt if trace[k]["open"] else ""
        return outputs, info
