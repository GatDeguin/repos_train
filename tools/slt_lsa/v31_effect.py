"""Local interventions. Seed A chooses all sites. Seed B scores their perturbation."""

import numpy as np

from .v26_data import verify
from .v31_fit import RATE
from .v31_reader import evidence, ranks


def flip(pair, a, b, mode):
    verify(0 <= a < b <= min(map(len, pair)))
    result = []
    for x in pair:
        v = x.copy()
        if mode == "reverse":
            v[a:b] = x[a:b][::-1]
        elif mode == "freeze":
            v[a:b] = x[(a + b) // 2]
        elif mode == "shuffle":
            v[a:b] = x[a:b][np.random.default_rng(3107).permutation(b - a)]
        else:
            raise ValueError(mode)
        result.append(v)
    return result


def action(pair):
    indices = [9, 10, 11, 12, 17, 25, 29, 38, 46, 50]
    n = min(map(len, pair))
    speeds = []
    for x in pair:
        p = x[:n, :202].reshape(n, 101, 2)[:, indices].astype("f")
        ok = x[:n, 404:][:, indices] > 0
        diff = np.linalg.norm(np.diff(p, axis=0), axis=2)
        speeds.append(np.where(ok[1:] & ok[:-1], diff, 0).mean(1))
    return np.r_[0, np.mean(speeds, axis=0)]


def interval(i, n):
    a = max(0, min(n - 18, int(i) - 9))
    return a, a + 18


def choose(pair, first, words):
    n = len(first)
    v = action(pair)
    ix = first.argmax(0)
    best = np.argsort(-first.max(0), kind="stable")
    selected = []
    for j in [words.index("no"), *best]:
        a, b = interval(ix[j], n)
        if any(abs(a - c[2]) < 24 for c in selected):
            continue
        candidates = [i for i in range(n - 17) if abs(i - a) >= 36]
        if not candidates:
            continue
        aa = float(v[a:b].mean())
        c = min(candidates, key=lambda i: abs(v[i : i + 18].mean() - aa))
        selected.append((int(j), int(ix[j]), a, b, c, aa, float(v[c : c + 18].mean())))
        if len(selected) == 3:
            break
    return selected


def intervene(m, pair, raw):
    first, second = raw.mean(1)
    out = []
    for j, t, a, b, c, energy, other in choose(pair, first, m.words):
        effects = {}
        for name, u in (("target", a), ("matched", c)):
            for method in ("reverse", "freeze", "shuffle"):
                p = flip(pair, u, u + 18, method)
                # Evaluate only the finite receptive field of the held-out network.
                sub = [x[max(0, t - 48) : t + 49] for x in p]
                changed = evidence(m.real, sub)[1].mean(0)[min(t, 48)]
                if name == "matched":
                    verify(np.allclose(changed, second[t], atol=2e-4))
                delta = second[t] - changed
                effects[name + "_" + method] = {
                    "drop": float(delta[j]),
                    "new_rank": ranks(changed, j),
                    "non_target_median": float(np.median(np.abs(np.delete(delta, j)))),
                }
        out.append(
            {
                "word": m.words[j],
                "time": t / RATE,
                "rank": ranks(first[t], j),
                "replica_rank": ranks(second[t], j),
                "impact": effects["target_reverse"]["drop"],
                "control": effects["matched_reverse"]["drop"],
                "frames": [2 * a, 2 * b],
                "control_frames": [2 * c, 2 * (c + 18)],
                "motion": energy,
                "comparison": other,
                "effects": effects,
            }
        )
    return out
