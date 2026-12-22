"""After opening only. Cross-recording word localization with a support vocabulary.
No sentence generation. The query's text and times are hidden from the matcher.
"""

from pathlib import Path
from statistics import mean

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v26_data import verify
from .v27_context import channels
from .v30_blind import KEYS, REFS, inputs
from .v30_data import tokens
from .v30_decode import alter
from .v30_score import STOP

LOCK = "2d9826e7dce884e152a08e93bdb4f88f10e1e639ad61ed53a5145c4ea21bafe8"
REPORT = "ce9f82ffae2a37d79e675b8a1e563fd1b63da075416de95f1a332c554c68f259"
TYPES = ("video", "reverse", "shuffle", "mask", "static", "position")


def unit(x, floor):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(floor)


def features(pair):
    n = min(map(len, pair))
    # Keep real time; train no alignment or thresholds on the held recording.
    center = np.arange(6, n - 6, 2)
    views = []
    for x in pair:
        parts = []
        for hand, weight in [(1, 1), (0, 0.65)]:
            p, f, o = channels(x, hand)
            for half in (3, 6):
                ts = center[:, None] + np.arange(-half, half + 1, half // 3)
                obs = o[ts].mean(1)[:, None]
                parts.append(0.3 * o[ts] * weight)
                for z, scale, change in [(p, 0.5, 0.29), (f, 1.8, 1.5)]:
                    values = z[ts]
                    mu = values.mean(1)
                    motion = (values - mu[:, None, :]).reshape(len(ts), -1)
                    parts.append(weight * obs * 0.65 * unit(mu, scale))
                    parts.append(weight * obs * unit(motion, change))
        views.append(unit(np.hstack(parts), 2))
    return center / 12.5, np.mean(views, axis=0).astype("f")


def candidates(support, query, mode):
    t, q = query
    indexed = {}
    for (ts, s), rows in support:
        if mode == "position":
            response = -np.abs(t[:, None] / t[-1] - ts[None, :] / ts[-1])
        else:
            dots = q @ s.T
            # Downweight generic high-similarity postures in both directions.
            response = (
                dots
                - 0.5 * dots.mean(1, keepdims=True)
                - 0.5 * dots.mean(0, keepdims=True)
            )
        for a, b, words in rows:
            mask = (ts >= a) & (ts < b)
            if not np.any(mask):
                continue
            z = response[:, mask].max(1)
            z = gaussian_filter1d(z, 1)
            z = (z - z.mean()) / z.std().clip(0.005)
            for w in sorted(words):
                indexed.setdefault(w, []).append(z)
    result = {}
    for w, views in indexed.items():
        scores = np.mean(views, axis=0)
        result[w] = (scores, len(views))
    return t, result


def grade(hyp, truth, vocab):
    t, y = hyp
    valid = {}
    buckets = {}
    for w, (scores, _) in y.items():
        buckets.setdefault(scores.tobytes(), []).append(w)
    for w, (scores, count) in y.items():
        flags = np.array([w in words for a, b, words in truth])
        if not 0 < sum(flags) < len(truth):
            continue
        peaks = np.asarray([scores[(t >= a) & (t < b)].max() for a, b, words in truth])
        d = peaks[flags, None] - peaks[None, ~flags]
        unique = (scores >= scores.max() - 1e-5).sum() == 1
        peak = float(t[scores.argmax()]) if unique else None
        hit = peak is not None and any(
            w in words and a <= peak < b for a, b, words in truth
        )
        valid[w] = {
            "time": peak,
            "same_profile": sorted(buckets[scores.tobytes()]),
            "peak": float(scores.max()),
            "hits": int(hit),
            "support": count,
            "positive": int(flags.sum()),
            "new": w not in vocab,
            "auc": float((d > 0).mean() + 0.5 * (d == 0).mean()),
            "chance": float(
                sum(((t >= a) & (t < b)).mean() for a, b, words in truth if w in words)
            ),
        }
    return {
        "detail": valid,
        "n": len(valid),
        "all_candidates": len(y),
        "hits": sum(r["hits"] for r in valid.values()),
        "auc": mean(r["auc"] for r in valid.values()),
        "chance": sum(r["chance"] for r in valid.values()),
    }


def go(root):
    read(root / "r30/report.json", REPORT)
    lock = read(root / "r30/lock.json", LOCK)
    refs = read(root / "nuevo30/ref_hashes.json", REFS)
    vocab = set(read(root / "r30/fit.json", lock["fit"])["models"][0]["vocab"])

    def labels(k):
        fps = read(root / f"tracks30/{k}.json", lock["tracks"][k])["fps"]
        return [
            (r["frames"][0] / fps, r["frames"][1] / fps, set(tokens(r["text"])) - STOP)
            for r in read(root / f"nuevo30/refs/{k}.json", refs[k])
        ]

    pair = {k: inputs(root, k, lock["tracks"][k]) for k in KEYS}
    feats = {k: features(p) for k, p in pair.items()}
    results = {}
    for k in KEYS:
        support = [(feats[j], labels(j)) for j in KEYS if j != k]
        raw = {}
        for mode in TYPES:
            q = (
                feats[k]
                if mode in ("video", "position")
                else features(alter(pair[k], mode))
            )
            raw[mode] = candidates(support, q, mode)
        truth = labels(k)
        results[k] = {m: grade(h, truth, vocab) for m, h in raw.items()}
        verify(
            all(
                set(r["detail"]) == set(results[k]["video"]["detail"])
                for r in results[k].values()
            )
        )
    return save(
        root / "r30/localize.json",
        {"code": digest(Path(__file__)), "after": REPORT, "by": results},
    )


if __name__ == "__main__":
    print(go(Path(".")))
