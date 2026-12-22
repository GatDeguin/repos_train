"""No gold boundaries or vocabulary enter inference. Use item means by recording."""

from collections import Counter
from statistics import mean

import numpy as np

from .v26_data import verify
from .v30_data import tokens
from .v30_score import STOP, assess, markers, sentence
from .v31_reader import anchors


def catalog(cues, rate, start=0):
    q = []
    for c in cues:
        a, b = c["frames"]
        verify(a < b)
        q.append(
            ((a - start) / rate, (b - start) / rate, set(tokens(c["text"])) - STOP)
        )
    return q


def evaluate(cues, t, z, vocab):
    verify(len(z) == len(t) and z.shape[1] == len(vocab))
    idx, rank, unique = anchors(z)
    visible = [(a, b, s) for a, b, s in cues if np.any((t >= a) & (t < b))]
    if not visible:
        return {"n": 0, "auc": None, "hit": 0, "first": 0, "mrr": None, "detail": {}}
    avg = np.stack([z[(t >= a) & (t < b)].mean(0) for a, b, s in visible])
    story = {}
    for j, w in enumerate(vocab):
        flag = np.asarray([w in s for a, b, s in visible])
        if not 0 < flag.sum() < len(visible):
            continue
        d = avg[flag, j, None] - avg[None, ~flag, j]
        loc = float(t[idx[j]])
        hit = bool(unique[j]) and any(a <= loc < b and w in s for a, b, s in visible)
        story[str(j)] = {
            "auc": float((d > 0).mean() + 0.5 * (d == 0).mean()),
            "t": loc,
            "rank": int(rank[j]),
            "hit": hit,
            "first": bool(hit and rank[j] == 1),
            "expected": float(
                sum(((t >= a) & (t < b)).mean() for a, b, s in visible if w in s)
            ),
        }
    return {
        "n": len(story),
        "auc": mean(v["auc"] for v in story.values()) if story else None,
        "hit": sum(int(v["hit"]) for v in story.values()),
        "first": sum(int(v["first"]) for v in story.values()),
        "mrr": mean(v["hit"] / v["rank"] for v in story.values()) if story else None,
        "detail": story,
    }


def scalar(ref, rows, vocab):
    hypothesis = sentence(rows)
    metrics = assess(ref, hypothesis, vocab)
    # Leave the parallel text and source vocabulary with their publisher.
    for k in ["matched", "unsupported", "reference", "generated"]:
        metrics.pop(k)
    reference = markers(ref)
    generated = markers(hypothesis)
    metrics["markers"] = {}
    for k in ["neg", "digits", "names", "numerals"]:
        a, b = Counter(reference[k]), Counter(generated[k])
        metrics["markers"][k] = {
            "ref": a.total(),
            "hyp": b.total(),
            "missing": (a - b).total(),
            "extra": (b - a).total(),
        }
    metrics["markers"]["questions"] = {
        "ref": reference["questions"],
        "hyp": generated["questions"],
    }
    metrics["complete"] = bool(metrics["edits"] == 0 and metrics["hyp_words"] > 0)
    return metrics


def aggregate(rows):
    counts = ["n", "hit", "first"]
    out = {key: sum(row[key] for row in rows) for key in counts}
    for k in ["auc", "mrr"]:
        values = [row[k] for row in rows if row[k] is not None]
        out[k] = mean(values) if values else None
    return out
