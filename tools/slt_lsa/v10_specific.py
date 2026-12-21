"""Exploratory lexical specificity and source sensitivity, after prediction.

For clips A and B in one recording let w occur only in A and v only in B.
The vote compares (z[A,w] - z[B,w]) with (z[A,v] - z[B,v]). Adding any
constant per clip or per word cancels. Votes are averaged first within each
clip pair, then equally across eligible pairs. Neither the choices of words
nor these contrasts are provided to a detector or a translator.
"""

from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from statistics import mean

import numpy as np

TOLERANCE = 1e-5


def _votes(margins, threshold):
    more = int(np.count_nonzero(margins > threshold))
    less = int(np.count_nonzero(margins < -threshold))
    return 0.5 + (more - less) / (2 * margins.size)


def _average(values):
    return mean(values) if values else None


def specific(y, z, episode, paired=True):
    """Score exclusive word contrasts in sealed predictions.

    y and z are CPU matrices with the two V10 operator columns first. A
    reference must contribute at least one exclusive word on *each* side.
    When paired=False all unordered pairs within each source are descriptive,
    since these reuse clips. Report the largest source by number of eligible
    pairs, breaking ties by the smallest SHA-256. Missing scores are None.
    """
    y = np.asarray(y)
    z = np.asarray(z, dtype=np.float64)
    if (
        y.ndim != 2
        or y.shape[1] <= 2
        or z.shape != y.shape
        or len(y) != len(episode)
        or not np.isin(y, [0, 1]).all()
        or not np.isfinite(z).all()
        or any(not isinstance(e, str) or not e for e in episode)
    ):
        raise ValueError(
            "expected aligned binary targets, finite logits and episode IDs"
        )
    groups = defaultdict(list)
    for i, e in enumerate(episode):
        groups[e].append(i)
    if paired and (
        len(y) % 2 or any(episode[i] != episode[i ^ 1] for i in range(len(y)))
    ):
        raise ValueError("paired rows must be adjacent within one episode")
    y = y[:, 2:].astype(bool)
    z = z[:, 2:]
    by = {}
    eligible = defaultdict(list)
    for source, indices in groups.items():
        name = sha256(source.encode()).hexdigest()
        pairs = (
            zip(indices[::2], indices[1::2], strict=True)
            if paired
            else combinations(indices, 2)
        )
        candidate_count = comparisons = 0
        values = eligible[name]
        for a, b in pairs:
            candidate_count += 1
            left = y[a] & ~y[b]
            right = y[b] & ~y[a]
            if not left.any() or not right.any():
                continue
            delta = z[a] - z[b]
            margins = delta[left, None] - delta[right][None, :]
            comparisons += int(margins.size)
            values.append((_votes(margins, 0.0), _votes(margins, TOLERANCE)))
        by[name] = {
            "clips": len(indices),
            "pairs": candidate_count,
            "n": len(values),
            "comparisons": comparisons,
            "score": _average([v[0] for v in values]),
            "tolerant": _average([v[1] for v in values]),
        }
    all_values = [v for group in eligible.values() for v in group]
    support = [name for name, rec in by.items() if rec["n"]]
    largest = min(support, key=lambda name: (-by[name]["n"], name), default=None)
    for name, rec in by.items():
        other = [v for g, values in eligible.items() if name != g for v in values]
        rec.update(
            {
                "leave_one_out_n": len(other),
                "leave_one_out": _average([v[0] for v in other]),
                "leave_one_out_tolerant": _average([v[1] for v in other]),
            }
        )
    return {
        "n": len(all_values),
        "pairs": sum(r["pairs"] for r in by.values()),
        "comparisons": sum(r["comparisons"] for r in by.values()),
        "score": _average([v[0] for v in all_values]),
        "tolerant": _average([v[1] for v in all_values]),
        "tolerance": TOLERANCE,
        "episodes": len(support),
        "episode_macro": _average([by[e]["score"] for e in support]),
        "by_episode": by,
        "largest_episode": largest,
        "without_largest": by[largest]["leave_one_out"] if largest else None,
        "without_largest_tolerant": by[largest]["leave_one_out_tolerant"]
        if largest
        else None,
    }
