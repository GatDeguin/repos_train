"""Post-opening historical stress test. No selection by the model's scores."""

from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .modality_v31 import TASKS, label
from .v15_text_score import read
from .v21_data import save
from .v22_data import data
from .v25_train import TASK
from .v26_data import verify
from .v30_data import legacy

FIT = "8c89d48daa14528d38960bdff01af767956ccbb94f2f61905cf33c46d557f133"


def match(episodes, positive, lengths):
    rows = []
    for episode in np.unique(episodes):
        a = np.where((episodes == episode) & positive)[0]
        b = np.where((episodes == episode) & ~positive)[0]
        if not len(a) or not len(b):
            continue
        ratio = lengths[a, None] / lengths[None, b]
        cost = np.maximum(ratio, 1 / ratio)
        cost[cost > 1.1] = len(episodes) + 1
        i, j = linear_sum_assignment(cost)
        rows.extend(
            (int(a[u]), int(b[v]))
            for u, v in zip(i, j, strict=True)
            if cost[u, v] <= 1.1
        )
    return rows


def audit(root):
    d = read(root / "r31/modality_fit.json", FIT)
    inventory = data(root)[0] + list(
        read(root / "lab25/task.json", TASK)["rows"].values()
    )
    src = {r["key"]: r for r in inventory}
    r = list(legacy(root))
    verify([label(t) for k, p, t, g in r] == d["truth"])
    episodes = np.array([src[k]["episode"] for k, p, t, g in r])
    lengths = np.array([len(p[0]) for k, p, t, g in r])
    results = {}
    for j, task in enumerate(TASKS):
        pairs = match(episodes, np.array(d["truth"])[:, j], lengths)
        stats = {}
        a, b = np.array(pairs).T
        verify(np.all(np.array(d["fold"])[a] == np.array(d["fold"])[b]))
        for name, raw in d["pred"].items():
            delta = np.array(raw)[a, j] - np.array(raw)[b, j]
            val = (delta > 0) + 0.5 * (delta == 0)
            macro = np.mean(
                [val[episodes[a] == e].mean() for e in np.unique(episodes[a])]
            )
            stats[name] = {
                "wins": int(sum(delta > 0)),
                "ties": int(sum(delta == 0)),
                "macro": float(macro),
            }
        results[task] = {
            "episodes": len(set(episodes[a])),
            "pairs": pairs,
            "stats": stats,
        }
    return save(
        root / "r31/matched.json", {"fit": FIT, "results": results, "exploratory": True}
    )


if __name__ == "__main__":
    print(audit(Path(".")))
