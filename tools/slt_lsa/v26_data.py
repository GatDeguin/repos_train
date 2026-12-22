"""V26 data boundary. No screen text, identities, raw timestamps or labels at inference."""

import hashlib
from pathlib import Path

import numpy as np

from .transfer import digest
from .v14_single import permits, statistics
from .v15_text_score import read

RESEARCH = Path(__file__).resolve().parents[2] / "research"
DOC = "391fe9f510a334b79950258747be896caf489d623e10f963f23b444855257050"
SPEC = "b8ebb37763d2ff0a3d1376f5effc50af375b7679cbe12bc8d825f22868fbaa1c"
TASK = "b421b7dd438a97f88caeeb6bbb465d39afab4a8815b4434d102debdf54c32901"
SCORE = "57b6d87a1cd16e356dc344519346f62de5353b65aeaa1c5ad3eb7464e76ef8d0"
OLD = "49d501bb66cdf81de5dbe922e554b451181954379ca52a58711fbf29317c941f"
ROUTES = ("fixed", "native")


def verify(v, msg="inconsistent evidence"):
    if not v:
        raise ValueError(msg)


def validate(x, d, n):
    verify(
        x.shape == (n, 505)
        and x.dtype == np.float16
        and np.isfinite(x).all()
        and np.isin(x[:, 404:], [0, 1]).all()
        and not x[:, 202:404].any(),
        "invalid compact track",
    )
    verify(
        hashlib.sha256(x.tobytes()).hexdigest() == d["sha"] and n == d["n"],
        "changed track",
    )
    q = [
        float(b.mean())
        for b in [x[:, 463:].any(1), x[:, 411:413].all(1), x[:, 421:463].any(1)]
    ]
    verify(
        q == [d[k] for k in ("face", "shoulder", "hand")]
        and d["ok"]
        and all(a >= b for a, b in zip(q, [0.8, 0.8, 0.25], strict=True)),
        "coverage",
    )
    return x[np.rint(np.linspace(0, n - 1, 32)).astype(int)].copy()


def inputs(root):
    verify(
        digest(RESEARCH / "SLT_V26_PROTOCOL.md") == DOC
        and digest(root / "base26/score.py") == SCORE
    )
    read(root / "r25/decision.json", OLD)
    p = root / "public26"
    task = read(root / "lab26/layout.json", TASK)
    a = read(p / "anchors.json", SPEC)
    scan = read(p / "154746.json", a["scan"])
    s, e = a["take"]
    verify(
        scan["video"] == a["video"]
        and len(scan["faces"]) == 9854
        and max(map(len, scan["faces"])) == 1
    )

    def summary(i, j):
        return statistics(scan["faces"][i:j], scan["delta"][i:j])

    verify(permits(summary(s, e)), "take rejected")
    xs = {r: {} for r in ROUTES}
    length = {}
    seen = set()
    for k, t in a["claims"].items():
        lo, hi = t["frames"]
        v = summary(lo, hi)
        verify(
            s <= lo < hi <= e
            and t["stats"] == v
            and t["ok"] == (permits(v) and hi - lo >= 35),
            "screen",
        )
        verify(not seen.intersection(range(lo, hi)), "overlap")
        seen.update(range(lo, hi))
        if not t["ok"]:
            continue
        length[k] = hi - lo
        for tag in ROUTES:
            with np.load(p / tag / (k + ".npz"), allow_pickle=False) as f:
                xs[tag][k] = validate(
                    f["x"], task["views"][k][tag], 32 if tag == "fixed" else hi - lo
                )
    keys = [set(task[k]) for k in ["grid", "support", "negative", "repeat"]]
    verify(
        [len(v) for v in keys] == [9, 17, 20, 10]
        and len(set.union(*keys)) == sum(map(len, keys))
    )
    verify(set.union(*keys) <= set(length) == set(task["views"]) and len(length) == 62)
    return task, xs, length
