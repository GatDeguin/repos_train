"""Post-hoc bounds on abstention from confidence alone. Never fit a cutoff."""

from math import isfinite
from pathlib import Path

from .v15_text_score import read
from .v21_data import save
from .v26_data import ROUTES, TASK, verify
from .v26_pairs import SEAL


def coordinates(pred, mode):
    v = []
    verify(mode in {"max", "gap", "both"})
    for field in ("prefix", "scores"):
        a, b, c = sorted(pred[field].values(), reverse=True)
        verify(all(map(isfinite, (a, b, c))))
        if mode != "gap":
            v.append(a)
        if mode != "max":
            v.append(a - b)
    return v


def dominates(negative, target):
    verify(len(negative) == len(target) > 0)
    return all(a >= b for a, b in zip(negative, target, strict=True))


def bound(positive, negatives, routes, mode):
    def vector(d):
        return [v for tag in routes for v in coordinates(d[tag], mode)]

    target = vector(positive)
    witnesses = sorted(k for k, x in negatives.items() if dominates(vector(x), target))
    return {"point": target, "witnesses": witnesses}


def run(root, out):
    seal = read(out / "seal.json", SEAL)
    t = read(root / "lab26/layout.json", TASK)
    records = seal["records"]
    neg = read(out / "negative.json", records["negative"])
    trace = read(out / "trace.json", records["trace"])
    verify(set(trace) == set(t["grid"]))
    report = {}
    for key, row in t["grid"].items():
        pool = neg[str(row["fold"])]
        verify(set(pool) == set(t["negative"]) and len(pool) == 20)
        p = {r: trace[key][r]["base"]["motion"] for r in ROUTES}
        report[key] = {
            "exact": {
                s: all(p[r][s] == row["ref"] for r in ROUTES)
                for s in ("free", "composed")
            },
            "bound": {
                mode: {
                    label: bound(p, pool, routes, mode)
                    for label, routes in [
                        ("fixed", ROUTES[:1]),
                        ("native", ROUTES[1:]),
                        ("joint", ROUTES),
                    ]
                }
                for mode in ["max", "gap", "both"]
            },
        }
    print(
        save(
            out / "confidence.json", {"release": False, "parent": SEAL, "cases": report}
        )
    )
    for mode in ["max", "gap", "both"]:
        for k, v in report.items():
            if any(v["exact"].values()):
                print(
                    mode,
                    k,
                    {r: len(d["witnesses"]) for r, d in v["bound"][mode].items()},
                )


if __name__ == "__main__":
    run(Path("."), Path("r26"))
