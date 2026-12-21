"""V12.1. Refit A, C and V11 inside groups of broadcasts with repeated segments."""

import time
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from .corpus import sha
from .transfer import digest
from .v6_score import load
from .v9_data import save
from .v12_agreement import predictions
from .v12_joint import infer, ridge, targets
from .v12_score import contrast, decision, measure
from .v12_train import (
    PROTOCOL,
    check_predictions,
    contract,
    packet,
    parser,
    replay,
    sources,
)

SPLIT = "ad73f7fe55c6d1877bfd6ccc657694660c0cf3ec81be9a3234f8eaafe65f2437"
AUDIT = PROTOCOL.with_name("SLT_V12_COMPONENTS.md")


def validate_split(split, keys, ep):
    f = np.asarray(split["fold"])
    groups = split["components"]
    index = {k: g["fold"] for g in groups for k in g["episodes"]}
    if (
        split["keys"] != keys
        or len(groups) != 45
        or len(index) != 50
        or sum(len(g["episodes"]) for g in groups) != 50
        or [index[sha(k.encode())] for k in ep] != f.tolist()
        or np.bincount(f).tolist() != [1350, 1350, 1338, 1335, 1371]
    ):
        raise ValueError("invalid components")
    return f


def fit(a, keys, ep, f, events, protocol):
    start = time.monotonic()
    j = a.fold
    root = a.out / f"fold-{j}"
    root.mkdir(exist_ok=True, parents=True)
    t, v = np.flatnonzero(f != j), np.flatnonzero(f == j)
    table, y = targets([events[keys[i]] for i in t], ep[t])
    save(root / "table.json", table)
    save(
        root / "plan.json",
        {
            "contract": protocol,
            "fold": j,
            "train": sha("".join(keys[i] for i in t).encode()),
            "table": digest(root / "table.json"),
        },
    )
    feats = load_file(str(a.prior / "face11/features.safetensors"))
    x, c = feats["base"], feats["availability"]
    model = ridge(x[t], y, ep[t])
    control = ridge(c[t], y)
    main, n = replay(lambda i: infer(table, model, control, x[i], c[i]), v)
    other, m = predictions(table, model, x, c, ep, t, v, y)
    if main["v11"] != other["v11"] or not np.array_equal(n, m):
        raise ValueError("V11 or lengths drifted")
    for name, seq in (("main", main), ("agreement", other)):
        save(root / f"{name}.json", packet([keys[i] for i in v], seq, n))
    print("done", j, len(t), len(v), round(time.monotonic() - start, 2), flush=True)


def grouped(summary, groups):
    out = {}
    for field, stats in summary["by_episode"].items():
        out[field] = {
            g["episodes"][0]: {
                k: sum(stats[h][k] for h in g["episodes"])
                for k in ("hits", "emitted", "targets")
            }
            for g in groups
        }
    summary["vs_by_episode"] = summary["vs"]
    summary["vs"] = {k: contrast(out["real"], v) for k, v in out.items() if k != "real"}
    summary["components"] = len(groups)


def main():
    p = parser()
    p.add_argument("--split", type=Path, default=Path("components12.json"))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fold", type=int, choices=range(5))
    mode.add_argument("--seal", action="store_true")
    mode.add_argument("--score", action="store_true")
    mode.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.kind != "main" or digest(a.split) != SPLIT:
        raise ValueError("unexpected protocol")
    rows, keys, ep, _, ids = sources(a)
    split = load(a.split)
    f = validate_split(split, keys, ep)
    events = load(a.prior / "r11/events.json")
    kinds = ("main", "agreement")
    protocol = {
        **{k: contract(k) for k in kinds},
        "split": SPLIT,
        "audit": digest(AUDIT),
    }
    if a.fold is not None:
        return fit(a, keys, ep, f, events, protocol)
    packets = {k: [] for k in kinds}
    seals = {}
    for j in range(5):
        root = a.out / f"fold-{j}"
        t, v = np.flatnonzero(f != j), np.flatnonzero(f == j)
        if load(root / "plan.json") != {
            "contract": protocol,
            "fold": j,
            "train": sha("".join(keys[i] for i in t).encode()),
            "table": digest(root / "table.json"),
        }:
            raise ValueError("plan drift")
        for name in kinds:
            file = root / f"{name}.json"
            q = load(file)
            if q["keys"] != [keys[i] for i in v]:
                raise ValueError("validation keys changed")
            check_predictions(q["modes"], q["budget"])
            seals[f"{j}-{name}"] = digest(file)
            packets[name].append(q)
        left, right = [packets[k][-1] for k in kinds]
        if (
            left["budget"] != right["budget"]
            or left["modes"]["v11"] != right["modes"]["v11"]
        ):
            raise ValueError("incomparable comparator")
    frozen = a.out / "seals.json"
    if a.seal:
        save(frozen, seals)
        print("sealed", digest(frozen))
        return
    if load(frozen) != seals:
        raise ValueError("seal drift")
    for k in kinds:
        s = measure(rows, keys, ep, f, ids, events, packets[k])
        grouped(s, split["components"])
        if s["clean"]["real"]["clips"] != 5763:
            raise ValueError("unexpected overlap")
        s.update(protocol=protocol, kind=k, seals=digest(frozen))
        for name, rec in (("summary", s), ("decision", decision(s, k))):
            dest = a.out / f"{k}_{name}.json"
            if a.check and not dest.exists():
                raise ValueError("missing record")
            save(dest, rec)
        print(k, s["modes"]["real"], decision(s, k), flush=True)


if __name__ == "__main__":
    main()
