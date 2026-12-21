"""Cross-fitted V12. A reads per-clip visual features, B also reads verified poses."""

import argparse
import time
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from .corpus import key, sha
from .transfer import digest
from .v6_score import load
from .v8_data import jobs
from .v9_data import save
from .v10_within import partition
from .v11_text_score import CATALOG
from .v11_vision import CLOSURE, EVENTS, matrix
from .v12_joint import infer, ridge, targets

PROTOCOL = Path(__file__).resolve().parents[2] / "research/SLT_V12_PROTOCOL.md"
FROZEN = {
    "r11/events.json": EVENTS,
    "pose10/through-6744.json": CLOSURE,
    "face11/features.safetensors": "86eac880f51978e729a2779ae29757315062943d8392fc4a05fd62a6838f737f",
    "face11/scores.json": "9900cc19dc18fd4bf987886bc93df9d83d2806ca51aeb8ecfb6798bcf9a379bf",
}
PRECISION = PROTOCOL.with_name("SLT_V12_PRECISION.md")
SUBSET = "2fc6ac0e9ca88519b962f05e100b0ccaad95f93e15da4b211e422e49375440dd"
CAPTURE = "e06657c1258ad02dfd0ff1b45766ed990fb2b4f98ea6b2a2da0ce8eb2dbd1a16"


def contract(kind):
    return digest(PRECISION if kind in ("agreement", "full") else PROTOCOL)


def sources(a):
    if digest(a.csv) != CATALOG or any(
        digest(a.prior / k) != h for k, h in FROZEN.items()
    ):
        raise ValueError("incompatible prior inputs")
    rows = [r for r, _ in jobs(a.csv, a.prior / "v8/prior/units5/training.json")]
    keys = [key(r) for r in rows]
    ep = np.array([r["video_ref"] for r in rows])
    f = partition(ep)
    meta = load(a.prior / "face11/scores.json")
    if keys != meta["keys"] or f.tolist() != meta["fold"] or len(set(ep)) != 50:
        raise ValueError("unexpected split")
    if a.kind == "local":
        if digest(a.poses / "indices-1440.json") != SUBSET:
            raise ValueError("wrong local subset")
        ids = np.array(load(a.poses / "indices-1440.json"), dtype=int)
    else:
        ids = np.arange(len(keys))
    return rows, keys, ep, f, ids


def check_predictions(pred, budget):
    for streams in pred.values():
        if len(streams) != len(budget):
            raise ValueError("missing clip")
        for seq, n in zip(streams, budget, strict=True):
            if n != len(seq) or seq != sorted(seq):
                raise ValueError("different budget or order")
            words = {w for w, _, _ in seq}
            if any(h and h not in words for _, _, h in seq):
                raise ValueError("dangling governor")


def replay(predict, ids):
    ref, budget = predict(ids)
    check_predictions(ref, budget)
    # All rows replayed in different batches. No batch-specific normalization.
    for part in np.array_split(np.arange(len(ids))[::-1], min(5, len(ids))):
        alt, n = predict(ids[part])
        if not np.array_equal(n, budget[part]) or any(
            alt[k] != [v[j] for j in part] for k, v in ref.items()
        ):
            raise ValueError("batch drift")
    return ref, budget


def packet(keys, pred, budget):
    return {"keys": keys, "budget": budget.tolist(), "modes": pred}


def record_model(dest, state):
    path = dest / "ridge.safetensors"
    if path.exists():
        old = load_file(str(path))
        if set(old) != set(state) or not all(
            np.array_equal(old[k], x) for k, x in state.items()
        ):
            raise ValueError("changed tensors")
    else:
        save_file(state, str(path))
    return digest(path)


def fold(a):
    start = time.monotonic()
    _, keys, ep, f, ids = sources(a)
    t = ids[f[ids] != a.fold]
    v = ids[f[ids] == a.fold]
    if set(ep[t]) & set(ep[v]) or not len(v):
        raise ValueError("overlap")
    events = load(a.prior / "r11/events.json")
    table, y = targets([events[keys[i]] for i in t], ep[t])
    root = a.out / f"fold-{a.fold}"
    root.mkdir(exist_ok=True, parents=True)
    fit_ids = [keys[i] for i in t]
    save(root / "table.json", table)
    save(
        root / "plan.json",
        {
            "protocol": contract(a.kind),
            "kind": a.kind,
            "fold": a.fold,
            "train": sha("".join(fit_ids).encode()),
            "train_n": len(t),
            "held_n": len(v),
            "table": digest(root / "table.json"),
            "input": FROZEN,
            "episodes_train": len(set(ep[t])),
            "episodes_held": len(set(ep[v])),
        },
    )
    data = load_file(str(a.prior / "face11/features.safetensors"))
    x, c = data["base"], data["availability"]
    if a.kind == "full":
        meta = load(a.out / "recapture.json")
        path = a.out / "ridge.safetensors"
        if meta["features"] != digest(path) or meta["manifest"] != digest(
            a.poses / "through-reextracted-6744.json"
        ):
            raise ValueError("unverified inputs")
        features = load_file(str(path))
        x, c = features["base"], features["availability"]
    fit = ridge(x[t], y, ep[t])
    avail = ridge(c[t], y)
    if a.kind == "agreement":
        from .v12_agreement import predictions

        result, n = predictions(table, fit, x, c, ep, t, v, y)
    else:
        result, n = replay(lambda i: infer(table, fit, avail, x[i], c[i]), v)
    if a.kind in ("local", "full"):
        from .v12_temporal import extend

        extend(
            a,
            root,
            keys,
            t,
            v,
            table,
            y,
            x,
            result,
            n,
            features if a.kind == "full" else None,
        )
    save(root / "predictions.json", packet([keys[i] for i in v], result, n))
    print(
        "done",
        a.kind,
        a.fold,
        len(t),
        len(v),
        len(table["lex"]),
        len(table["pairs"]),
        round(time.monotonic() - start, 2),
        flush=True,
    )


def seal(a):
    _, keys, ep, f, ids = sources(a)
    seals = {}
    for j in range(5):
        root = a.out / f"fold-{j}"
        plan = load(root / "plan.json")
        t = ids[f[ids] != j]
        v = ids[f[ids] == j]
        p = load(root / "predictions.json")
        if (
            plan["kind"] != a.kind
            or plan["protocol"] != contract(a.kind)
            or plan["table"] != digest(root / "table.json")
            or plan["train"] != sha("".join(keys[i] for i in t).encode())
            or p["keys"] != [keys[i] for i in v]
            or set(ep[t]) & set(ep[v])
        ):
            raise ValueError("fold drift")
        check_predictions(p["modes"], p["budget"])
        seals[str(j)] = digest(root / "predictions.json")
    save(a.out / "seals.json", seals)
    print(a.kind, digest(a.out / "seals.json"))


def transfer(a):
    _, keys, ep, _, _ = sources(a)
    if a.kind != "main" or digest(a.capture / "evidence.json") != CAPTURE:
        raise ValueError("different historical clips")
    root = a.out / "transfer"
    root.mkdir(parents=True, exist_ok=True)
    rows = load(a.capture / "evidence.json")["observations"]
    ext = [q["key"] for q in rows]
    if (
        len(set(ext)) != 78
        or set(ext) & set(keys)
        or {q["episode"] for q in rows} & {sha(e.encode()) for e in ep}
    ):
        raise ValueError("transfer overlap")
    events = load(a.prior / "r11/events.json")
    table, y = targets([events[k] for k in keys], ep)
    data = load_file(str(a.prior / "face11/features.safetensors"))
    fit = ridge(data["base"], y, ep)
    avail = ridge(data["availability"], y)
    state = {**fit, **{"availability_" + k: x for k, x in avail.items()}}
    stamp = record_model(root, state)
    save(root / "table.json", table)
    save(
        root / "model.json",
        {
            "protocol": contract(a.kind),
            "table": digest(root / "table.json"),
            "weights": stamp,
            "version": 12,
            "release": False,
            "training": sha("".join(keys).encode()),
            "capture": CAPTURE,
        },
    )
    seals = {}
    for name, folder in (("archive", "archive"), ("mp4", "pixels11")):
        xs = []
        for q in rows:
            with np.load(
                a.capture / folder / (q["key"] + ".npz"), allow_pickle=False
            ) as file:
                arr = file["x"][:, :505].copy()
            if sha(arr.tobytes()) != q[name + "_505_sha"]:
                raise ValueError("pose drift")
            xs.append(arr)
        z = matrix(xs)
        result, n = replay(
            lambda i, z=z: infer(table, fit, avail, z["real"][i], z["availability"][i]),
            np.arange(len(xs)),
        )
        path = root / (name + ".json")
        save(path, packet(ext, result, n))
        seals[name] = digest(path)
    save(root / "seals.json", seals)
    print("transfer", seals, flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--kind", choices=("main", "local", "full", "agreement"), default="main"
    )
    p.add_argument("--poses", type=Path, default=Path("pose12"))
    return p


def main():
    p = parser()
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--fold", type=int, choices=range(5))
    action.add_argument("--capture", type=Path)
    action.add_argument("--seal", action="store_true")
    a = p.parse_args()
    if a.seal:
        seal(a)
    elif a.capture:
        transfer(a)
    else:
        fold(a)


if __name__ == "__main__":
    main()
