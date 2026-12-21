"""Secondary, predeclared test of directed movement. Does not select the primary model."""

import argparse
from pathlib import Path

import numpy as np

from .transfer import digest
from .v9_data import save
from .v10 import transform
from .v13_data import AXES, verified_json
from .v13_model import permute
from .v13_score import binary, boot, both, rank, win
from .v13_signal import signal
from .v13_train import split
from .v14_data import RULE, load_pose, read
from .v14_model import LAGS, _features, load_model, train
from .v14_score import bin_boot, join
from .v14_train import projected

PROTOCOL = RULE.with_name("SLT_V14_DIRECTION.md")


def signed(y, valid):
    """The complete descriptor is odd under reversal, including the mask."""
    y = np.asarray(y, float)
    missed = np.vstack(
        [np.zeros(y.shape[1], int), np.cumsum(~np.broadcast_to(valid, y.shape), axis=0)]
    )
    out = []
    for lag in LAGS:
        mask = missed[lag + 1 :] == missed[: -(lag + 1)]
        delta = np.where(mask, y[lag:] - y[:-lag], 0.0)
        n = np.maximum(1, mask.sum(0))
        phase = np.sign(np.arange(len(delta)) - (len(delta) - 1) / 2)[:, None]
        out.extend(
            [
                delta.sum(0) / n,
                (delta * abs(delta)).sum(0) / n,
                (phase * abs(delta)).sum(0) / n,
            ]
        )
    return np.concatenate(out)


def arrow(x):
    v = signal(x)
    q = v["quality"]
    h = (q[:, 0] == 1) & (x[:, 404:409] == 1).all(1)
    f = (q[:, 4] == 1) & (
        np.linalg.norm(x[:, 168:170].astype(float) - x[:, 132:134], axis=1) > 0.01
    )
    blocks = [
        signed(v["head"][:, :6], h[:, None]),
        signed(v["face"][:, :11], f[:, None]),
    ]
    for j in (0, 1):
        selected = [14 * j + i for i in (0, 1, 6, 7)]
        blocks.append(
            signed(
                v["hands"][:, selected], ((q[:, 5 + j] == 1) & (q[:, 0] == 1))[:, None]
            )
        )
    return np.concatenate(blocks)


def assemble(xs):
    cols = {"forward": [], "reverse": [], "shuffle": [], "static": [], "blank": []}
    for x in xs:
        for k, seq in cols.items():
            u = transform(x, k if k != "forward" else "real")
            z, weight = _features(u)
            d = arrow(u)
            seq.append(np.r_[z, d])
    a = {k: np.stack(seq) for k, seq in cols.items()}
    width = len(weight)
    if not np.allclose(
        a["forward"][:, :width], a["reverse"][:, :width], rtol=0, atol=1e-10
    ) or not np.allclose(
        a["forward"][:, width:], -a["reverse"][:, width:], rtol=0, atol=1e-10
    ):
        raise ValueError("temporal parity failed")
    return a, np.r_[weight, np.full(len(d), np.sqrt(len(d)))], width


def measure(rows, idx, axis, raw):
    group = np.array([r["group"] for r in rows])
    y = np.array([r["y"][axis] for r in rows])
    g = group[idx[:, 0]]
    raw = {k: v[:, axis] for k, v in raw.items()}
    scores = {
        **raw,
        **{
            name: np.array([r["scores"][name][axis] for r in rows])
            for name in ("v13", "v14")
        },
    }
    w = {k: win(x, idx) for k, x in scores.items()}
    pred = {k: x > 0 for k, x in scores.items()}
    a, b = pred["forward"], pred["reverse"]
    fixed = (a != b) & (y >= 0)
    changes = {
        "corrected": int((fixed & (a == y)).sum()),
        "damaged": int((fixed & (b == y)).sum()),
    }
    results = {
        k: {"binary": binary(y, p), "rank": rank(w[k]), "pair": both(p, idx)}
        for k, p in pred.items()
    }
    ba = {k: bin_boot(y, a, p, group) for k, p in pred.items() if k != "forward"}
    delta = boot(g, {k: w["forward"] - z for k, z in w.items() if k != "forward"})
    gates = {
        "support": len(idx) >= 100 and len(set(g)) >= 10,
        "both": results["forward"]["pair"]["both"] >= results["v14"]["pair"]["both"],
        "positive": all(
            ba[k]["interval"][0] > 0
            and delta[k]["interval"][0] > 0
            and results["forward"]["binary"]["ba"] > results[k]["binary"]["ba"]
            and delta[k]["estimate"] > 0
            for k in ("v14", "reverse")
        ),
    }
    return {
        "metrics": results,
        "changes": changes,
        "delta_ba": ba,
        "delta_rank": delta,
        "groups": len(set(g)),
        "gates": gates,
        "passes": all(gates.values()),
    }


def run(work, prior, out, check):
    root = out / "direction"
    root.mkdir(exist_ok=True)
    stamp = read(out / "seal.json")["data"]
    meta = verified_json(out / "data.json", stamp)
    if meta["protocol"] != digest(RULE) or meta["review"] != digest(
        work / "review.json"
    ):
        raise ValueError("unverified cohort")
    rows = meta["clips"]
    part = {"fold": [r["fold"] for r in rows], "groups": [r["group"] for r in rows]}
    ep = np.array([r["episode"] for r in rows])
    y = np.array([r["y"] for r in rows])
    xs = [
        load_pose(work / "x" / (r["key"] + ".npz"), r["key"], r["pose"]) for r in rows
    ]
    x, norm, width = assemble(xs)
    values = {k: np.full(y.shape, np.nan) for k in (*x.keys(), "neutral", "permuted")}
    state = {}
    for j in range(5):
        t, c, v = split(part, j)
        for name in ("forward", "permuted"):
            path = root / f"{j}-{name}.npz"
            if not check:
                if path.exists():
                    raise FileExistsError(path)
                labels = y.copy()
                if name == "permuted":
                    labels[t] = permute(y[t], ep[t], 1401)
                model = train(x["forward"], labels, t, c, norm)
                np.savez(path, **model)
            m = load_model(path)
            state[path.name] = digest(path)
            if name == "permuted":
                values[name][v] = projected(m, x["forward"][v])
            else:
                for k, mat in x.items():
                    values[k][v] = projected(m, mat[v])
                masked = x["forward"][v].copy()
                masked[:, width:] = m["center"][width:]
                values["neutral"][v] = projected(m, masked)
    save(
        root / "pred.json",
        {
            "keys": [r["key"] for r in rows],
            "scores": {k: np.round(z, 8).tolist() for k, z in values.items()},
        },
    )
    save(
        root / "seal.json",
        {
            "data": stamp,
            "protocol": digest(PROTOCOL),
            "models": state,
            "predictions": digest(root / "pred.json"),
            "release": False,
        },
    )
    joined = join(prior, out)
    pred = {k: np.array(v) for k, v in read(root / "pred.json")["scores"].items()}
    audit = {
        a: measure(joined["clips"], np.array(meta["pairs"][a]), j, pred)
        for j, a in enumerate(AXES)
    }
    save(root / "metrics.json", audit)
    print("secondary", digest(root / "seal.json"), [audit[a]["passes"] for a in AXES])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "prior", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
