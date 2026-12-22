"""Cross-fitted metric on paired video readings, with no subtitles."""

from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

from .v21_data import change, pose, save
from .v22_data import BANK, PLAN, PROTOCOL, data, native
from .v22_features import BLOCKS, CONTROLS, describe, embed, normalize, scaled, starts


def distances(a, b):
    return np.stack([cdist(a[k], b[k], "sqeuclidean") for k in BLOCKS], axis=-1)


def metric(items):
    # Each training group has equal weight. Hard negatives differ by 1-10 ticks.
    counts = Counter(item[0] for item in items)
    batches = []
    rates = []
    for group, ix, a, b in items:
        indices = ix[:, None] + np.array([0, -1, 1, -2, 2, -3, 3, -6, 6, -10, 10])
        valid = (indices >= 0) & (indices < len(b["v17"]))
        d = distances(a, b)[
            np.arange(len(ix))[:, None], indices.clip(0, len(b["v17"]) - 1)
        ]
        batches.append(((d - d[:, :1]) / 0.025, valid))
        rates.extend([1 / (len(counts) * counts[group] * len(ix))] * len(ix))
    mat, valid = map(np.concatenate, zip(*batches, strict=True))
    rates = np.array(rates)

    def objective(w):
        scores = np.where(valid, -mat @ w, -np.inf)
        cost = logsumexp(scores, axis=1)
        p = np.exp(scores - cost[:, None])
        grad = -np.einsum("n,nk,nkd->d", rates, p, mat)
        return rates @ cost + 5e-5 * (w @ w), grad + 1e-4 * w

    init = np.ones(len(BLOCKS))
    res = minimize(
        objective, init, method="L-BFGS-B", jac=True, bounds=[(0, None)] * len(init)
    )
    if not res.success or res.x.sum() <= 0:
        raise ValueError(res.message)
    return res.x, {
        "before": float(objective(init)[0]),
        "after": float(res.fun),
        "iterations": int(res.nit),
        "groups": len(counts),
        "pairs": len(items),
    }


def predict(a, b, weights, controls=False):
    d = distances(a, b)
    pred = {"v22": (d @ weights).argmin(1).tolist()}
    if controls:
        pred.update(
            v17=d[:, :, 0].argmin(1).tolist(), equal=d.mean(2).argmin(1).tolist()
        )
        for k in CONTROLS:
            pred[k] = cdist(a[k], b[k], "sqeuclidean").argmin(1).tolist()
    return pred


def compare(rows, records):
    summaries = defaultdict(list)
    for d in records.values():
        truth = np.asarray(d["starts"])
        summaries[rows[d["i"]]["group"]].append(
            {
                k: 0.0 if d["warning"] else float(np.mean(truth == v))
                for k, v in d["predictions"].items()
            }
        )
    means = {
        k: np.array([np.mean([r[k] for r in group]) for group in summaries.values()])
        for k in next(iter(records.values()))["predictions"]
    }
    boot = np.random.default_rng(2221).integers(
        len(summaries), size=(5000, len(summaries))
    )
    q = {
        k: np.percentile((means["v22"] - v)[boot].mean(1), [2.5, 97.5]).tolist()
        for k, v in means.items()
        if k != "v22"
    }
    scores = {k: float(v.mean()) for k, v in means.items()}
    passes = (
        q["v17"][0] > 0
        and all(scores["v22"] > scores[k] for k in (*CONTROLS, "reverse"))
        and scores["v22"] > scores["shuffle"] + 0.1
    )
    return {
        "eligible": passes,
        "weight_gain": q["equal"][0] > 0,
        "groups": len(summaries),
        "exact": scores,
        "delta_ci": q,
    }


def dump(path, **kwargs):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            if set(old) != set(kwargs) or any(
                not np.array_equal(old[k], v) for k, v in kwargs.items()
            ):
                raise ValueError("changed features")
    else:
        np.savez_compressed(path, **kwargs)


def align(root, out):
    rows, bank = data(root)
    archive = [pose(root, r) for r in rows]
    raw = [describe(x) for x in archive]
    views = {k: native(root, k, t) for k, t in bank.items()}
    dense = {k: describe(x, step=1) for k, x in views.items()}
    models = {}
    records = {}
    for fold in range(5):
        stats = normalize(
            [a for r, a in zip(rows, raw, strict=True) if r["fold"] != fold]
        )
        examples = []
        train = []
        for k, t in bank.items():
            i = t["i"]
            r = rows[i]
            if r["fold"] != fold and not t["warning"]:
                train.append(i)
                examples.append(
                    (
                        r["group"],
                        starts(len(archive[i])),
                        scaled(raw[i], stats),
                        scaled(dense[k], stats),
                    )
                )
        w, summary = metric(examples)
        models[fold] = {
            "train": train,
            "blocks": list(BLOCKS),
            "weights": w.tolist(),
            "fit": summary,
            "stats": {k: [a.tolist(), b.tolist()] for k, (a, b) in stats.items()},
        }
        print("fit", fold, summary, flush=True)
        for k, t in bank.items():
            i = t["i"]
            if rows[i]["fold"] != fold:
                continue
            a = scaled(raw[i], stats)
            b = scaled(dense[k], stats)
            pred = predict(a, b, w, True)
            for mode in ["reverse", "shuffle"]:
                c = scaled(describe(change(views[k], mode), step=1), stats)
                pred[mode] = predict(a, c, w)["v22"]
            other = predict(scaled(describe(archive[i], warp=True), stats), b, w, True)
            pred.update(warp=other["v22"], warp17=other["v17"])
            records[k] = {
                "i": i,
                "fold": fold,
                "warning": t["warning"],
                "starts": starts(len(archive[i])).tolist(),
                "predictions": pred,
            }
    if set(records) != set(bank):
        raise ValueError("partial panel")
    a = save(out / "alignment.json", records)
    m = save(out / "metric.json", models)
    result = compare(rows, records)
    print(result, flush=True)
    return save(
        out / "visual.json",
        dict(alignment=a, model=m, protocol=PROTOCOL, plan=PLAN, bank=BANK, **result),
    )


def params(model):
    if model["blocks"] != list(BLOCKS):
        raise ValueError("block order")
    return {k: np.asarray(v, dtype="f") for k, v in model["stats"].items()}, model[
        "weights"
    ]


def projection():
    width = sum([432, 32, 28, 116, 128, 112, 464, 112, 98, 406])
    return np.random.default_rng(2203).standard_normal((width, 160)).astype("f")


def vector(x, model, proj):
    stats, w = params(model)
    return embed(scaled(describe(x), stats), w) @ proj


def export(root, out, models):
    rows, _ = data(root)
    tracks = [pose(root, r) for r in rows]
    features = [describe(x) for x in tracks]
    alternatives = {
        k: [describe(change(x, k)) for x in tracks] for k in ["shuffle", "reverse"]
    }
    proj = projection()
    for f in range(5):
        stats, w = params(models[str(f)])
        pooled = defaultdict(list)
        sequences = []
        for i, raw in enumerate(features):
            z = scaled(raw, stats)
            a = embed(z, w)
            sequences.append(a @ proj)
            pooled["v22"].append(a.mean(0))
            for k in ("v17", *CONTROLS):
                pooled[k].append(z[k].mean(0))
            for k, items in alternatives.items():
                pooled[k].append(embed(scaled(items[i], stats), w).mean(0))
        dump(
            out / "features" / f"{f}.npz", **{k: np.array(v) for k, v in pooled.items()}
        )
        dump(
            out / "seq" / f"{f}.npz",
            x=np.concatenate(sequences),
            offsets=np.cumsum([0] + list(map(len, sequences))),
        )
        print("export", f, flush=True)
