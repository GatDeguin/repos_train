"""Exploratory second experiment, after the primary panel was scored."""

import argparse
import itertools
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v17_train import cohort, pose
from .v19 import compare, fit, fold_id, route, training
from .v19_base import RULE, inventory
from .v19_model import BASE, Encoder, apply, attributes, objective
from .v19_score import confusion, triads

EXTRA = "2425ef542092b142753f2352976fdea731238bdca42a60861e168f89e7751a52"
STAMP = "5579f2c0454c51048cbee134678702f0bff3a448b8683ea54019af4e27cac82a"
VARIANTS = ("hybrid", "content")


def combined(a, b):
    v = a["v18"]
    mid = len(v) // 2
    return np.concatenate(
        [
            attributes(a["v19"], b["v19"]),
            attributes(v, b["v18"]),
            attributes(v[mid:], b["v18"][mid:]),
        ]
    )


def learn_mix(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    width = (x.shape[1] - 56) // 2
    if (
        width != 384
        or x.shape != (len(y), 56 + width * 2)
        or set(y) != {0, 1}
        or not np.isfinite(x).all()
    ):
        raise ValueError("wrong feature panel")
    sd = x.std(0)
    scale = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 1e-7)
    scale[56:] *= np.sqrt(56 / width)
    z = x * scale
    center = z.mean(0)
    weights = 0.5 / np.bincount(y.astype(int))[y.astype(int)]
    fit_result = minimize(
        objective,
        np.zeros(len(center) + 1),
        args=(z - center, y, weights),
        method="L-BFGS-B",
        bounds=[(0.0, None)] * len(center) + [(None, None)],
        jac=True,
        options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not fit_result.success:
        raise ValueError("fit did not converge")
    w = fit_result.x[:-1]
    return {
        "coef": (w * scale).tolist(),
        "threshold": float(center @ w - fit_result.x[-1]),
        "loss": float(fit_result.fun),
    }


def make(plan, rows, encoded, ex):
    main = training(plan, rows, ex)
    topic = [
        i
        for i, p in enumerate(plan)
        if p["panel"] == "topic"
        and all(
            rows[p[t]]["episode"] not in ex and rows[p[t]]["split"] == "train"
            for t in ("a", "b")
        )
    ]
    cards = {}
    for name, ix in zip(VARIANTS, [main, main + topic], strict=True):
        x = [combined(encoded[plan[i]["a"]], encoded[plan[i]["b"]]) for i in ix]
        y = [int(not plan[i]["same"]) for i in ix]
        cards[name] = learn_mix(x, y)
    return {"main": main, "topic": topic, "models": cards}


def predict(a, b, w):
    x = combined(a, b)
    return {m: apply(x, w["models"][m]) for m in VARIANTS}


def additional(root, model, rows, native):
    out = {}
    for c in rows:
        k = c["key"]
        folder = Path("transfer19") if native else Path(c["area"]) / "x"
        with np.load(root / folder / (k + ".npz"), allow_pickle=False) as f:
            x = f["x"]
        import hashlib

        if (
            hashlib.sha256(x.tobytes()).hexdigest() != c["native" if native else "pose"]
            or len(x) != c["samples"]
        ):
            raise ValueError("mismatched supplementary data")
        out[c["idx"]] = model(x)
    return out


def run(root):
    if digest(RULE.with_name("SLT_V19_CONTENT.md")) != STAMP:
        raise ValueError("wrong protocol")
    clips, plan, near = inventory(root)
    rows = {c["idx"]: c for c in clips}
    model = Encoder(root)
    bank = route(model, root, rows, False, False)
    native = route(model, root, rows, True, False)
    out = root / "r19"
    extra = verified_json(root / "transfer19/data.json", EXTRA)
    reserve = {r["episode"] for r in extra}
    aux = {
        v["episode"] for tag in ("train", "dev") for t in near[tag] for v in t["views"]
    }
    original = cohort(root)["clips"]
    prior = verified_json(out / "base.json", BASE)
    if len(reserve) != 4 or any(
        original[i]["episode"] in reserve | aux for i in prior["train"]
    ):
        raise ValueError("exposed recording")
    folds = {}
    predictions = {"archive": [], "native": []}
    for p in plan:
        a, b = p["a"], p["b"]
        ex = {rows[a]["episode"], rows[b]["episode"]}
        key = fold_id(ex)
        if key not in folds:
            folds[key] = make(plan, rows, bank, ex)
        for tag, data in [("archive", bank), ("native", native)]:
            predictions[tag].append(
                {**p, "fold": key, **predict(data[a], data[b], folds[key])}
            )
    fw = make(plan, rows, bank, reserve)
    basic = fit(plan, bank, training(plan, rows, reserve))
    trio = make(plan, rows, bank, aux)
    save(
        out / "content_weights.json",
        {
            "protocol": STAMP,
            "code": digest(Path(__file__)),
            "folds": folds,
            "extra": fw,
            "base_extra": basic,
            "triads": trio,
            "release": False,
        },
    )
    listing = []
    for tag in ("train", "dev"):
        source = cohort(root, tag == "dev")["clips"]
        for t in near[tag]:
            arr = []
            for v in t["views"]:
                r = source[v["index"]]
                if r["key"] != v["key"]:
                    raise ValueError("trio drift")
                lo, hi = v["span"]
                arr.append(model(pose(root, r, tag == "dev")[lo:hi]))
            a, b, c = arr
            listing.append(
                {
                    "topic": t["topic"],
                    "tag": tag,
                    "close": predict(a, b, trio),
                    "other": predict(a, c, trio),
                }
            )
    results = {}
    for tag, vals in predictions.items():
        summary = {}
        for m in VARIANTS:
            main = [r for r in vals if r["panel"] == "main"]
            summary[m] = {
                "main": confusion(
                    [r["same"] for r in main], [r[m]["same"] for r in main]
                ),
                "topic": [not r[m]["same"] for r in vals if r["panel"] == "topic"],
            }
        print(tag, summary, flush=True)
        support = additional(root, model, extra, tag == "native")
        test = []
        for x, y in itertools.combinations(extra, 2):
            a, b = x["idx"], y["idx"]
            u, v = support[a], support[b]
            base_values = compare(u, v, basic)
            test.append(
                {
                    "a": a,
                    "b": b,
                    "same": x["bye"] == y["bye"],
                    **{k: v for k, v in base_values.items() if not k.startswith("old")},
                    **predict(u, v, fw),
                }
            )
        metrics = {
            m: confusion([r["same"] for r in test], [r[m]["same"] for r in test])
            for m in test[0]
            if m not in ("a", "b", "same")
        }
        print(
            tag, [(k, s["same"], s["changes"]) for k, s in metrics.items()], flush=True
        )
        results[tag] = {"main": summary, "extra": metrics, "test": test, "pairs": vals}
    rank = triads(listing, VARIANTS)
    print(rank)
    passed = all(
        t["extra"]["content"]["balanced"] == 1
        and t["extra"]["duration"]["balanced"] < 1
        for t in results.values()
    )
    save(
        out / "content.json",
        {
            "weights": digest(out / "content_weights.json"),
            "triads": listing,
            "order": rank,
            "panels": results,
            "passed_extra": passed,
            "release": False,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
