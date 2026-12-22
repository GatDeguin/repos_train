"""Train a comparator by held-out episode pair. Offline analysis, no text output."""

import argparse
import json
from pathlib import Path

import numpy as np

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v17_train import cohort, pose
from .v19_base import STAMP, inventory
from .v19_model import BASE, METHODS, NATIVE, Encoder, admission, apply, learn, vector


def code_digest():
    import hashlib

    return hashlib.sha256(
        Path(__file__).read_bytes().split(b"\nWEIGHTS = ")[0]
    ).hexdigest()


def training(plan, rows, excluded):
    return [
        i
        for i, p in enumerate(plan)
        if p["panel"] == "main"
        and all(
            rows[p[t]]["split"] == "train" and rows[p[t]]["episode"] not in excluded
            for t in ("a", "b")
        )
    ]


def fit(plan, encoded, ix):
    target = np.array([int(not plan[i]["same"]) for i in ix])
    cards = {}
    for name in METHODS:
        if name == "shuffle":
            continue
        x = [vector(encoded[plan[i]["a"]], encoded[plan[i]["b"]], name) for i in ix]
        y = (
            np.random.default_rng(19019).permutation(target)
            if name == "random"
            else target
        )
        cards[name] = learn(x, y, name == "uniform")
    return {"train": ix, "cards": cards}


def compare(a, b, fold):
    return {
        m: apply(vector(a, b, m), fold["cards"]["v19" if m == "shuffle" else m])
        for m in METHODS
    }


def fold_id(episodes):
    return "+".join(sorted(episodes))


def route(model, root, rows, native, strict):
    return {
        idx: model(admission(root, row, native, strict)) for idx, row in rows.items()
    }


def transfer(root, near, model, card):
    result = []
    for tag in ("train", "dev"):
        ds = cohort(root, tag == "dev")["clips"]
        for group in near[tag]:
            encoded = []
            for v in group["views"]:
                r = ds[v["index"]]
                if r["key"] != v["key"] or r["episode"] != v["episode"]:
                    raise ValueError("trio drift")
                i, j = v["span"]
                encoded.append(model(pose(root, r, tag == "dev")[i:j]))
            a, b, c = encoded
            close, other = compare(a, b, card), compare(a, c, card)
            result.append(
                {
                    "tag": tag,
                    "topic": group["topic"],
                    "same_episode": group["same_episode"],
                    "close": close,
                    "other": other,
                }
            )
    return result


def run(root):
    clips, plan, near = inventory(root)
    rows = {c["idx"]: c for c in clips}
    model = Encoder(root)
    archive = route(model, root, rows, False, False)
    out = root / "r19"
    folds = {}
    allocation = []
    for p in plan:
        excluded = {rows[p[t]]["episode"] for t in ("a", "b")}
        if len(excluded) != 2:
            raise ValueError("same episode")
        k = fold_id(excluded)
        if k not in folds:
            folds[k] = fit(plan, archive, training(plan, rows, excluded))
        allocation.append(k)
    reserve = {
        v["episode"] for tag in ("train", "dev") for q in near[tag] for v in q["views"]
    }
    card = fit(plan, archive, training(plan, rows, reserve))
    save(
        out / "weights.json",
        {
            "protocol": STAMP,
            "base": BASE,
            "code": code_digest(),
            "model": digest(Path(__file__).with_name("v19_model.py")),
            "folds": folds,
            "transfer": card,
            "release": False,
        },
    )
    print("weights", len(folds), digest(out / "weights.json"), flush=True)
    for name, native, strict in (
        ("pairs", False, False),
        ("native", True, False),
        ("clock", False, True),
        ("native_clock", True, True),
    ):
        data = archive if name == "pairs" else route(model, root, rows, native, strict)
        results = []
        for p, k in zip(plan, allocation, strict=True):
            values = compare(data[p["a"]], data[p["b"]], folds[k])
            results.append({**p, "fold": k, **values})
        path = out / (name + ".json")
        save(path, results)
        print(name, digest(path), flush=True)
    save(out / "triads.json", transfer(root, near, model, card))
    seal = {
        "native": NATIVE,
        "protocol": STAMP,
        "files": {
            k: digest(out / (k + ".json"))
            for k in ("weights", "pairs", "native", "clock", "native_clock", "triads")
        },
        "release": False,
    }
    save(out / "seal.json", seal)
    print(digest(out / "seal.json"))


def inspect(root, a, b, native=False):
    clips, plan, _ = inventory(root)
    rows = {c["idx"]: c for c in clips}
    if a not in rows or b not in rows or rows[a]["episode"] == rows[b]["episode"]:
        raise ValueError("two reviewed takes from different episodes required")
    weights = verified_json(root / "r19/weights.json", WEIGHTS)
    eps = {rows[i]["episode"] for i in (a, b)}
    f = weights["folds"].get(fold_id(eps))
    if not f or f["train"] != training(plan, rows, eps):
        raise ValueError("unsupported or contaminated pair")
    model = Encoder(root)
    x, y = [model(admission(root, rows[i], native)) for i in (a, b)]
    return {
        "a": a,
        "b": b,
        "native": native,
        "comparisons": compare(x, y, f),
        "meaning_verified": False,
        "release": False,
        "text": None,
    }


WEIGHTS = "4f1c977bb47112112b32420ca80f2191445ce59803efb4b2e6a7abeba3d8467f"
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--pair", nargs=2, type=int)
    p.add_argument("--native", action="store_true")
    ns = p.parse_args()
    if ns.pair:
        print(json.dumps(inspect(ns.root, *ns.pair, ns.native), allow_nan=False))
    elif ns.native:
        p.error("native requires --pair")
    else:
        run(ns.root)
