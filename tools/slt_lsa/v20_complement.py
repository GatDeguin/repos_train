"""Locked exploratory comparison of local position, movement and domain balance."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
from scipy.special import softmax

from .transfer import digest
from .v9_data import save
from .v14_data import read
from .v19_model import learn as metric
from .v20 import check_segments
from .v20_data import RULE, features, inventory, load
from .v20_model import (
    COUNT,
    WIDTH,
    control,
    interpolate,
    learn,
    shuffled,
    similarity,
    windows,
)
from .v20_pairs import test_quartet, training, vectors
from .v20_time import jobs, report

SUPPLEMENT = "f10e14346c01c9cfa1b691ea6506efc7700bd9c9b157910bac82825bac7e75db"


def banks_for(z):
    pos = z[np.arange(COUNT)[:, None] + np.arange(WIDTH)].mean(1)
    return [windows(z), pos]


def similarities(z, anchors, scale):
    return [
        similarity(x, a, s)
        for x, a, s in zip(banks_for(z), anchors, scale, strict=True)
    ]


def train(bank, ids, y):
    pairs = [banks_for(bank[i]["z"]) for i in ids]
    anchors = [np.concatenate([pair[k][::8] for pair in pairs]) for k in (0, 1)]
    scale = [float(np.median(pdist(a, "sqeuclidean"))) for a in anchors]
    v = [similarities(bank[i]["z"], anchors, scale) for i in ids]
    full = [np.hstack(s).max(0) for s in v]
    local = [s[1].max(0) for s in v]
    return anchors, {
        "train": ids,
        "scale": scale,
        "mix": learn(full, y),
        "position": learn(local, y),
    }


def evaluate(z, anchors, card):
    ss = similarities(z, anchors, card["scale"])
    s = np.hstack(ss)
    terms = s.max(0) * card["mix"]["coef"]
    margin = float(terms.sum() + card["mix"]["bias"])
    curve = softmax(s / 0.05, axis=0) @ terms + card["mix"]["bias"] / COUNT
    if abs(margin - curve.sum()) > 1e-7 or not np.isfinite(margin):
        raise ValueError("invalid mass")
    j = int(np.argmax(curve if margin > 0 else -curve))
    position = float(ss[1].max(0) @ card["position"]["coef"] + card["position"]["bias"])
    return {"margin": margin, "peak": j, "curve": curve.tolist(), "position": position}


def temporal(rows, plan, banks, primary):
    cards = {}
    out = []
    lookup = {(p["fold"], p["idx"]): p for p in primary}
    for key, test, ids in jobs(rows, plan):
        anchors, card = train(banks["archive"], ids, [rows[i]["cue"] for i in ids])
        cards[key] = card
        for i in test:
            r = {"idx": i, "fold": key}
            for tag, bank in banks.items():
                if bank[i] is None:
                    r[tag] = None
                    continue
                z = bank[i]["z"]
                m = evaluate(z, anchors, card)
                peak = m["peak"]
                locked = (
                    [peak, control(z, peak)]
                    if tag == "archive"
                    else r["archive"]["positions"]
                )
                old = lookup[key, i][tag]["margins"]
                margins = {
                    "v20": m["margin"],
                    "global_position": old["posture"],
                    "local_position": m["position"],
                    "motion": old["v20"],
                    "shuffle": evaluate(shuffled(z), anchors, card)["margin"],
                }
                erased = [
                    evaluate(interpolate(z, t), anchors, card)["margin"] for t in locked
                ]
                r[tag] = {
                    "main": m,
                    "margins": margins,
                    "positions": locked,
                    "erased": erased,
                }
            out.append(r)
    stats = report(rows, plan, out)
    # Alias in the generic report applies to the combined classifier only.
    return {
        "cards": cards,
        "records": out,
        "stats": stats,
        "spans": check_segments(rows, out),
        "v20_key_means": "V20-B",
    }


def weights(tr, formula, mode):
    if mode == "quartets":
        return [int(a not in formula) for a, _, _ in tr]
    freq = {
        (label, domain): sum(s == label and (a in formula) == domain for a, _, s in tr)
        for label in (True, False)
        for domain in (True, False)
    }
    if not all(freq.values()):
        raise ValueError("empty training domain")
    return [
        freq[s, a not in formula] // math.gcd(freq[s, True], freq[s, False])
        for a, _, s in tr
    ]


def alternate(rows, plan, banks):
    formula = {i for g in plan["formula"].values() for i in g}
    flagged = {i for g in plan["quartets"][3:5] for i in g}
    bank = banks["archive"]
    output = {}
    for mode in ("balanced", "quartets", "sensitivity"):
        records = []
        for q in plan["quartets"]:
            tr = training(rows, plan, q)
            if mode == "sensitivity":
                tr = [
                    (a, b, s) for a, b, s in tr if a not in flagged and b not in flagged
                ]
            copies = weights(tr, formula, mode)
            v = [vectors(bank[a], bank[b])["v20"] for a, b, _ in tr]
            x = np.repeat(np.array(v), copies, axis=0)
            y = np.repeat([int(not s) for _, _, s in tr], copies)
            card = metric(x, y)
            out = {
                "ids": q,
                "train": [list(t) for t in tr],
                "copies": copies,
                "card": card,
            }
            for tag, b in banks.items():
                out[tag] = test_quartet(q, b, {"v20": card}, ("v20",))
            records.append(out)
        output[mode] = records
    return output


def retry(root, rows, banks):
    b = banks["native"].copy()
    receipts = []
    for i, v in b.items():
        if v is not None:
            continue
        c = rows[i]
        k = c["key"]
        p = root / "retry20"
        meta = read(p / (k + ".json"))
        with np.load(p / (k + ".npz"), allow_pickle=False) as f:
            x = f["x"]
        if (
            meta["idx"] != i
            or meta["source"] != c["video"]
            or meta["pose"] != hashlib.sha256(x.tobytes()).hexdigest()
            or x.shape != (c["samples"], 505)
            or x.dtype != np.float16
            or not np.isfinite(x).all()
        ):
            raise ValueError("wrong retry")
        try:
            b[i] = features(x[c["start"] : c["end"]])
        except ValueError:
            b[i] = None
        if meta["ok"] != (b[i] is not None):
            raise ValueError("status changed")
        receipts.append(meta)
    return b, receipts


def run(root):
    if digest(RULE.with_name("SLT_V20_COMPLEMENT.md")) != SUPPLEMENT:
        raise ValueError("changed supplement")
    rows, plan = inventory(root)
    banks = {"archive": load(root, rows, False), "native": load(root, rows, True)}
    p = root / "r20"
    seal = read(p / "seal.json")
    if digest(p / "time.json") != seal["files"]["time"]:
        raise ValueError("changed time outputs")
    t = temporal(rows, plan, banks, read(p / "time.json"))
    retrybank, receipts = retry(root, rows, banks)
    d = alternate(rows, plan, {**banks, "retry": retrybank})
    save(
        p / "extra.json",
        {
            "protocol": SUPPLEMENT,
            "primary": digest(p / "seal.json"),
            "code": digest(Path(__file__)),
            "time": t,
            "assignments": d,
            "retry": receipts,
            "release": False,
        },
    )
    print(digest(p / "extra.json"))
    for kind in ("topic", "joint", "ep"):
        for tag in banks:
            print(
                kind,
                tag,
                [
                    (key, m["hits"], sum(m["both"]))
                    for key, m in t["stats"][kind][tag].items()
                ],
            )
    for mode, rs in d.items():
        for tag in ("archive", "native", "retry"):
            scores = [r[tag]["results"]["v20"] for r in rs]
            print(
                mode,
                tag,
                "".join(str(int(v["correct"])) for v in scores),
                np.sum([v["hits"] for v in scores], axis=0),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
