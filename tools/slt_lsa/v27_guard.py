"""Audit locked V27 research outputs. Never fit, select or serve a model."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from . import v27b
from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v26_data import RESEARCH, ROUTES, verify
from .v27 import KINDS
from .v27_apn import common_prefix
from .v27_data import DATA, HELD, PROTOCOL, SCORE, inputs, split
from .v27_model import best, score

SEALS = {
    "cn": "ac72c38d349157749f29a34fde2b31e8cc1ff0c4fa5876222b88a2ca3ed86ed2",
    "apn": "9309569aae1a272bdaf4f6fdd365552d8bc88838d5a55fc03e801670c16446b6",
    "fresh": "a4e08affcc2b23cbb4eac4bde7b0553b6af3a63a3088f13600b35e9482cd57d4",
}
CONTROLS = {"blank", "static", "reverse", "mix"}
BASE = (set(KINDS) - {"motion"}) | CONTROLS | {"memory", "words", "prior", "always"}
COMPOSED = {"compose", "compose_always"} | {"compose_" + c for c in CONTROLS}


FRESH_KINDS = ("align", "unordered", "mask", "duration")
FRESH = {
    "local",
    "wide",
    "words",
    "mask",
    "duration",
    "unordered",
    "ungated",
    "reverse",
    "shuffle",
    "static",
    "swap",
    "blank",
}


def check_data(rows, views, seconds):
    """Check both extractions, file separation and the original source clocks."""
    verify(set(views) == set(ROUTES) and set(rows) == set(seconds), "input coverage")
    for route in ROUTES:
        verify(set(views[route]) == set(rows), "incomplete route")
        for x in views[route].values():
            verify(
                x.shape == (32, 505) and x.dtype == np.float16 and np.isfinite(x).all(),
                "bad input",
            )
    files = defaultdict(list)
    for k, r in rows.items():
        a, b = r["frames"]
        verify(
            0 <= a < b and b - a >= 32 and seconds[k] == (b - a) / r["fps"],
            "invalid duration",
        )
        verify(r["job"] in ("", "a", "b"), "invalid task")
        files[r["file"]].append((a, b, r["group"]))
    for times in files.values():
        for (a, b, g), (c, d, h) in combinations(times, 2):
            verify(
                g == h and (b <= c or d <= a),
                "file crosses groups or overlapping clips",
            )


def check_panel(pred, trace, keys, bank):
    expected = {"cn": BASE, "apn": BASE | COMPOSED, "fresh": FRESH}[bank]
    verify(set(pred) == expected, "missing control")
    for panel in [trace, *pred.values()]:
        verify(set(panel) == keys, "incomplete query")
        verify(all(set(r) == set(ROUTES) for r in panel.values()), "missing extraction")
    verify(
        all(
            isinstance(x, str)
            for p in pred.values()
            for r in p.values()
            for x in r.values()
        ),
        "invalid hypothesis",
    )


def check_model(folder, kind, receipt, train, rows, centers):
    """Tie the serialized centers, task indices and word spaces to training only."""
    path = folder / (kind + ".safetensors")
    verify(
        set(receipt) == {"sha", "cfg"} and digest(path) == receipt["sha"],
        "unsealed weights",
    )
    weights = load_file(str(path))
    cfg = receipt["cfg"]
    ids = (
        np.random.default_rng(2702).permutation(train) if kind == "permuted" else train
    )
    positive = [i for i, k in enumerate(ids) if rows[k]["job"]]
    text = [rows[ids[i]]["text"] for i in positive]
    verify(
        cfg["positive_text"] == text and np.array_equal(weights["positive"], positive),
        "foreign labels",
    )
    n = len(ids)
    parts = [
        [rows[ids[i]]["job"], *s.split()] for i, s in zip(positive, text, strict=True)
    ]
    width = max(map(len, parts)) + 1
    vocab = [sorted({p[j] if j < len(p) else "" for p in parts}) for j in range(width)]
    verify(cfg["vocabulary"] == vocab and np.isfinite(cfg["cut"]), "foreign vocabulary")
    verify(
        weights["centers"].dtype == centers.dtype
        and np.array_equal(weights["centers"], centers),
        "foreign centers",
    )
    shapes = {
        "gate": (n + 1, 1),
        "cross": (n,),
        "confidence": (n + 1, 3),
        "positive": (len(positive),),
        "words": (len(positive) + 1, sum(map(len, vocab))),
    }
    if kind == "align":
        shapes.update(scale=(18,), weight=(18,))
    verify(
        all(weights[k].shape == s for k, s in shapes.items()), "invalid weight shape"
    )
    verify(all(np.isfinite(x).all() for x in weights.values()), "nonfinite weight")
    return cfg, {k: weights[k] for k in ("gate", "confidence", "positive", "words")}


def check_readout(record, model):
    """Recompute text and acceptance from the stored visual similarities."""
    cfg, w = model
    g = np.asarray(record["similarities"], dtype=float)
    verify(
        g.shape == (len(w["gate"]) - 1,) and np.isfinite(g).all(), "similarity shape"
    )
    p = g[w["positive"]]
    cats, *words = score(np.r_[p, 1.0] @ w["words"], cfg["vocabulary"])
    text = []
    for row in words:
        token = best(row)
        if not token:
            break
        text.append(token)
    gate = float((np.r_[g, 1.0] @ w["gate"])[0])
    confidence = np.r_[g, 1.0] @ w["confidence"]
    verify(
        record["words"] == " ".join(text)
        and record["nearest"] == cfg["positive_text"][int(p.argmax())]
        and record["job"] == best(cats)
        and record["cut"] == cfg["cut"]
        and record["open"] is (gate >= cfg["cut"])
        and record["direct"] is bool(confidence[1:].max() > confidence[0])
        and np.allclose(
            [gate, cats["a"] - cats["b"], max(cats.values())],
            [record["gate"], record["margin"], record["confidence"]],
            atol=1e-12,
            rtol=1e-12,
        ),
        "readout disagrees with weights",
    )


def check_output(log, text, models, composed):
    verify(
        set(log) == set(KINDS) | CONTROLS | ({"compose"} if composed else set()),
        "trace fields",
    )
    for key in set(KINDS) | CONTROLS:
        record = log[key]
        check_readout(record, models["align" if key in CONTROLS else key])
        label = "words" if key == "motion" else key
        verify(
            text[label] == (record["words"] if record["open"] else ""), "gate bypass"
        )
    r = log["align"]
    verify(
        text["always"] == r["words"]
        and text["memory"] == (r["nearest"] if r["open"] else "")
        and text["prior"] == (r["words"] if r["direct"] else ""),
        "incorrect baseline",
    )
    if composed:
        verify(
            text["compose"] == (text["compose_always"] if r["open"] else ""),
            "composition bypass",
        )
        for c in CONTROLS:
            verify(
                log[c]["open"] or text["compose_" + c] == "",
                "composition control bypass",
            )


def check_composition(receipt, train, rows):
    anchors = defaultdict(list)
    for i, k in enumerate(train):
        label = rows[k]["mention"]
        if label:
            anchors[label].append(i)
    prefix = common_prefix([rows[k]["text"] for k in train if rows[k]["job"] == "a"])
    verify(
        receipt["prefix"] == prefix and receipt["anchors"] == anchors,
        "wrong composition support",
    )
    verify(
        set(receipt["background"]) == set(anchors)
        and len(receipt["scales"]) == 6
        and min(receipt["scales"]) > 0,
        "wrong composition scales",
    )
    keys = {str(i) for indices in anchors.values() for i in indices}
    maps = receipt["salience"]
    verify(
        set(maps) == keys
        and all(len(q) == 75 and np.isfinite(q).all() for q in maps.values()),
        "invalid salience",
    )


def check_place(place, train, rows):
    """Rebuild both destination lists without examining the held-out guides."""
    training = [rows[k] for k in train]
    labels = {
        str(i): r["mention"] for i, r in enumerate(training) if r.get("lexical_support")
    }
    closes = {str(i): r["text"] for i, r in enumerate(training) if r["job"] == "b"}
    greetings = [r["text"] for r in training if r["job"] == "a"]
    ids = [
        int(i)
        for i, label in labels.items()
        if not any(label in s.replace(" al ", " a el ") for s in greetings)
    ]
    verify(
        len(set(labels.values())) == len(labels) == 3
        and len(ids) == 2
        and place["ids"] == ids
        and place["labels"] == labels
        and place["frame"] == v27b.prefix(greetings)
        and place["closing"] == closes,
        "unexpected lexical support",
    )
    scale = np.asarray(place["scale"])
    baseline = place["baseline"]
    verify(
        scale.shape == (6,)
        and np.isfinite(scale).all()
        and min(scale) > 0
        and baseline.keys() == labels.keys()
        and all(
            np.shape(v) == (75,) and np.isfinite(v).all() for v in baseline.values()
        ),
        "invalid destination parameters",
    )


def check_fresh(log, text, meta):
    verify(set(log) == FRESH, "missing trace")
    place = meta["place"]
    labels = place["labels"]
    names = [labels[str(i)] for i in place["ids"]]
    for k, d in log.items():
        cfg = meta[k if k in FRESH_KINDS else "align"]["cfg"]
        scores = d["scores"]
        options = list(labels.values()) if k == "wide" else names
        if k == "swap":
            options = names[::-1]
        verify(
            set(scores) == set(options)
            and np.isfinite(list(scores.values())).all()
            and d["name"] == max(options, key=scores.get),
            "destination decision",
        )
        verify(
            np.isfinite([d["gate"], d["margin"]]).all()
            and d["cut"] == cfg["cut"]
            and d["open"] is (k == "ungated" or d["gate"] >= d["cut"])
            and d["job"] == ("a" if d["margin"] >= 0 else "b")
            and isinstance(d["raw"], str),
            "invalid decision",
        )
        verify(
            d["said"] == text[k] and d["said"] == (d["raw"] if d["open"] else ""),
            "fresh output",
        )
        if k == "words":
            vocab = cfg["vocabulary"][1:]
            tokens = [*d["raw"].split(), ""]
            verify(
                len(tokens) <= len(vocab)
                and all(w in vocab[i] for i, w in enumerate(tokens)),
                "unknown token",
            )
        elif d["job"] == "a":
            verify(
                d["raw"] == v27b.combine(place["frame"], d["name"]), "wrong greeting"
            )
        else:
            verify(d["raw"] in place["closing"].values(), "unknown closing")
    local = log["local"]
    verify(
        log["ungated"] == dict(local, open=True, said=local["raw"])
        and log["words"]["scores"] == local["scores"]
        and all(log["wide"]["scores"][x] == local["scores"][x] for x in names)
        and all(
            log["swap"]["scores"][x] == local["scores"][y]
            for x, y in zip(names, names[::-1], strict=True)
        ),
        "invalid controls",
    )


def counts(rows, panel):
    groups = defaultdict(list)
    false = 0
    greetings = both = 0
    for k, values in panel.items():
        row = rows[k]
        if row["job"]:
            correct = all(s == row["text"] for s in values.values())
            groups[row["group"]].append(correct)
            greetings += int(correct and row["job"] == "a")
            both += int(all(values.values()))
        else:
            false += int(any(values.values()))
    verify(groups and all(len(q) == 2 for q in groups.values()), "incomplete pair")
    return {
        "exact": sum(map(sum, groups.values())),
        "pairs": sum(map(all, groups.values())),
        "false_emissions": false,
        "greetings": greetings,
        "positive_emitted_both": both,
    }


def audit(root, out, bank):
    folder = out if bank == "cn" else out / bank
    seal = read(folder / "seal.json", SEALS[bank])
    verify(
        set(seal) == {"lock", "release", "records"}
        and seal["release"] is False
        and set(seal["records"]) == {"pred", "trace"},
        "invalid seal",
    )
    lock = read(folder / "lock.json", seal["lock"])
    verify(lock["release"] is False, "research only")
    if bank == "fresh":
        rows, views, seconds = v27b.inputs(root)
        held = (v27b.HELD,)
        verify(
            not {r["group"] for r in rows.values()}.intersection(HELD["apn"][0]),
            "reopened APN reserve",
        )
        verify(
            lock["data"] == digest(root / "lab27/fresh.json")
            and lock["protocol"] == digest(RESEARCH / "SLT_V27B_PROTOCOL.md"),
            "fresh protocol",
        )
    else:
        rows, views, seconds, _ = inputs(root, bank)
        held = HELD[bank]
        verify(
            lock["data"] == DATA[bank]
            and lock["protocol"] == PROTOCOL
            and lock["score"] == SCORE,
            "protocol",
        )
    check_data(rows, views, seconds)
    pred = read(folder / "pred.json", seal["records"]["pred"])
    trace = read(folder / "trace.json", seal["records"]["trace"])
    verify(set(lock["folds"]) == {"-".join(q) for q in held}, "wrong folds")
    keys = {k for k, r in rows.items() if any(r["group"] in q for q in held)}
    check_panel(pred, trace, keys, bank)
    kinds = FRESH_KINDS if bank == "fresh" else KINDS
    extra = {"cn": set(), "apn": {"compose"}, "fresh": {"place"}}[bank]
    for excluded in held:
        fold = "-".join(excluded)
        receipt = lock["folds"][fold]
        train, query = split(rows, excluded)
        verify(receipt["train"] == train and receipt["query"] == query, "wrong split")
        meta = receipt["models"]
        verify(
            set(meta) == set(kinds) | extra,
            "missing model",
        )
        if bank == "apn":
            check_composition(meta["compose"], train, rows)
        if bank == "fresh":
            check_place(meta["place"], train, rows)
            verify(
                len(train) == 59
                and len(query) == 14
                and sum(bool(rows[k]["job"]) for k in query) == 4
                and sum(bool(rows[k]["mention"]) for k in query if not rows[k]["job"])
                == 4,
                "fresh coverage",
            )
        centers = np.stack([views["fixed"][k] for k in train])
        models = {
            kind: check_model(folder / fold, kind, meta[kind], train, rows, centers)
            for kind in kinds
        }
        for k in query:
            for tag in ROUTES:
                text = {m: p[k][tag] for m, p in pred.items()}
                if bank == "fresh":
                    check_fresh(trace[k][tag], text, meta)
                else:
                    check_output(trace[k][tag], text, models, bank == "apn")
    return {
        "seal": SEALS[bank],
        "queries": len(keys),
        "positives": sum(bool(rows[k]["job"]) for k in keys),
        "strict": {k: counts(rows, p) for k, p in pred.items()},
    }


def guard(root, out):
    root, out = Path(root), Path(out)
    banks = {key: audit(root, out, key) for key in SEALS}
    decision = {
        "banks": banks,
        "release": False,
        "promotion": False,
        "human_validation": False,
        "subtitle": None,
    }
    print(save(out / "decision.json", decision))
