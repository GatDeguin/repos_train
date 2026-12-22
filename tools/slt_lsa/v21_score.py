"""Score sealed hypotheses. Never import this module for selection or decoding."""

import runpy
from statistics import mean

import numpy as np

from .transfer import digest
from .v11_surface import WORD, _distance, surface
from .v15_text_score import pair_check, read, rotation
from .v21_data import EXTRA, PLAN, PROTOCOL, ROUTES, labels, plan, save
from .v21_select import CHEAP, f1, words

REFERENCE = "129769a09c74bb44b20edafec40550abeb9e40380c0e518b5693fc795c2b2eaa"
HISTORY = "8cf1bbb8893249e6c7c743b54b1d4cda13504e97dfb2e81030198db7e8f6f3cf"
PANEL = "d07bcea28e0e71019afda04abe680a477d09482292a3001bda349fef6ac05c3d"
EVALUATOR = "9d98bbf48939e4f4855054f709963b31d661902988769162739674c8559e1bce"
CONTROLS = (
    "v15",
    "shuffle",
    "blank",
    "reverse",
    "static",
    "rotation",
    "permuted",
    *CHEAP,
)


def summary(gold, hyp, known, pairs):
    s = surface(gold, hyp, False)
    s["content"] = mean(f1(a, b) for a, b in zip(gold, hyp, strict=True))
    s["distinct"] = len(set(hyp))
    s["copies"] = sum(words(t) in known for t in hyp)
    s["unseen_exact"] = sum(
        words(a) not in known and words(a) == words(b) and bool(WORD.findall(a))
        for a, b in zip(gold, hyp, strict=True)
    )
    s["hyp_words"] = sum(len(WORD.findall(h)) for h in hyp)
    s["bilateral"] = {
        axis: [
            j
            for j, (a, b) in enumerate(ix)
            if pair_check(axis, [gold[a], gold[b]], [hyp[a], hyp[b]])["strict"]
        ]
        for axis, ix in pairs.items()
    }
    return s


def contrast(values, episodes):
    # Ratio of sums within a paired recording bootstrap, equal weight per clip.
    if not values or len(values) != len(episodes):
        raise ValueError("empty or unmatched")
    names = sorted(set(episodes))
    groups = [
        [x for x, e in zip(values, episodes, strict=True) if e == name]
        for name in names
    ]
    n = len(groups)
    sums = np.array([sum(g) for g in groups])
    count = np.array([len(g) for g in groups])
    idx = np.random.default_rng(21500).integers(n, size=(5000, n))
    boot = sums[idx].sum(1) / count[idx].sum(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "mean": mean(values),
        "lo": float(lo),
        "hi": float(hi),
        "groups": n,
        "n": len(values),
        "by_episode": [mean(g) for g in groups],
    }


def gate(s, margins, natural):
    real = s["real"]
    return {
        "complete": real["abstentions"] == 0,
        "improves_wer": real["wer"] < s["v15"]["wer"],
        "visual": all(margins[name]["lo"] > 0 for name in CONTROLS),
        "neg": bool(real["bilateral"]["neg"]),
        "question": bool(real["bilateral"]["question"]),
        "natural_pairs": natural["pairs"]["strict"] > 0,
        "novel_sentence": real["unseen_exact"] > 0,
    }


def stability(rows, a, b):
    groups = sorted({r["episode"] for r in rows})

    def dist(x, y):
        s, t = WORD.findall(x.lower()), WORD.findall(y.lower())
        return _distance(s, t) / max(1, len(s), len(t))

    distances = [
        mean(dist(a[r["key"]], b[r["key"]]) for r in rows if r["episode"] == e)
        for e in groups
    ]
    return {
        "same": sum(a[k] == b[k] for k in a),
        "equal_episode_distance": mean(distances),
        "by_episode": distances,
    }


def checked_output(root, out, seal):
    if (
        seal["protocol"] != PROTOCOL
        or seal["plan"] != PLAN
        or seal["release"] is not False
        or not seal["batch_equivalent"]
    ):
        raise ValueError("invalid output contract")
    frozen = read(out / "frozen.json", seal["models"])
    selection = read(out / "selection.json", frozen["selection"])
    if (
        frozen["protocol"] != PROTOCOL
        or selection["protocol"] != PROTOCOL
        or frozen["models"][frozen["primary"]]["name"] != selection["winner"]
    ):
        raise ValueError("model selection changed")
    inventory = plan(root)
    outputs = {}
    for tag in ROUTES:
        rows = inventory["extra" if "extra" in tag else "dev"]
        current = {}
        for name, stamp in seal["outputs"][tag].items():
            seq = read(out / tag / (name + ".json"), stamp)
            if set(seq) != {r["key"] for r in rows} or any(
                type(v) is not str for v in seq.values()
            ):
                raise ValueError("incomplete response set")
            current[name] = seq
        outputs[tag] = current
    return inventory, outputs


def evaluate(root, out, stamp):
    seal = read(out / "seal.json", stamp)
    data, packets = checked_output(root, out, seal)
    history = read(root / "history21/seal.json", HISTORY)
    past = read(root / "held15/data.json", PANEL)
    if [r["key"] for r in past["clips"]] != [r["key"] for r in data["dev"]]:
        raise ValueError("pair indexing")
    known = {words(t) for t in labels(root, data["fit"])}
    evaluation = root / "contrasts21/evaluate.py"
    if digest(evaluation) != EVALUATOR:
        raise ValueError("natural contrasts changed")
    checker = runpy.run_path(str(evaluation))
    contrast_plan = checker["load_plan"]()
    result = {
        "seal": stamp,
        "history": HISTORY,
        "protocol": PROTOCOL,
        "eligible_for_deployment": False,
        "release": False,
        "human_validation": False,
        "test": False,
        "panels": {},
    }
    for tag, packet in packets.items():
        extra = "extra" in tag
        pane = "extra" if extra else "dev"
        rows = data[pane]
        refs = (
            read(root / "bank21/extra.json", EXTRA)
            if extra
            else read(root / "held15/refs.json", REFERENCE)
        )
        keys = [r["key"] for r in rows]
        if set(keys) != set(refs):
            raise ValueError("reference coverage")
        if not extra:
            for base in ("v15", "v16", "v17"):
                path = tag + "/" + base + ".json"
                packet[base] = read(root / "history21" / path, history["outputs"][path])
        peers = rotation(rows)
        packet["rotation"] = {
            keys[i]: packet["real"][keys[j]] for i, j in peers.items()
        }
        scores = {}
        deltas = {}
        for mode, seq in packet.items():
            ix = [i for i, k in enumerate(keys) if k in seq]
            if not ix:
                raise ValueError("empty support")
            gold = [refs[keys[i]] for i in ix]
            hyp = [seq[keys[i]] for i in ix]
            real = [packet["real"][keys[i]] for i in ix]
            s = summary(
                gold, hyp, known, {} if extra or len(ix) != len(rows) else past["pairs"]
            )
            s["changed"] = sum(a != b for a, b in zip(real, hyp, strict=True))
            if mode != "real":
                deltas[mode] = contrast(
                    [
                        f1(g, a) - f1(g, b)
                        for g, a, b in zip(gold, real, hyp, strict=True)
                    ],
                    [rows[i]["episode"] for i in ix],
                )
            scores[mode] = s
        panel = {
            "scores": scores,
            "margins": deltas,
            "overlap": sum(words(t) in known for t in refs.values()),
        }
        if extra:
            for same in [True, False]:
                part = [k for k in keys if (words(refs[k]) in known) == same]
                panel["seen" if same else "unseen"] = {
                    m: summary([refs[k] for k in part], [p[k] for k in part], known, {})
                    for m, p in packet.items()
                    if set(p) == set(keys)
                }
        else:
            natural = checker["evaluate"](contrast_plan, packet["real"])
            panel["contrast"] = save(out / "natural" / (tag + ".json"), natural)
            panel["checks"] = gate(scores, deltas, natural)
            panel["passes"] = all(panel["checks"].values())
        result["panels"][tag] = panel
    result["stability"] = {
        a: stability(data[a], packets[a]["real"], packets[b]["real"])
        for a, b in [("dev", "mp4"), ("extra", "native_extra")]
    }
    result["advance_research"] = all(
        result["panels"][t]["passes"] for t in ("dev", "mp4")
    )
    result["failed"] = {
        t: [k for k, v in result["panels"][t]["checks"].items() if not v]
        for t in ("dev", "mp4")
    }
    result["next"] = (
        "independent_recording"
        if result["advance_research"]
        else (
            "recover_visual_evidence"
            if any("visual" in v for v in result["failed"].values())
            else "recover_critical_content"
        )
    )
    return save(out / "decision.json", result)
