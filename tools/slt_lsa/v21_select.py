"""Bounded, adaptive model search entirely within grouped TRAIN."""

from statistics import mean

import numpy as np

from . import v21_kernel, v21_neural
from .assessment import lexical_f1
from .transfer import digest
from .v6_score import COMMON
from .v11_surface import SIGNED, surface
from .v15_text_score import read, rotation
from .v21_data import FIT, PLAN, PROTOCOL, change, labels, plan, pose, save

MUTATIONS = ("direction", "lexical", "focus")
CHEAP = ("posture", "duration", "masks", "energy", "unsigned")
SEED = 2101
MODES = ("real", "shuffle", "static", "blank")


def words(s):
    return tuple(SIGNED.findall(s.lower()))


def f1(a, b):
    return lexical_f1(a, b, COMMON)


def train(name, x, y, path, seed=SEED):
    if name == "neural":
        v21_neural.fit(x, y, seed, path)
        return v21_neural.load(path)
    v21_kernel.fit(x, y, name, path)
    return v21_kernel.Decoder(path)


def predict(model, xs, batch=24, reverse=False):
    out = []
    seq = xs[::-1] if reverse else xs
    for j in range(0, len(xs), batch):
        out.extend(model.predict(seq[j : j + batch]))
    if len(out) != len(seq) or any(not isinstance(t, str) for t in out):
        raise ValueError("incomplete generation")
    return out[::-1] if reverse else out


def assess(rows, refs, y, outputs):
    real = outputs["real"]
    s = surface(refs, real, False)
    known = {words(t) for t in y}
    scores = {
        k: [f1(a, b) for a, b in zip(refs, seq, strict=True)]
        for k, seq in outputs.items()
    }
    gaps = {k: mean(scores["real"]) - mean(v) for k, v in scores.items() if k != "real"}
    peers = rotation(rows)
    if not peers:
        raise ValueError("no rotation support")
    gaps["rotation"] = mean(
        scores["real"][i] - f1(refs[i], real[j]) for i, j in peers.items()
    )
    margin = min(gaps.values())
    qualified = (
        not s["abstentions"]
        and len(set(real)) > 1
        and all(outputs[k] != real for k in ("shuffle", "blank"))
    )
    score = mean(scores["real"]) + margin + 0.25 * s["bigram"] - 0.1 * s["wer"]
    return {
        "content": mean(scores["real"]),
        "bigram": s["bigram"],
        "wer": s["wer"],
        "exact": s["exact_clips"],
        "gaps": gaps,
        "margin": margin,
        "abstentions": s["abstentions"],
        "distinct": len(set(real)),
        "copies": sum(words(t) in known for t in real) / len(real),
        "qualified": qualified,
        "score": score,
    }


def propose(report, used):
    first = (
        "direction"
        if report["gaps"]["shuffle"] <= 0
        else ("lexical" if report["copies"] >= 0.25 else "focus")
    )
    return next((x for x in (first, *MUTATIONS) if x not in used), None)


def better(a, b, epsilon):
    return a["qualified"] and (not b["qualified"] or a["score"] >= b["score"] + epsilon)


def search(root, out):
    rows = plan(root)["fit"]
    fit = [r for r in rows if r["fold"] != 0]
    val = [r for r in rows if r["fold"] == 0]
    x, y = [pose(root, r) for r in fit], labels(root, fit)
    z = [pose(root, r) for r in val]
    keys = [r["key"] for r in val]
    record = {}

    def test(name):
        print("inner", name, flush=True)
        sub = out / "search" / name
        model = train(name, x, y, sub / "model")
        hyps = {mode: predict(model, [change(a, mode) for a in z]) for mode in MODES}
        stamp = save(sub / "outputs.json", {"keys": keys, "outputs": hyps})
        archive = read(sub / "outputs.json", stamp)
        stats = assess(val, labels(root, val), y, archive["outputs"])
        record[name] = dict(**stats, seal=stamp)
        print(name, stats["score"], stats["margin"], flush=True)

    test("joint")
    test("neural")
    best = "joint"
    log = []
    failures = 0
    while failures < 2 and (candidate := propose(record[best], record)):
        test(candidate)
        keep = better(record[candidate], record[best], 0.001)
        log.append({"parent": best, "child": candidate, "accepted": keep})
        failures = 0 if keep else failures + 1
        if keep:
            best = candidate
    winner = "neural" if better(record["neural"], record[best], 1e-12) else best
    if not record[winner]["qualified"]:
        raise ValueError("no candidate qualified")
    result = {
        "protocol": PROTOCOL,
        "plan": PLAN,
        "train": FIT,
        "inner_fit": len(fit),
        "inner_validation": len(val),
        "inner_episodes": len({r["episode"] for r in val}),
        "trials": record,
        "steps": log,
        "kernel": best,
        "winner": winner,
        "stop": "two_rejections" if failures == 2 else "budget",
        "release": False,
    }
    save(out / "selection.json", result)
    print("frozen selection", winner, flush=True)
    return result


def refit(root, out, selection):
    rows = plan(root)["fit"]
    X = [pose(root, r) for r in rows]
    y = labels(root, rows)
    chosen = selection["winner"]
    work = {
        "neural": ("neural", SEED),
        "second": ("neural", SEED + 1),
        "kernel": (selection["kernel"], SEED),
        "original": (chosen, SEED),
        "permuted": (chosen, SEED),
        **{n: (n, SEED) for n in CHEAP},
    }
    specs = {}
    for code, (name, seed) in work.items():
        print("final", code, flush=True)
        path = out / "models" / code
        ix = [
            i for i, r in enumerate(rows) if code != "original" or r["area"] == "work"
        ]
        if code == "original" and len(ix) != 453:
            raise ValueError("legacy rows")
        order = np.array(ix)
        if code == "permuted":
            rng = np.random.default_rng(21201)
            while np.any((order := rng.permutation(ix)) == ix):
                pass
        train(name, [X[i] for i in ix], [y[j] for j in order], path, seed)
        specs[code] = {
            "name": name,
            "seed": seed,
            "n": len(ix),
            "files": {p.name: digest(p) for p in sorted(path.iterdir())},
        }
    rec = {
        "selection": digest(out / "selection.json"),
        "models": specs,
        "primary": "neural" if chosen == "neural" else "kernel",
        "release": False,
        "protocol": PROTOCOL,
    }
    return save(out / "frozen.json", rec)


def load(out, frozen, code):
    info = frozen["models"][code]
    path = out / "models" / code
    if {p.name: digest(p) for p in path.iterdir()} != info["files"]:
        raise ValueError("changed weights")
    return (
        v21_neural.load(path) if info["name"] == "neural" else v21_kernel.Decoder(path)
    )
