"""Score frozen outputs for historical, text-filtered and additional cohorts."""

import argparse
from pathlib import Path
from statistics import mean, median

from .assessment import lexical_f1
from .corpus import catalog, key, sha
from .train import write
from .transfer import digest
from .v6 import SEEDS
from .v6_data import build, labels, seconds
from .v6_inputs import check_groups
from .v6_pixels import subset
from .v6_score import COMMON, EXCLUDE, average, indicators, load, summary, verify_rows
from .v6_train import SOURCE
from .v7 import BASE, START
from .v7_folds import keep
from .v7_language import describe_many, matches, parser
from .v7_panel import fresh
from .v7_predict import MODELS, MODES, PANELS

KEYS = {
    "dev": "7f65542552081177084910480794b855b117136ce0a7edcaa17c937fe94facab",
    "test": "aaf4858b7e23642c5cec8bf8f380a00239f5eca503b7910d7cf2bb973e8b1fb5",
    "fresh_dev": "957c486a6c3b2a3954784e646e379fb55fcb592df93274c1e34d329c21634f51",
    "fresh_test": "11e85f280f8ebf64e278ace9bc8fd7a367b3dc275bcddc8e33b3c3a1983f8abd",
}


def strict(ref, hyp):
    if not ref or len(ref) % 2 or len(ref) != len(hyp):
        raise ValueError("not complete pairs")
    correct = []
    for r, h in zip(ref, hyp, strict=True):
        a, b = indicators(r), indicators(h)
        correct.append(
            a[:2] == b[:2] and (not a[1] or b[2]) and lexical_f1(r, h, EXCLUDE) > 0
        )
    return [i // 2 for i in range(0, len(ref), 2) if correct[i] and correct[i + 1]]


def metric(ref, outputs, desc):
    hyp = [x["text"] for x in outputs]
    m = summary(ref, outputs)
    m["strict_pairs"] = len(strict(ref, hyp))
    m["terminated"] = sum(x["terminated"] for x in outputs)
    a, b = [desc[r] for r in ref], [desc[h] for h in hyp]
    for mode in ("neg_head", "q_type", "q_topic"):
        m[mode] = matches(a, b, mode)
    return m


def aligned(ref, real, control):
    d = [
        lexical_f1(r, a["text"], COMMON) - lexical_f1(r, b["text"], COMMON)
        for r, a, b in zip(ref, real, control, strict=True)
    ]
    pair = [0.5 * (d[i] + d[i + 1]) for i in range(0, len(ref), 2)]
    return {
        "gap": mean(d),
        "wins": sum(t > 1e-8 for t in pair),
        "losses": sum(t < -1e-8 for t in pair),
        "ties": sum(abs(t) <= 1e-8 for t in pair),
    }


def select(rows, ids, outputs, desc):
    ref = [rows[i]["text"] for i in ids]
    scores = {}
    for name, out in outputs.items():
        captures = {mode: [z[i] for i in ids] for mode, z in out.items()}
        scores[name] = {m: metric(ref, p, desc) for m, p in captures.items()}
        scores[name]["advantage"] = {
            k: aligned(ref, captures["real"], v)
            for k, v in captures.items()
            if k != "real"
        }
    arms = {arm: average([scores[f"{arm}{seed}"] for seed in SEEDS]) for arm in MODELS}
    episodes = {}
    for e in sorted({rows[i]["video_ref"] for i in ids}):
        idx = [i for i in ids if rows[i]["video_ref"] == e]
        sub = [rows[i]["text"] for i in idx]
        episodes[sha(e.encode())] = {
            arm: average(
                [
                    metric(sub, [outputs[f"{arm}{s}"]["real"][i] for i in idx], desc)
                    for s in SEEDS
                ]
            )
            for arm in MODELS
        }
    return {
        "n": len(ids),
        "indices": ids,
        "n_neg": sum(labels(t)[0] for t in ref),
        "n_q": sum(labels(t)[1] for t in ref),
        "mixed": sum(labels(t) == [1, 1] for t in ref),
        "median_gap": median(abs(seconds(rows[i]) - seconds(rows[i ^ 1])) for i in ids),
        "runs": scores,
        "arms": arms,
        "episodes": episodes,
    }


def validate(root, original, marks, panel, audit):
    verified = {}
    for seed in SEEDS:
        for arm in MODELS:
            name = f"{arm}{seed}"
            path = root / panel / (name + ".json")
            o = load(path)
            legacy = arm in ("B", "P")
            base = original if arm == "B" else marks if arm == "P" else root
            model = base / f"{'B' if legacy else arm}{seed}"
            cfg = load(model / "model.json")
            if (
                o["name"] != name
                or o["audit"] != digest(root / panel / "audit.json")
                or o["model"] != digest(model / "adapter.safetensors")
                or cfg["manifest"] != digest(root / "training.json")
                or cfg["seed"] != seed
                or cfg["arm"] != ("B" if legacy else arm)
                or any(digest(model / k) != v for k, v in cfg["hashes"].items())
            ):
                raise ValueError("provenance")
            if legacy:
                if o["model"] != (BASE if arm == "B" else START)[SEEDS.index(seed)]:
                    raise ValueError("changed baseline")
            elif (
                cfg["version"] != 7
                or cfg["epochs"] != 8
                or cfg["source"] != START[SEEDS.index(seed)]
            ):
                raise ValueError("wrong V7")
            z = o["outputs"]
            if (
                set(z) != set(MODES)
                or any(len(v) != len(audit) for v in z.values())
                or z["swap"] != [z["real"][i ^ 1] for i in range(len(audit))]
            ):
                raise ValueError("control mismatch")
            verified[name] = z
    return verified


def historical(csv, prior, out, original, marks):
    rows = catalog(csv)
    groups = build(rows, prior)
    groups.update(fresh(rows, prior, groups))
    groups["pixels"] = subset(groups)
    priorfile = prior / "units5/training.json"
    if digest(priorfile) != SOURCE["training.json"]:
        raise ValueError("prior training set")
    train = load(out / "training.json")
    if train != load(original / "training.json") or train != load(
        marks / "training.json"
    ):
        raise ValueError("different training evidence")
    verify_rows(groups["train"], train)
    previous = load(priorfile)
    source = {r["key"]: r["pose"] for r in previous}
    if any(source[r["key"]] != r["pose"] for r in train):
        raise ValueError("changed starting cohort")
    priorrows = [r for r in rows.values() if key(r) in source]
    if len(priorrows) != 6744:
        raise ValueError("prior ids")
    audits = {}
    outputs = {}
    for panel in PANELS:
        cohort = groups[panel]
        audit = load(out / panel / "audit.json")
        if len(cohort) != len(audit) or len(cohort) % 2:
            raise ValueError("length")
        for i, (r, d) in enumerate(zip(cohort, audit, strict=True)):
            if (
                key(r) != d["key"]
                or sha(r["video_ref"].encode()) != d["episode"]
                or cohort[i ^ 1]["video_ref"] != r["video_ref"]
                or abs(seconds(r) - d["seconds"]) > 1e-6
                or bool(any(labels(r["text"])))
                == bool(any(labels(cohort[i ^ 1]["text"])))
            ):
                raise ValueError("alignment")
        if panel in PANELS[:3] and audit != load(original / panel / "audit.json"):
            raise ValueError("different historical video")
        audits[panel] = audit
        outputs[panel] = validate(out, original, marks, panel, audit)
    dev = audits["dev"] + audits["fresh_dev"]
    test = audits["test"] + audits["fresh_test"]
    check_groups([previous, dev, test], prior=True)
    check_groups([train, dev, test])
    return groups, priorrows, outputs


def run(csv, prior, out, original, marks):
    groups, priorrows, outputs = historical(csv, prior, out, original, marks)
    texts = [r["text"] for k in PANELS for r in groups[k]]
    texts.extend(
        r["text"]
        for o in outputs.values()
        for u in o.values()
        for v in u.values()
        for r in v
    )
    desc = describe_many(texts, parser())
    result = {}
    for panel in PANELS:
        cohort = groups[panel]
        result[panel] = select(cohort, list(range(len(cohort))), outputs[panel], desc)
        if panel != "pixels":
            ids = keep(cohort, priorrows)
            if sha("".join(key(cohort[i]) for i in ids).encode()) != KEYS[panel]:
                raise ValueError("changed filter")
            result[panel + "_filtered"] = select(cohort, ids, outputs[panel], desc)
    return result


def main():
    p = argparse.ArgumentParser()
    for arg in ("csv", "prior", "original", "marks", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    results = run(a.csv, a.prior, a.out, a.original, a.marks)
    file = a.out / "summary.json"
    if a.check:
        if load(file) != results:
            raise ValueError("scores changed")
    else:
        write(file, results)
    for panel, q in results.items():
        for arm, modes in q["arms"].items():
            r = modes["real"]
            print(
                panel,
                q["n"],
                arm,
                *[
                    round(100 * x, 3)
                    for x in [
                        r["content"],
                        r["wer"],
                        r["neg"]["f1"],
                        r["complete_question"]["f1"],
                        r["neg_head"]["f1"],
                        r["q_topic"]["f1"],
                        modes["advantage"]["swap"]["gap"],
                    ]
                ],
                r["strict_pairs"],
            )


if __name__ == "__main__":
    main()
