"""Audit signed inputs and measure free, paired translation. No model tuning."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .assessment import lexical_f1
from .corpus import catalog, key, sha
from .evaluate import edit
from .train import tokens
from .transfer import digest
from .v6 import SEEDS
from .v6_inputs import check_groups
from .v6_score import COMMON, average, indicators, load
from .v7_folds import keep
from .v7_language import matches
from .v7_score import KEYS, strict
from .v8_contrast import evaluate
from .v8_score import TOPIC, parse
from .v9 import START, extension, words
from .v9_data import HISTORY, groups, save
from .v9_predict import MODELS, MODES, PANELS, STRESS, models
from .v9_reserve import reserve
from .v9_train import EPOCHS


def canonical(s):
    return " ".join(words(s)).replace("¿ ", "¿").replace(" ?", "?")


def exact(ref, hyp):
    if len(ref) != len(hyp) or not ref or len(ref) % 2:
        raise ValueError("need complete pairs")
    ok = [
        bool(words(r)) and words(r) == words(h) for r, h in zip(ref, hyp, strict=True)
    ]
    return sum(ok), sum(ok[j] and ok[j + 1] for j in range(0, len(ok), 2))


def metrics(ref, outputs, old, desc):
    hypotheses = [r["text"] for r in outputs]
    hits, both = exact(ref, hypotheses)
    lengths = [(tokens(r), tokens(t)) for r, t in zip(ref, hypotheses, strict=True)]
    normalized = [canonical(r) for r in ref]
    d = evaluate(ref, hypotheses, desc)
    clean = evaluate(normalized, [canonical(h) for h in hypotheses], desc)
    result = {
        "n": len(ref),
        "content": mean(
            lexical_f1(r, t, COMMON) for r, t in zip(ref, hypotheses, strict=True)
        ),
        "wer": sum(edit(a, b) for a, b in lengths)
        / max(1, sum(len(a) for a, b in lengths)),
        "exact_clips": hits,
        "exact_pairs": both,
        "strict_pairs": len(strict(ref, hypotheses)),
        "terminated": sum(d["terminated"] for d in outputs),
        "semantic": d,
        "normalized_semantic": {
            k: clean[k] for k in ("eligible_pairs", "successes", "frame_hits")
        },
    }
    for j, k in ((0, "neg"), (1, "complete_question")):
        binary = [
            (indicators(r)[0 if j == 0 else 1], indicators(h)[0 if j == 0 else 2])
            for r, h in zip(ref, hypotheses, strict=True)
        ]
        tp = sum(a and b for a, b in binary)
        nr = sum(a for a, b in binary)
        nh = sum(b for a, b in binary)
        result[k] = {
            "reference": nr,
            "tp": tp,
            "fp": nh - tp,
            "fn": nr - tp,
            "f1": 2 * tp / max(1, nr + nh),
        }
    for k in ("neg_head", "q_topic", "q_type"):
        result[k] = matches([old[t] for t in ref], [old[h] for h in hypotheses], k)
    return result


def coverage(vocab, ref):
    allowed = set(vocab.table[4:])
    missing = [sum(w not in allowed for w in tokens(t)) for t in ref]
    return {
        "words": sum(len(tokens(t)) for t in ref),
        "missing": sum(missing),
        "affected": sum(m > 0 for m in missing),
        "fully_representable_pairs": sum(
            not (missing[i] or missing[i + 1]) for i in range(0, len(ref) - 1, 2)
        )
        if len(ref) % 2 == 0
        else None,
    }


def compare(ref, out, old, desc, tables):
    runs = {
        name: {m: metrics(ref, v, old, desc) for m, v in modes.items()}
        for name, modes in out.items()
    }
    arms = {arm: average([runs[f"{arm}{s}"] for s in SEEDS]) for arm in MODELS}
    controls = {
        "identity": evaluate(ref, ref, desc)["successes"],
        "normalized_hypothesis": evaluate(ref, [canonical(r) for r in ref], desc)[
            "successes"
        ],
        "inverted": evaluate(ref, [ref[i ^ 1] for i in range(len(ref))], desc)[
            "successes"
        ],
    }
    if (
        controls["identity"] != arms["V"]["real"]["semantic"]["eligible_pairs"]
        or controls["inverted"]
    ):
        raise ValueError("failed semantic control")
    return {
        "n": len(ref),
        "runs": runs,
        "arms": arms,
        "checks": controls,
        "vocabulary": {k: coverage(t, ref) for k, t in tables.items()},
    }


def validate(a, groups, records, panels):
    audits = {}
    for p in panels:
        rows = groups[p]
        audit = load(a.out / p / "audit.json")
        for r, d in zip(rows, audit, strict=True):
            if key(r) != d["key"] or sha(r["video_ref"].encode()) != d["episode"]:
                raise ValueError("changed evidence")
            if key(r) in records and any(
                records[key(r)][k] != v for k, v in d.items() if k in records[key(r)]
            ):
                raise ValueError("changed historical media")
        audits[p] = audit
    training = load(a.out / "training.json")
    for r, d in zip(groups["fit"], training, strict=True):
        if key(r) != d["key"] or sha(r["video_ref"].encode()) != d["episode"]:
            raise ValueError("wrong training manifest")
    train = {r["key"]: r for r in training}
    for p in ("focus", "train"):
        if p in audits and any(r != train[r["key"]] for r in audits[p]):
            raise ValueError("fit differs")
    if not a.focal:
        check_groups(
            [
                training,
                audits["dev"] + audits["fresh_dev"],
                audits["test"]
                + audits["fresh_test"]
                + audits["prospect"]
                + audits["unseen"],
            ]
        )
    seals = {}
    out = {p: {} for p in panels}
    tables = {}
    for seed in SEEDS:
        for name, model in models(a, seed):
            cfg = model.config
            if name.startswith("V"):
                tables["legacy"] = model.vocab
            else:
                extra = (
                    []
                    if name.startswith("K")
                    else extension(tables["legacy"], groups["fit"])
                )
                if (
                    cfg["extra"] != extra
                    or cfg["source"] != START[SEEDS.index(seed)]
                    or cfg["epochs"] != EPOCHS
                    or any(
                        digest(a.out / name / k) != h for k, h in cfg["hashes"].items()
                    )
                ):
                    raise ValueError("changed training")
                if name.startswith("C"):
                    tables["extended"] = model.vocab
            for p in panels:
                f = a.out / p / (name + ".json")
                packet = load(f)
                z = packet["outputs"]
                modes = {"real", "swap"} if p == "train" else set(MODES)
                if p == "focus":
                    modes.update(STRESS)
                if (
                    packet["model"] != cfg["hashes"]["adapter.safetensors"]
                    or packet["name"] != name
                    or packet["audit"] != digest(a.out / p / "audit.json")
                    or set(z) != modes
                    or any(len(v) != len(groups[p]) for v in z.values())
                    or z["swap"] != [z["real"][i ^ 1] for i in range(len(z["real"]))]
                ):
                    raise ValueError(f"bad seal {f}")
                if p in HISTORY and name.startswith("V"):
                    reference = load(a.v8 / "run8" / p / (name + ".json"))["outputs"]
                    if any(
                        z[m] != reference[m]
                        for m in ("real", "swap", "blank", "reverse")
                    ):
                        raise ValueError("V8 replay")
                seals[p + "/" + name] = digest(f)
                out[p][name] = z
    return seals, out, tables


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "v8", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--focal", action="store_true", help="score sealed focus and prospect only"
    )
    a = p.parse_args()

    def emit(name, d):
        if a.check and not (a.out / name).is_file():
            raise ValueError("missing output")
        save(a.out / name, d)

    panels = PANELS[:2] if a.focal else PANELS
    g, records = groups(a.csv, a.v8, a.root)
    g["prospect"] = reserve(a.csv, a.v8)
    records.update({d["key"]: d for d in load(a.root / "prospect.json")})
    stamps, out, tables = validate(a, g, records, panels)
    emit("focal_seals.json" if a.focal else "seals.json", stamps)
    texts = {r["text"] for k in panels for r in g[k]}
    texts.update(
        x["text"]
        for p in out.values()
        for q in p.values()
        for s in q.values()
        for x in s
    )
    texts.update(canonical(t) for t in list(texts))
    print("sealed", len(stamps), "strings", len(texts), flush=True)
    old, desc = parse(sorted(texts))
    hist = load(a.v8 / "run8/summary.json")
    by_key = {key(r): r for r in catalog(a.csv).values()}
    prior = [by_key[r["key"]] for r in load(a.v8 / "prior/units5/training.json")]
    report = {}
    for k in panels:
        ids = {k: list(range(len(g[k])))}
        if k in KEYS:
            ix = keep(g[k], prior)
            if sha("".join(key(g[k][j]) for j in ix).encode()) != KEYS[k]:
                raise ValueError("filter drift")
            ids[k + "_filtered"] = ix
        for label, ix in ids.items():
            ref = [g[k][i]["text"] for i in ix]
            preds = {
                n: {m: [v[i] for i in ix] for m, v in z.items()}
                for n, z in out[k].items()
            }
            r = compare(ref, preds, old, desc, tables)
            r["indices"] = ix
            if label in hist:
                if hist[label]["indices"] != ix:
                    raise ValueError("changed view")
                for field in ("content", "wer", "strict_pairs", "semantic"):
                    if (
                        r["arms"]["V"]["real"][field]
                        != hist[label]["arms"]["V"]["real"][field]
                    ):
                        raise ValueError("V8 score drift " + field)
                r["historical"] = {
                    arm: hist[label]["arms"][arm]["real"] for arm in ("B", "P", "T")
                }
            report[label] = r
            for arm, t in r["arms"].items():
                m = t["real"]
                print(
                    label,
                    arm,
                    len(ix),
                    round(m["content"] * 100, 3),
                    round(m["wer"] * 100, 3),
                    m["exact_clips"],
                    m["exact_pairs"],
                    m["strict_pairs"],
                    m["semantic"]["successes"],
                    m["normalized_semantic"]["successes"],
                    flush=True,
                )
    if not a.focal:
        topics = load(a.v8 / "run8/topic.json")
        for split, h in TOPIC.items():
            q = topics[split]
            if sha(json.dumps(q["pairs"], separators=(",", ":")).encode()) != h:
                raise ValueError("changed topic pairs")
            loc = [
                (k, i)
                for k in [split, "fresh_" + split]
                for i in report[k + "_filtered"]["indices"]
            ]
            ix = [loc[i] for j, l, _ in q["pairs"] for i in (j, l)]
            if [list(x) for x in ix] != q["sources"]:
                raise ValueError("changed sources")
            ref = [g[k][i]["text"] for k, i in ix]
            z = {}
            for name in out[split]:
                real = [out[k][name]["real"][i] for k, i in ix]
                z[name] = {
                    "real": real,
                    "swap": [real[i ^ 1] for i in range(len(real))],
                }
            report["topic_" + split] = compare(ref, z, old, desc, tables)
        emit(
            "fit_coverage.json",
            {k: coverage(t, [r["text"] for r in g["fit"]]) for k, t in tables.items()},
        )
    emit("focal.json" if a.focal else "summary.json", report)


if __name__ == "__main__":
    main()
