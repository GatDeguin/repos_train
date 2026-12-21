"""TRAIN-only reference projection. Neither a learned model nor a visual test.

Give each projection the exact reference word order and punctuation for free.
Check how many annotated contrasts survive a restricted copy vocabulary. The
budget-matched comparator restores randomly chosen missing words per clip.
This diagnostic uses the same dependency parser to choose and to judge facts.
"""

import argparse
import random
from collections import Counter
from pathlib import Path

from .corpus import sha
from .transfer import digest
from .v6_data import NEG
from .v6_score import COMMON, load
from .v8_contrast import CORE, _amount, _neg, _parser
from .v9_data import save
from .v10_diagnose import TRAIN, measure
from .v10_loop import aligned

SEEDS = (61451, 61452, 61453)
ARMS = (
    "identity",
    "lexical",
    "decoder",
    "operators",
    "structured",
    *(f"random_{s}" for s in SEEDS),
)


def project(doc, lexicon, vocab, clip):
    def is_word(t):
        return any(c.isalnum() for c in t.text)

    def text(ids):
        return "".join(t.text_with_ws for t in doc if t.i in ids).strip()

    all_ids = {t.i for t in doc}
    base = {t.i for t in doc if not is_word(t) or t.lower_ in lexicon | COMMON | NEG}
    plain = {t.i for t in doc if not is_word(t) or t.lower_ in vocab}
    operator = base.copy()
    inside = False
    for t in doc:
        if t.text == "¿":
            inside = True
        if _neg(t):
            operator.add(t.head.i)
            operator.update(
                w.i for w in t.head.children if w.dep_ in ("xcomp", "ccomp")
            )
        if inside and (t.dep_ == "ROOT" or t.pos_ in {"VERB", "NOUN", "PROPN"}):
            operator.add(t.i)
        if t.text == "?":
            inside = False
    structured = operator.copy()
    for t in doc:
        if t.dep_ in CORE or _amount(t) or t.pos_ in ("PROPN", "VERB"):
            structured.update([t.i, t.head.i])
    budget = len(structured - base)
    sets = {
        "identity": all_ids,
        "lexical": base,
        "decoder": plain,
        "operators": operator,
        "structured": structured,
    }
    for seed in SEEDS:
        rng = random.Random(f"{seed}:{clip}")
        sets[f"random_{seed}"] = base | set(rng.sample(sorted(all_ids - base), budget))
    if text(all_ids) != doc.text.strip() or any(
        len(sets[f"random_{s}"]) != len(structured) for s in SEEDS
    ):
        raise ValueError("projection changed span or token budget")
    return {k: text(v) for k, v in sets.items()}, {
        k: sum(is_word(t) and t.i in v for t in doc) for k, v in sets.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("csv", "run9", "out", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    audit = load(a.run9 / "train/audit.json")
    if sha("".join(r["key"] for r in audit).encode()) != TRAIN["train"]:
        raise ValueError("wrong adjustment subset")
    rows = aligned(a.csv, audit, "train")
    refs = [r["text"] for r in rows]
    lex = set(load(a.out / "concepts.json")[2:])
    vocab = set(load(a.out / "language/model.json")["vocab"][4:])
    if len(lex) != 361 or not lex <= vocab:
        raise ValueError("unexpected inventory")
    predicted = {k: [] for k in ARMS}
    counts = Counter()
    for r, doc in zip(audit, _parser().pipe(refs, batch_size=64), strict=True):
        variants, sizes = project(doc, lex, vocab, r["key"])
        counts.update(sizes)
        for k in ARMS:
            predicted[k].append({"text": variants[k], "terminated": True})
    summary = measure(refs, predicted, True)
    if summary["identity"]["semantic"]["successes"] != 65:
        raise ValueError("failed identity control")
    if a.check and not a.dest.is_file():
        raise ValueError("missing record")
    save(
        a.dest,
        {
            "training": TRAIN["train"],
            "reference_aided": True,
            "lexicon": digest(a.out / "concepts.json"),
            "decoder": digest(a.out / "language/model.json"),
            "words": dict(counts),
            "measures": summary,
        },
    )
    for k, v in summary.items():
        print(
            k,
            counts[k],
            v["semantic"]["successes"],
            v["semantic"]["frame_hits"],
            v["neg_head"]["hits"],
            v["q_topic"]["hits"],
            flush=True,
        )


if __name__ == "__main__":
    main()
