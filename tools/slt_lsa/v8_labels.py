"""Training labels supplied by Spanish syntax. None needed to translate a video."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from .train import write
from .transfer import digest
from .v6 import Vocabulary
from .v6_score import EXCLUDE
from .v6_train import SOURCE
from .v7_language import describe, lemma, parser
from .v8_data import jobs

ROLES = (
    "subject",
    "action",
    "object",
    "amount",
    "referent",
    "negation",
    "question",
    "relation",
)
LIMITS = (96, 160, 96, 80, 128, 96, 16, 128)


def slots(doc):
    d = describe(doc)
    found = [set() for _ in ROLES]
    for t in doc:
        w = lemma(t)
        root = lemma(t.head)
        term = w or (t.lower_ if t.pos_ == "PRON" else None)
        if t.dep_.startswith("nsubj") and term:
            found[0].add(term)
        if t.pos_ == "VERB" and w:
            found[1].add(w)
        if t.dep_ in ("obj", "iobj") and term:
            found[2].add(term)
        if t.pos_ == "NUM" or t.like_num:
            found[3].add(t.lower_)
            if root:
                found[7].add("num/" + root + "/" + t.lower_)
        if t.pos_ in ("PROPN", "PRON"):
            found[4].add(t.lower_)
        if (
            term
            and root
            and t.dep_ in ("nsubj", "obj", "iobj", "obl", "nmod", "amod", "xcomp")
        ):
            found[7].add(root + "/" + t.dep_ + "/" + term)
    for t in doc:
        if t.lower_ in (
            "no",
            "sin",
            "nadie",
            "nunca",
            "ningún",
            "ninguna",
            "jamás",
            "tampoco",
        ):
            found[5].add("negative")
    found[5].update(w for w in d["n"])
    found[6].update(k for k, ws in d["q"])
    if d["q"]:
        found[6].add("interrogative")
    return found


def vocabularies(items):
    tables = []
    for j, n in enumerate(LIMITS):
        freq = Counter(token for tags in items for token in tags[j])
        tables.append(
            [w for w, _ in sorted(freq.items(), key=lambda x: (-x[1], x[0]))[:n]]
        )
    return tables


def matrices(tags, tables):
    out = []
    for j, v in enumerate(tables):
        mapping = {t: i + 1 for i, t in enumerate(v)}
        y = torch.zeros(len(tags), len(v) + 2)
        for i, record in enumerate(tags):
            ids = [mapping.get(w, len(v) + 1) for w in record[j]]
            y[i, ids or [0]] = 1
        out.append(y)
    return out


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "prior", "cache"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    selected = jobs(a.csv, a.prior / "units5/training.json")
    if digest(a.prior / "units5/es.model") != SOURCE["es.model"]:
        raise ValueError("vocabulary")
    vocab = Vocabulary(a.prior / "units5/es.model")
    targets = [vocab.encode(r["text"]) for r, _ in selected]
    terms = Counter(
        k
        for y in targets
        for k in set(y)
        if k > 3 and vocab.table[k].isalnum() and vocab.table[k] not in EXCLUDE
    )
    active = [
        k for k, c in sorted(terms.items(), key=lambda e: (-e[1], e[0])) if c >= 5
    ][:512]
    print("aligned lexemes", len(active), flush=True)
    nlp = parser()
    labels = [
        slots(d) for d in nlp.pipe((r["text"] for r, h in selected), batch_size=96)
    ]
    tables = vocabularies(labels)
    tags = matrices(labels, tables)
    a.cache.mkdir(exist_ok=True, parents=True)
    write(
        a.cache / "targets.json",
        {
            "vocabulary": SOURCE["es.model"],
            "active": active,
            "roles": ROLES,
            "width": [z.shape[1] for z in tags],
            "present": [int((z[:, 0] == 0).sum()) for z in tags],
        },
    )
    torch.save(
        {"words": [torch.tensor(y) for y in targets], "roles": tags, "active": active},
        a.cache / "targets.pt",
    )
    print("TRAIN", len(labels), [z.shape for z in tags], flush=True)


if __name__ == "__main__":
    main()
