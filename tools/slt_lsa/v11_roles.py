"""Build unordered Spanish reference events for the V11 generator.

Each event has one word, one weak syntactic label and the surface form of
its governor. A governor is never an index. Homographs are ambiguous. Neither
this module nor its reference events are needed by the camera path.
"""

import argparse
import re
from pathlib import Path

from .corpus import key
from .train import tokens
from .v7_language import WEAK, WH
from .v8_contrast import _amount, _neg, _parser
from .v8_data import jobs
from .v9_data import save

ROLES = [
    "none",
    "root",
    "subject",
    "object",
    "indirect",
    "verb",
    "neg",
    "quantity",
    "question",
    "question_root",
    "referent",
    "aux",
    "det",
    "case",
    "modifier",
    "adverb",
    "oblique",
    "conj",
    "link",
    "other",
]
QUESTIONS = set().union(*WH.values())
KINDS = {
    "nsubj": "subject",
    "csubj": "subject",
    "obj": "object",
    "iobj": "indirect",
    "aux": "aux",
    "cop": "aux",
    "det": "det",
    "case": "case",
    "nmod": "modifier",
    "amod": "modifier",
    "appos": "modifier",
    "advmod": "adverb",
    "obl": "oblique",
    "conj": "conj",
    "cc": "link",
    "mark": "link",
}
MODES = ("real", "bag", "swap_roles", "move_neg", "strip_heads")


def label(t, in_question):
    if _neg(t):
        return "neg"
    if _amount(t):
        return "quantity"
    if in_question and t.lower_ in QUESTIONS:
        return "question"
    if t.dep_ == "ROOT":
        return "question_root" if in_question else "root"
    rel = t.dep_.split(":")[0]
    if rel in ("nsubj", "csubj", "obj", "iobj"):
        return KINDS[rel]
    if t.pos_ == "VERB":
        return "verb"
    if t.pos_ == "PROPN":
        return "referent"
    return KINDS.get(rel, "other")


def encode(doc):
    """Keep all word occurrences, no original word order or punctuation."""
    events = []
    intervals = [
        m.span() for m in re.finditer(r"¿[^¿?]*\?|¿[^¿?]*$|[^¿?.!]*\?", doc.text)
    ]
    matches = list(re.finditer(r"\w+", doc.text))
    # spaCy can split a written word or group multiple numeric parts.
    owner = {}
    words = []
    for m in matches:
        span = doc.char_span(*m.span(), alignment_mode="expand")
        word = m.group().lower()
        for t in span:
            owner.setdefault(t.i, word)
        words.append((word, span[0], m.start()))
    for word, t, start in words:
        role = label(t, any(i <= start < j for i, j in intervals))
        h = t.head
        if role == "neg" and (h.pos_ == "AUX" or h.lemma_.lower() in WEAK):
            complements = sorted(
                (
                    c
                    for c in h.children
                    if c.dep_ in ("xcomp", "ccomp") and c.pos_ == "VERB"
                ),
                key=lambda z: z.lower_,
            )
            if complements:
                h = complements[0]
            elif h.pos_ == "AUX":
                h = h.head
        head = owner.get(h.i, "") if h.i != t.i else ""
        events.append([word, role, head])
    events.sort()
    if [e[0] for e in events] != sorted(tokens(doc.text)):
        raise ValueError("word tokenization mismatch")
    return events


def intervene(events, mode):
    if mode not in MODES:
        raise ValueError("unknown role control")
    out = sorted([w, r, h] for w, r, h in events)
    if mode == "bag":
        return [[w, "none", ""] for w, _, _ in out]
    if mode == "strip_heads":
        return [[w, r, ""] for w, r, _ in out]
    if mode == "swap_roles":
        for subj in out:
            if subj[1] != "subject" or not subj[2]:
                continue
            for obj in out:
                if (
                    obj[1] in ("object", "indirect")
                    and obj[2] == subj[2]
                    and obj[0] != subj[0]
                ):
                    subj[1], obj[1] = obj[1], subj[1]
                    return sorted(out)
    if mode == "move_neg":
        nuclei = sorted(
            {w for w, r, _ in out if r in ("root", "verb", "question_root")}
        )
        for e in out:
            if e[1] == "neg" and e[2]:
                alternatives = [v for v in nuclei if v != e[2] and v != e[0]]
                if alternatives:
                    e[2] = alternatives[0]
                    return sorted(out)
    return out


def main():
    parser = argparse.ArgumentParser()
    for name in ("csv", "training", "out"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    rows = [r for r, _ in jobs(a.csv, a.training)]
    if any(r["split"] != "train" for r in rows):
        raise ValueError("TRAIN only")
    docs = _parser().pipe((r["text"] for r in rows), batch_size=128)
    events = {key(r): encode(doc) for r, doc in zip(rows, docs, strict=True)}
    if len(events) != len(rows):
        raise ValueError("duplicate training key")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save(a.out, events)
    print(
        len(events),
        sum(map(len, events.values())),
        {m: sum(intervene(e, m) != e for e in events.values()) for m in MODES},
    )


if __name__ == "__main__":
    main()
