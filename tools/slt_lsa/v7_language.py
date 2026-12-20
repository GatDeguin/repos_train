"""Spanish-side weak targets. Never imported by the V7 inference path."""

import itertools
import re
from collections import Counter

from .train import tokens
from .v6_data import NEG
from .v6_score import EXCLUDE

KINDS = ("polar", "person", "what", "choice", "where", "when", "how", "amount", "why")
WH = dict(
    zip(
        KINDS[1:],
        [
            {"quién", "quiénes"},
            {"qué"},
            {"cuál", "cuáles"},
            {"dónde", "adónde"},
            {"cuándo"},
            {"cómo"},
            {"cuánto", "cuántos", "cuántas", "cuánta"},
            {"porqué"},
        ],
        strict=True,
    )
)
CONTENT = {"VERB", "ADJ", "NOUN", "PROPN", "NUM", "ADV"}
WEAK = {
    "ser",
    "estar",
    "haber",
    "hacer",
    "tener",
    "poder",
    "ir",
    "sí",
    "así",
    "ya",
    "más",
    "también",
    "mucho",
    "muy",
    "bien",
    "ahora",
    "sólo",
    "solo",
    "mismo",
    "todo",
    "nada",
    "tan",
    "ahí",
    "entonces",
    "después",
    "vez",
}


def parser():
    import es_core_news_sm

    if es_core_news_sm.__version__ != "3.8.0":
        raise ValueError("use es_core_news_sm 3.8.0")
    return es_core_news_sm.load(disable=["ner"])


def kind(words):
    if any(a == "por" and b == "qué" for a, b in itertools.pairwise(words)):
        return "why"
    return next((k for w in words for k, s in WH.items() if w in s), "polar")


def lemma(t):
    w = t.lemma_.strip().lower()
    if (
        t.pos_ in CONTENT
        and w not in WEAK | EXCLUDE
        and t.lower_ not in EXCLUDE
        and re.fullmatch(r"\w+", w)
    ):
        return w
    return None


def describe(doc):
    heads = []
    for token in doc:
        if token.lower_ not in NEG or token.head == token:
            continue
        head = token.head
        # For modals prefer the governed infinitive, never an arbitrary nearby noun.
        if head.lemma_ in WEAK or head.pos_ == "AUX":
            candidates = [
                c for c in head.children if c.dep_ in ("xcomp", "ccomp") and lemma(c)
            ]
            if candidates:
                head = candidates[0]
            elif head.pos_ == "AUX":
                head = head.head
        if lemma(head):
            heads.append(lemma(head))
    questions = []
    for m in re.finditer(r"¿[^¿?]*\w[^¿?]*\?", doc.text):
        span = doc.char_span(*m.span(), alignment_mode="expand")
        if span is not None:
            questions.append(
                (kind(tokens(m.group())), sorted({lemma(w) for w in span if lemma(w)}))
            )
    return {"n": sorted(set(heads)), "q": questions}


def describe_many(texts, nlp):
    unique = list(dict.fromkeys(texts))
    return dict(
        zip(
            unique, (describe(d) for d in nlp.pipe(unique, batch_size=128)), strict=True
        )
    )


def facts(info, mode):
    if mode == "neg_head":
        return set(info["n"])
    if mode == "q_type":
        return {a for a, _ in info["q"]}
    if mode == "q_topic":
        return {(a, b) for a, ws in info["q"] for b in ws}
    raise ValueError(mode)


def matches(refs, hyps, mode):
    # Multilabel one-to-one matching within each clip, no pooling across clips.
    tp = nr = nh = eligible = hits = exact = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        a, b = facts(ref, mode), facts(hyp, mode)
        nr += len(a)
        nh += len(b)
        tp += len(a & b)
        eligible += bool(a)
        hits += bool(a & b)
        exact += bool(a and a == b)
    return {
        "reference": nr,
        "emitted": nh,
        "tp": tp,
        "eligible": eligible,
        "hits": hits,
        "exact": exact,
        "f1": 2 * tp / max(1, nr + nh),
    }


def targets(texts):
    desc = describe_many(texts, parser())
    infos = [desc[t] for t in texts]
    words = sorted(
        {w for d in infos for w in d["n"]}
        | {b for d in infos for _, ws in d["q"] for b in ws}
    )
    # Only opaque label indices and counts need to be retained in the model.
    mapping = {w: i for i, w in enumerate(words)}
    tags = []
    for d in infos:
        tags.append(
            (
                [mapping[w] for w in d["n"]],
                sorted({KINDS.index(a) for a, _ in d["q"]}),
                sorted({mapping[w] for _, ws in d["q"] for w in ws}),
            )
        )
    stats = {
        "lemmas": len(mapping),
        "n_eligible": sum(bool(x[0]) for x in tags),
        "q_eligible": sum(bool(x[2]) for x in tags),
        "kinds": dict(Counter(KINDS[i] for x in tags for i in x[1])),
    }
    return tags, stats
