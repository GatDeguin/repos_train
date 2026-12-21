"""V11 reference checks independent of the parser, role encoder and neural models.

Input is two aligned sequences of Spanish strings, including empty hypotheses.
An adjacent pair of rows must represent one original comparison if paired=True.
All rates are fractions. Literal neighbors are only proxies for scope and topic.
They can penalize legitimate paraphrases and match coincidental word sequences.
"""

import re
from collections import Counter
from itertools import pairwise
from statistics import mean

# Same eight weak Spanish markers used for V6, defined here to avoid imports.
NEG = frozenset(
    ("no", "nunca", "tampoco", "jamás", "ningún", "ninguna", "nadie", "sin")
)
WORD = re.compile(r"\w+")
SIGNED = re.compile(r"\w+|[¿?]")
SCOPE = re.compile(r"¿([^¿?]*)\?")
AXES = (
    "neg",
    "neg_next",
    "question",
    "complete_question",
    "q_topic",
    "quantity",
    "quantity_neighbor",
)


def _distance(a, b):
    if len(a) < len(b):
        a, b = b, a
    row = list(range(len(b) + 1))
    for i, u in enumerate(a, 1):
        prev = row
        row = [i]
        for j, v in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (u != v)))
    return row[-1]


def _dice(x, y):
    return 2 * (x & y).total() / max(1, x.total() + y.total())


def _facts(text, words):
    """The keys are local lexical evidence. Matching never crosses clips."""
    spans = [v for s in SCOPE.findall(text) if (v := WORD.findall(s))]
    shape = Counter([True]) if ("?" in text or "¿" in text) else Counter()
    quantities = Counter()
    adjacent = Counter()
    for i, w in enumerate(words):
        if w.isdecimal():
            quantities[w] += 1
            if i + 1 < len(words):
                adjacent[(w, "right", words[i + 1])] += 1
            elif i:
                adjacent[(w, "left", words[i - 1])] += 1
    return {
        "neg": Counter([True]) if NEG.intersection(words) else Counter(),
        "neg_next": Counter((u, v) for u, v in pairwise(words) if u in NEG),
        "question": shape,
        "complete_question": Counter([True]) if spans else Counter(),
        "q_topic": Counter(bi for v in spans for bi in pairwise(v)),
        "quantity": quantities,
        "quantity_neighbor": adjacent,
    }


def _summarize(items):
    gold = sum(a.total() for a, _ in items)
    emitted = sum(b.total() for _, b in items)
    hit = sum((a & b).total() for a, b in items)
    return {
        "n": gold,
        "emitted": emitted,
        "tp": hit,
        "fp": emitted - hit,
        "fn": gold - hit,
        "f1": 2 * hit / max(1, gold + emitted),
        "eligible": sum(bool(a) for a, _ in items),
        "hits": sum(bool(a & b) for a, b in items),
        "spurious": sum(not a and bool(b) for a, b in items),
    }


def surface(refs: list[str], hyps: list[str], paired: bool = True) -> dict:
    """Measure free Spanish outputs without predicting from reference text.

    n counts clips. words, edits and wer use lowercase word tokens (regex
    backslash-w-plus). wer is total Levenshtein edits / reference words, or
    None for an all-punctuation corpus. exact is the fraction of clips with
    at least one reference word and identical lowercase words and ¿ ? marks.
    exact_clips counts those clips. abstentions counts outputs with no words.
    bigram is the mean of within-clip directed multiset bigram F1, ignoring
    signs and counting zero if either text has fewer than two words.

    With paired=True, pairs counts adjacent pairs and exact_pairs counts those
    with two exact clips. both_prefer_own counts pairs where BOTH hypotheses
    strictly favor their own reference by directed bigram F1. bilateral divides
    that count by all pairs. Ties and silences cannot win. Pair fields are
    None for unpaired data, including an even number of unrelated rows.

    neg counts clips with any V6 marker. neg_next counts each marker linked
    to the next word. question detects either question mark. complete_question
    requires at least one word between matching signs. q_topic counts directed
    bigrams inside complete questions. quantity matches decimal tokens only,
    including dates if written as digits. quantity_neighbor additionally
    requires the next word or, at the end only, the previous word with its
    direction. A marker or quantity alone cannot match a neighbor.
    Each axis reports event counts n, emitted, tp, fp, fn and pooled f1
    (zero when undefined), plus clip counts eligible (reference present),
    hits (any match) and spurious (prediction present on a reference with
    no such event). Repeated events match one-to-one within each clip.
    """
    if (
        not isinstance(paired, bool)
        or isinstance(refs, str)
        or isinstance(hyps, str)
        or not len(refs)
        or len(refs) != len(hyps)
        or (paired and len(refs) % 2)
    ):
        raise ValueError("expected aligned, nonempty panels and complete pairs")
    n = len(refs)
    words = edits = abstentions = 0
    exact = []
    gold = []
    predicted = []
    facts = {k: [] for k in AXES}
    for ref, hyp in zip(refs, hyps, strict=True):
        if not isinstance(ref, str) or not isinstance(hyp, str):
            raise TypeError("reference and prediction must be strings")
        r, h = ref.lower(), hyp.lower()
        a, b = WORD.findall(r), WORD.findall(h)
        words += len(a)
        edits += _distance(a, b)
        abstentions += not b
        exact.append(bool(a) and SIGNED.findall(r) == SIGNED.findall(h))
        gold.append(Counter(pairwise(a)))
        predicted.append(Counter(pairwise(b)))
        rf, hf = _facts(r, a), _facts(h, b)
        for k in AXES:
            facts[k].append((rf[k], hf[k]))
    own = [_dice(x, y) for x, y in zip(gold, predicted, strict=True)]
    pairs = both = bilateral = correct = None
    if paired:
        pairs = n // 2
        prefer = [own[i] > _dice(gold[i ^ 1], y) for i, y in enumerate(predicted)]
        both = sum(prefer[i] and prefer[i + 1] for i in range(0, n, 2))
        bilateral = both / pairs
        correct = sum(exact[i] and exact[i + 1] for i in range(0, n, 2))
    return {
        "n": n,
        "words": words,
        "edits": edits,
        "wer": edits / words if words else None,
        "exact_clips": sum(exact),
        "exact": sum(exact) / n,
        "abstentions": abstentions,
        "bigram": mean(own),
        "bigram_eligible": sum(bool(x) for x in gold),
        "pairs": pairs,
        "exact_pairs": correct,
        "both_prefer_own": both,
        "bilateral": bilateral,
        **{k: _summarize(v) for k, v in facts.items()},
    }
