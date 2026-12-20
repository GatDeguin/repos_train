"""Automatic, post-generation Spanish proxy for paired changes in meaning.

No model outputs are used to select the secondary pairs. References are not
passed to a decoder. Nonliteral translations can fail these conservative tests.
A match of dependencies is not a linguistic judgement of the LSA video.
"""

import re
from functools import lru_cache
from itertools import combinations

from .v6_data import NEG
from .v7_language import describe, lemma, parser

# Keep lexical argument edges distinct from looser nominal modifiers.
CORE = {"nsubj", "nsubj:pass", "obj", "iobj"}
LINKS = CORE | {"obl", "xcomp", "amod", "nmod", "nummod", "appos", "acl"}
DIMENSIONS = (
    "negation",
    "question",
    "quantity",
    "action",
    "subject",
    "object",
    "referent",
)


@lru_cache(maxsize=1)
def _parser():
    return parser()


def _amount(t):
    return t.pos_ == "NUM" or bool(re.search(r"\d", t.text))


def _neg(t):
    return t.lower_ in NEG and not (
        t.lower_ == "sin"
        and t.i + 1 < len(t.doc)
        and t.doc[t.i + 1].lower_ == "embargo"
    )


def _describe(doc):
    terms = {w for t in doc if t.pos_ != "ADV" and (w := lemma(t))}
    actions = {w for t in doc if t.pos_ == "VERB" and (w := lemma(t))}
    entities = {t.lower_ for t in doc if t.pos_ == "PROPN" and t.is_alpha}
    # Attach numeric tokens to their grammatical referent. Swapping two
    # quantities in one clause must not pass a bag-of-numbers check.
    amount = sorted(
        [t.lower_, lemma(t.head) or t.head.lower_] for t in doc if _amount(t)
    )
    roles = []
    edges = []
    for t in doc:
        if t.dep_ not in LINKS:
            continue
        w, v = lemma(t), lemma(t.head)
        if t.dep_ in CORE:
            # Include personal pronouns excluded by the lexical content filter.
            if t.pos_ == "PRON" and t.lower_ in {
                "yo",
                "tú",
                "vos",
                "usted",
                "él",
                "ella",
                "nosotros",
                "nosotras",
                "ellos",
                "ellas",
                "ustedes",
                "me",
                "te",
                "nos",
                "lo",
                "la",
                "los",
                "las",
                "le",
                "les",
            }:
                w = t.lower_
            if w:
                roles.append([v or t.head.lemma_.lower(), t.dep_, w])
        if v in terms and w in terms and v != w:
            edges.append([v, t.dep_, w])
    q = describe(doc)["q"]
    # Associate each negative marker with its own head. If even one is
    # unresolved, keep the clip in the denominator and withhold credit.
    heads = []
    for t in doc:
        if not _neg(t):
            continue
        h = t.head
        if h != t and not lemma(h):
            comps = [c for c in h.children if c.dep_ in ("xcomp", "ccomp") and lemma(c)]
            if comps:
                h = comps[0]
            elif h.pos_ == "AUX":
                h = h.head
        heads.append(lemma(h) if h != t else None)
    valid = bool(
        len(terms) >= 2
        and edges
        and all(heads)
        and len(q) == doc.text.count("¿") == doc.text.count("?")
        and all(ws for _, ws in q)
    )
    return {
        "terms": sorted(terms),
        "action": sorted(actions),
        "edges": sorted(edges),
        "subject": sorted(r for r in roles if r[1].startswith("nsubj")),
        "object": sorted(r for r in roles if r[1] in {"obj", "iobj"}),
        "referent": sorted(entities),
        "quantity": amount,
        "negation": sorted(x or "" for x in heads),
        "question": [[k, ws] for k, ws in q],
        "eligible": valid,
    }


def describe_many(texts):
    """One JSON-safe representation for each unique string, with empty abstentions."""
    unique = list(dict.fromkeys(texts))
    if any(not isinstance(t, str) for t in unique):
        raise TypeError("expected strings; use an empty string for abstention")
    if not unique:
        return {}
    return dict(
        zip(
            unique,
            (_describe(d) for d in _parser().pipe(unique, batch_size=64)),
            strict=True,
        )
    )


def _dice(a, b):
    return 2 * len(a & b) / max(1, len(a) + len(b))


def _signals(d):
    out = {("lemma", w) for w in d["terms"]}
    out.update(("edge", *e) for e in d["edges"])
    for k in DIMENSIONS:
        if k == "question":
            out.update((k, kind, w) for kind, terms in d[k] for w in terms)
        else:
            out.update((k, *(x if isinstance(x, list) else [x])) for x in d[k])
    return out


def _match(a, b, k):
    if k == "question":
        # Compare within each question, preserving its order in the utterance.
        return len(a[k]) == len(b[k]) and all(
            x == y and set(s) & set(t)
            for (x, s), (y, t) in zip(a[k], b[k], strict=True)
        )
    return a[k] == b[k]


def _frame(a, b):
    s, t = set(a["terms"]), set(b["terms"])
    return bool(
        a["eligible"]
        and b["eligible"]
        and len(s & t) >= 2
        and _dice(s, t) >= 0.50
        and any(e in b["edges"] for e in a["edges"])
        and all(_match(a, b, k) for k in DIMENSIONS)
    )


def _assess(refs, hyps, descriptions):
    if not refs or len(refs) % 2 or len(refs) != len(hyps):
        raise ValueError("complete ordered reference/hypothesis pairs required")
    r = [descriptions[s] for s in refs]
    h = [descriptions[s] for s in hyps]
    fr = [_signals(x) for x in r]
    fh = [_signals(x) for x in h]
    opportunities = [
        bool(r[i]["eligible"] and r[i + 1]["eligible"] and fr[i] != fr[i + 1])
        for i in range(0, len(r), 2)
    ]
    individual = [_frame(x, y) for x, y in zip(r, h, strict=True)]
    own = [_dice(x, y) for x, y in zip(fr, fh, strict=True)]
    other = [_dice(fr[i ^ 1], fh[i]) for i in range(len(r))]
    margin = [a - b for a, b in zip(own, other, strict=True)]
    # Either output must remain closer to the corresponding reference than
    # to its foil. A change of surface form alone is not a success.
    won = [
        i
        for i, ok in enumerate(opportunities)
        if ok and all(individual[j] and margin[j] > 1e-9 for j in (2 * i, 2 * i + 1))
    ]
    metrics = {
        "pairs": len(opportunities),
        "eligible_pairs": sum(opportunities),
        "successes": len(won),
        "success_rate": len(won) / len(opportunities),
        "clips": len(refs),
        "eligible_clips": sum(d["eligible"] for d in r),
        "frame_hits": sum(individual),
        "abstentions": sum(not t.strip() for t in hyps),
        "mean_margin": sum(margin) / len(margin),
        "both_prefer_own": sum(
            min(margin[i : i + 2]) > 1e-9 for i in range(0, len(refs), 2)
        ),
        "same_outputs": sum(fh[i] == fh[i + 1] for i in range(0, len(refs), 2)),
    }
    for k in DIMENSIONS:
        # A category can overlap others. Do not omit unparseable references
        # from the all-pair denominator. Per-category counts use detected facts.
        pos = [i for i, d in enumerate(r) if d[k]]
        changed = {i // 2 for i in pos if r[i][k] != r[i ^ 1][k]}
        metrics[k + "_clips"] = len(pos)
        metrics[k + "_matched"] = sum(
            _match(r[i], h[i], k) and h[i]["eligible"] for i in pos
        )
        metrics[k + "_spurious"] = sum(
            bool(y[k]) and not x[k] for x, y in zip(r, h, strict=True)
        )
        metrics[k + "_pairs"] = len(changed)
        metrics[k + "_successes"] = len(changed.intersection(won))
    return won, metrics


def evaluate(refs, hyps, descriptions):
    """Flat counts, no model or reference-conditioned inference."""
    return _assess(refs, hyps, descriptions)[1]


def successes(refs, hyps, descriptions):
    """Zero-based pair indices meeting all frame and discrimination requirements."""
    return _assess(refs, hyps, descriptions)[0]


def _axis(a, b, overlap, sim):
    def qs(d):
        return [k for k, _ in d["question"]]

    if qs(a) != qs(b) and (overlap >= 2 or qs(a) and qs(b) and sim >= 0.35):
        return "question"
    if overlap < 2:
        return None
    av, bv = ({t for t, _ in d["quantity"]} for d in (a, b))
    if av and bv and av != bv:
        return "quantity"
    if bool(a["negation"]) != bool(b["negation"]):
        return "negation"
    if a["action"] and b["action"] and a["action"] != b["action"]:
        return "action"
    if set(a["action"]) & set(b["action"]) and any(
        a[k] != b[k] for k in ("subject", "object", "referent")
    ):
        return "role"
    return None


def pairs(rows):
    """Build topic-matched secondary contrasts before examining any predictions.

    Caller combines V7-filtered original and additional rows in that order for
    exactly one split. Do not pool the resulting pairs with the main evaluation.
    A category describes one selected difference. Other differences can coexist.
    """
    if not rows:
        return []
    if len(rows) % 2:
        raise ValueError("provide complete V7 pairs")
    if len({r["split"] for r in rows}) != 1 or rows[0]["split"] not in ("dev", "test"):
        raise ValueError("single filtered evaluation split required")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("repeated clip")
    parsed = describe_many(r["text"] for r in rows)
    ds = [parsed[r["text"]] for r in rows]
    ts = [set(d["terms"]) for d in ds]
    candidates = []
    for i, j in combinations((i for i, d in enumerate(ds) if d["eligible"]), 2):
        # Adjacent pairs already belong to the original V7 assessment.
        if i // 2 == j // 2 or rows[i]["video_ref"] != rows[j]["video_ref"]:
            continue
        sim = _dice(ts[i], ts[j])
        if sim < 0.30:
            continue
        kind = _axis(ds[i], ds[j], len(ts[i] & ts[j]), sim)
        if kind:
            candidates.append((-sim, i, j, kind))
    used = set()
    chosen = []
    for _, i, j, k in sorted(candidates):
        if i not in used and j not in used:
            chosen.append((i, j, k))
            used.update((i, j))
    return chosen
