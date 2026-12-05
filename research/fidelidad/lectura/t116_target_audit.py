"""Aggregate-only audit of frozen T116 text factors. Never reads poses or fits models."""
from collections import Counter, defaultdict
import hashlib
import json
import re
import unicodedata


def tokens(text):
    return re.findall(r"\w+", unicodedata.normalize("NFC", text.casefold()))


def factor_set(words):
    return {(0, w) for w in words} | {(1, a + " " + b) for a, b in zip(words, words[1:])}


def eligible_superset(selected):
    """Every possible T116 target after the pose admission filter is in this set."""
    counts = Counter()
    recordings = defaultdict(set)
    for row in selected:
        for term in factor_set(tokens(row["text"])):
            counts[term] += 1
            recordings[term].add(row["video_ref"])
    return sorted(term for term in counts if counts[term] >= 8 and len(recordings[term]) >= 3)


def audit_targets(rows, vocab, reference_targets=None):
    """Rows may be train/heldout, but vocab must already be frozen. No text/IDs in output."""
    from itertools import groupby
    voc = set(map(tuple, vocab))
    signature = lambda ws: frozenset(factor_set(ws) & voc)
    words_by_row = [tokens(row["text"]) for row in rows]
    signatures = [signature(ws) for ws in words_by_row]
    if reference_targets is not None:
        assert len(rows) == len(reference_targets)
        for predicted, target in zip(signatures, reference_targets):
            assert list(map(int, target)) == [int(tuple(term) in predicted) for term in vocab]
    totals = Counter()
    same = Counter()
    for words, sig in zip(words_by_row, signatures):
        def compare(kind, changed):
            if changed != words:
                totals[kind] += 1
                same[kind] += sig == signature(changed)
        compare("reverse_sentence", words[::-1])
        compare("collapse_adjacent_repetitions", [w for w, _ in groupby(words)])
        for i, token in enumerate(words):
            if i + 1 < len(words) and token != words[i+1]:
                compare("adjacent_unequal_token_swap", words[:i]+[words[i+1],token]+words[i+2:])
            if token == "no":
                compare("delete_no", words[:i]+words[i+1:])
            if token.isdecimal():
                # Switch two valid written numbers of the same width; exclude leading zero strings.
                if str(int(token)) == token:
                    replacement = str(int(token) + 1)
                    if len(replacement) == len(token):
                        compare("increment_decimal_same_width", words[:i]+[replacement]+words[i+1:])
    groups = defaultdict(set)
    for s, ws in zip(signatures, words_by_row):
        groups[s].add(tuple(ws))
    return {
        "rows": len(rows), "vocab_factors": len(voc), "unigrams": sum(k == 0 for k, _ in voc),
        "bigrams": sum(k == 1 for k, _ in voc), "unique_signatures": len(groups),
        "empty_signatures": sum(not s for s in signatures),
        "rows_sharing_signature_with_different_normalized_text": sum(len(groups[s])>1 for s in signatures),
        "edits": {k: {"tested": totals[k], "identical_target": same[k]} for k in sorted(totals)},
        "scope": "Spanish reference representation; edits need not be grammatical or change facts; no LSA predictions."
    }


def audit_probes(vocab):
    """Authored counterfactuals. Never presented as corpus video/confirmed sign annotations."""
    cases = {
        "roles_names": ("Ana llamó a Pedro", "Pedro llamó a Ana"),
        "roles_common_nouns": ("La médica llamó a la maestra", "La maestra llamó a la médica"),
        "quantity_words": ("Llegaron dos personas", "Llegaron tres personas"),
        "quantity_digits": ("Llegaron 12 personas", "Llegaron 13 personas"),
        "polarity": ("El tren llegó", "El tren no llegó"),
        "negation_scope": ("Ana no dice que Pedro llegó", "Ana dice que Pedro no llegó"),
        "whole_clause_repetition": ("Llegó el tren llegó el tren", "Llegó el tren llegó el tren llegó el tren")
    }
    v = set(map(tuple, vocab))
    return {k: bool(((factor_set(tokens(a)) ^ factor_set(tokens(b))) & v)) for k,(a,b) in cases.items()}


def exact_audit(selected, vocab, targets):
    """Call after admission with exact fitted vocab and native T113 targets function."""
    sha = hashlib.sha256(json.dumps(vocab,ensure_ascii=False).encode()).hexdigest()
    assert sha == "e301b2c7b69822fb96031b49c6feaccf52525a652c31dbbd22e475ba0b1a205d"
    out = audit_targets(selected, vocab, targets(selected,vocab))
    out.update(vocab_sha256=sha, authored_contrasts_distinguished=audit_probes(vocab))
    return out
