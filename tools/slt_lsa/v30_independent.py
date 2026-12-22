"""Independent sentence-level checks. No disk, model or corpus access."""

import re
import unicodedata
from collections import Counter

_TOKEN = re.compile(r"[^\W_]+")


def _tokens(s):
    return _TOKEN.findall(unicodedata.normalize("NFC", s).lower())


def _levenshtein(reference, output):
    """Global edit distance via Myers' bit-vector recurrence, one bit per reference word."""
    n = len(reference)
    if n == 0:
        return len(output)
    equal = {}
    for i, word in enumerate(reference):
        equal[word] = equal.get(word, 0) | (1 << i)
    mask = (1 << n) - 1
    top = 1 << (n - 1)
    plus, minus, distance = mask, 0, n
    for word in output:
        eq = equal.get(word, 0)
        vertical = eq | minus
        horizontal = (((eq & plus) + plus) ^ plus) | eq
        hp = minus | ~(horizontal | plus)
        hm = horizontal & plus
        if hp & top:
            distance += 1
        elif hm & top:
            distance -= 1
        hp = (hp << 1) | 1
        hm <<= 1
        plus = (hm | ~(vertical | hp)) & mask
        minus = hp & vertical & mask
    return distance


def measure(ref, hyp, stops):
    """Return uncapped WER, multiset content F1 and unit-cost token edits."""
    r, h = _tokens(ref), _tokens(hyp)
    edits = _levenshtein(r, h)
    a = Counter(word for word in r if word not in stops)
    b = Counter(word for word in h if word not in stops)
    matched = sum((a & b).values())
    total = sum(a.values()) + sum(b.values())
    return {
        "wer": edits / max(1, len(r)),
        "f1": 2 * matched / total if total else 0.0,
        "edits": edits,
    }
