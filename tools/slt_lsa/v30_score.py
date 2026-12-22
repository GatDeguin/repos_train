"""Full recording metrics. Cues provide neither input nor scoring boundaries."""

import re
from collections import Counter
from statistics import mean

from .v26_data import verify
from .v30_data import tokens
from .v30_independent import measure

STOP = {
    "a",
    "al",
    "algo",
    "ante",
    "bajo",
    "cabe",
    "con",
    "contra",
    "de",
    "del",
    "desde",
    "durante",
    "en",
    "entre",
    "hacia",
    "hasta",
    "mediante",
    "para",
    "por",
    "según",
    "sobre",
    "tras",
    "y",
    "e",
    "o",
    "u",
    "ni",
    "que",
    "como",
    "si",
    "pero",
    "porque",
    "pues",
    "aunque",
    "el",
    "la",
    "los",
    "las",
    "lo",
    "un",
    "una",
    "unos",
    "unas",
    "se",
    "es",
    "son",
    "era",
    "eran",
    "ser",
    "está",
    "están",
    "ha",
    "han",
    "hay",
    "fue",
    "fueron",
    "su",
    "sus",
    "nuestro",
    "nuestra",
    "nuestros",
    "nuestras",
    "ese",
    "esa",
    "esos",
    "esas",
    "este",
    "esta",
    "estos",
    "estas",
    "esto",
    "eso",
    "le",
    "les",
    "me",
    "te",
    "nos",
    "mi",
    "tu",
    "quién",
    "él",
    "ella",
    "ellos",
    "ellas",
    "también",
    "muy",
    "más",
    "ya",
    "aquí",
    "allí",
}
NEG = {
    "no",
    "nunca",
    "jamás",
    "sin",
    "tampoco",
    "ni",
    "nadie",
    "nada",
    "ningún",
    "ninguno",
    "ninguna",
}
NUM = {
    "uno",
    "una",
    "dos",
    "tres",
    "cuatro",
    "cinco",
    "seis",
    "siete",
    "ocho",
    "nueve",
    "diez",
    "once",
    "doce",
    "trece",
    "catorce",
    "quince",
    "veinte",
    "treinta",
    "cuarenta",
    "cincuenta",
    "sesenta",
    "setenta",
    "ochenta",
    "noventa",
    "cien",
    "ciento",
    "mil",
    "millón",
    "millones",
}
PLACES = ("pampa linda", "cerro tronador", "laguna negra", "bahía lapataia")


def edits(a, b):
    # Each cell contains (distance, substitutions, deletions, insertions).
    prev = [(j, 0, 0, j) for j in range(len(b) + 1)]
    for i, x in enumerate(a, 1):
        row = [(i, 0, i, 0)]
        for j, y in enumerate(b, 1):
            d, s, o, u = prev[j - 1]
            if x == y:
                row.append((d, s, o, u))
                continue
            diag = (d + 1, s + 1, o, u)
            d, s, o, u = prev[j]
            delete = (d + 1, s, o + 1, u)
            d, s, o, u = row[-1]
            insert = (d + 1, s, o, u + 1)
            row.append(min((diag, delete, insert), key=lambda z: z[0]))
        prev = row
    return prev[-1]


def interior(ref, h):
    # Treat initial and final sentences as previews/closings, even if complete.
    pieces = [t for s in re.split(r"[.!?]+(?=\s|$)", ref) if (t := tokens(s))][1:-1]
    best = [0] * (len(h) + 1)
    for t in pieces:
        last = best.copy()
        for i in range(1, len(h) + 1):
            best[i] = max(best[i], best[i - 1])
            if i >= len(t) and h[i - len(t) : i] == t:
                best[i] = max(best[i], 1 + last[i - len(t)])
    return best[-1], len(pieces)


def markers(text):
    t = tokens(text)
    return {
        "neg": [x for x in t if x in NEG],
        "digits": [x for x in t if any(c.isdigit() for c in x)],
        "numerals": [x for x in t if x in NUM],
        "questions": text.count("?"),
        "names": [p for p in PLACES if (" " + p + " ") in (" " + " ".join(t) + " ")],
    }


def assess(ref, hyp, vocab):
    a, b = tokens(ref), tokens(hyp)
    verify(len(a) > 0)
    ra, rb = [Counter(w for w in x if w not in STOP) for x in (a, b)]
    d, s, o, u = edits(a, b)
    hit = (ra & rb).total()
    f1 = 2 * hit / max(1, ra.total() + rb.total())
    check = measure(ref, hyp, STOP)
    verify(
        d == s + o + u
        and d == check["edits"]
        and f1 == check["f1"]
        and len(b) == len(a) - o + u
    )
    exact, n = interior(ref, b)
    return {
        "wer": d / len(a),
        "f1": f1,
        "edits": d,
        "substitutions": s,
        "omissions": o,
        "insertions": u,
        "ref_words": len(a),
        "hyp_words": len(b),
        "ref_content": ra.total(),
        "content": rb.total(),
        "unmatched": (rb - ra).total(),
        "hits": hit,
        "matched": dict(ra & rb),
        "unsupported": dict(rb - ra),
        "outside": sum(w not in vocab for w in a),
        "outside_content": sum(ra[w] for w in ra if w not in vocab),
        "exact": exact,
        "sentences": n,
        "reference": markers(ref),
        "generated": markers(hyp),
    }


def sentence(rows):
    return " ".join(x["text"] for x in rows).strip()


def select(results):
    def metric(t):
        return mean(r["f1"] - 0.35 * r["wer"] for r in results[t].values())

    scores = {t: metric(t) for t in sorted(results)}
    return max(scores, key=scores.get), scores
