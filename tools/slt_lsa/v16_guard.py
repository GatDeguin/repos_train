"""Conservative offline evidence checks. Never score a lexical match as understanding."""

import argparse
import re
import unicodedata
from pathlib import Path

from .v9_data import save
from .v11_surface import NEG
from .v13_data import AXES, verified_json
from .v15_text_score import pair_check
from .v15_train import ARCHIVE, SOURCE
from .v16_score import REFS
from .v16_train import DEV

CHALLENGE = "9bc6539c16f2343f58e4701a2b4342f2389ee351564012c3aeb0b08c3b7d45d2"
PINS = {
    "v15t": (
        "r15/text",
        "4013594a148c7f8faab79326f3f5932f3e4eeb1185cbbab6f18c168fc1451f03",
        "6f8c9ffe237f82c068ac9a3d75348091cee4cabb2050d9fc27e13871a7c53df0",
    ),
    "v16t": (
        "bpe16",
        "966ba07129bf18107945ea985848ef72a6f9f617710864b2ecff271dd5176bad",
        "9bb197fa8d599c1ee7248e74a0c43cd5237b43bfb14ea504940405f29258d888",
    ),
}


def tokens(s):
    # Retain punctuation inside a sentence, percent signs and minus signs.
    # Only case, whitespace, canonical Unicode composition and a final stop
    # are ignored. Paraphrases that differ are deliberately unverified.
    seq = re.findall(r"\w+|[^\w\s]", unicodedata.normalize("NFC", s).casefold())
    return seq[:-1] if seq[-1:] == ["."] else seq


def core(axis, ref):
    clean = tokens(ref)
    words = [s for s in clean if re.fullmatch(r"\w+", s)]
    if axis == "question":
        signs = "".join(c for c in clean if c in ("¿", "?"))
        if not re.fullmatch(r"(?:¿\?)+", signs):
            return None
        return words
    if axis != "neg":
        raise ValueError("unknown axis")
    items = [
        i
        for i, w in enumerate(words)
        if w in NEG and words[i : i + 2] != ["sin", "embargo"]
    ]
    if len(items) != 1:
        return None
    i = items[0]
    if i + 1 == len(words) or words[i : i + 2] in (["no", "solo"], ["no", "sólo"]):
        return None
    return words[:i] + words[i + 1 :]


def check_pair(axis, refs, hyp):
    if len(refs) != 2 or len(hyp) != 2:
        raise ValueError("two sides required")
    old = pair_check(axis, refs, hyp)
    a = core(axis, refs[0])
    b = [s for s in tokens(refs[1]) if re.fullmatch(r"\w+", s)]
    same = bool(a and a == b and old["ref_direction"])
    literal = all(
        tokens(r) == tokens(h) and any(c.isalnum() for c in r)
        for r, h in zip(refs, hyp, strict=True)
    )
    # A genuine interrogative contrast may have identical word bigrams.
    # Punctuation is part of this check. Keep legacy unchanged for comparisons.
    supported = bool(literal and a and old["direction"] and old["ref_direction"])
    return {
        "legacy": old["strict"],
        "literal": literal,
        "supported": supported,
        "minimal_reference": same,
        "minimal_hit": same and supported,
    }


def run(root, out):
    challenge = verified_json(root / "scope16/challenge.json", CHALLENGE)
    trials = []
    counts = {}
    for dev, tag in enumerate(("train", "dev")):
        data = verified_json(
            root / ("held15/data.json" if dev else "r14/data.json"),
            DEV if dev else SOURCE,
        )
        if dev:
            texts = verified_json(root / "held15/refs.json", REFS)
        else:
            texts = {
                c["key"]: c["text"]
                for c in verified_json(root / "report14.json", ARCHIVE)["clips"]
            }
        keys = [r["key"] for r in data["clips"]]
        refs = [texts[k] for k in keys]
        counts[tag] = {}
        for name, (folder, h1, h2) in PINS.items():
            pred = verified_json(root / folder / (tag + ".json"), h2 if dev else h1)
            if set(pred) != set(keys):
                raise ValueError("missing hypotheses")
            result = {}
            for axis in AXES:
                values = [
                    check_pair(
                        axis,
                        [refs[i] for i in pair],
                        [pred[keys[i]]["real"] for i in pair],
                    )
                    for pair in data["pairs"][axis]
                ]
                result[axis] = {
                    "n": len(values),
                    **{k: sum(t[k] for t in values) for k in values[0]},
                }
            counts[tag][name] = result
        for row in challenge:
            if row["panel"] != tag:
                continue
            i, j = row["indices"]
            axis = row["axis"]
            source = [refs[i], refs[j]]
            if (
                row["indices"] not in data["pairs"][axis]
                or row["reference"] != refs[i]
                or tokens(refs[i]) == tokens(row["mutation"])
            ):
                raise ValueError("bad test fixture")
            cases = {
                "identity": source,
                "mutated": [row["mutation"], refs[j]],
                "swapped": source[::-1],
                "blank": ["", ""],
            }
            trials.append({k: check_pair(axis, source, h) for k, h in cases.items()})
    if len(trials) != 8:
        raise ValueError("missing challenge")
    tests = {
        mode: {
            metric: sum(t[mode][metric] for t in trials)
            for metric in ("legacy", "supported")
        }
        for mode in trials[0]
    }
    if tests["identity"]["supported"] != len(trials) or any(
        tests[m]["supported"] for m in ("mutated", "blank", "swapped")
    ):
        raise ValueError("literal guard regression")
    sanity = {}
    for axis, example in (
        ("neg", ["No viene hoy.", "Viene hoy."]),
        ("question", ["¿Viene hoy?", "Viene hoy."]),
    ):
        cases = {
            "identity": example,
            "swapped": example[::-1],
            "missing": [example[1], example[1]],
        }
        sanity[axis] = {n: check_pair(axis, example, h) for n, h in cases.items()}
        if [case["minimal_hit"] for case in sanity[axis].values()] != [
            True,
            False,
            False,
        ]:
            raise ValueError("minimal pair regression")
    result = {
        "synthetic_unit_tests": sanity,
        "historical": counts,
        "targeted_checks": tests,
        "fixture_count": len(trials),
        "same_person_across_takes_verified": False,
        "independent_confirmation": False,
        "meaning_verified": False,
        "release": False,
    }
    save(out / "guard.json", result)
    print(tests, counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
