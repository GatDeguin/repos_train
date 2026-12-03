"""Post-hoc textual marker diagnostics, never certified video semantics.

Frozen rules before observing T51 predictions. No thresholds, fitting or model
selection. Only original CAL generation is evaluated; destructive controls are
deliberately excluded from this textual discrepancy report.
"""
from __future__ import annotations
import collections
import hashlib
import re
import unicodedata

NEGATION_MARKERS = frozenset(("no", "nunca", "jamás", "tampoco"))
WORD_PATTERN = r"(?<!\w)[^\W\d_]+(?!\w)"
NUMBER_PATTERN = r"(?<![\w+-])[+-]?\d+(?:[.,:/-]\d+)*(?:[ \t]*%)?(?!\w|[.,:/-]\d)"
WORD_RE = re.compile(WORD_PATTERN, flags=re.UNICODE)
NUMBER_RE = re.compile(NUMBER_PATTERN, flags=re.UNICODE)


def text_sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def markers(text):
    text = unicodedata.normalize("NFC", text.casefold())
    negative = collections.Counter(w for w in WORD_RE.findall(text) if w in NEGATION_MARKERS)
    numeric = collections.Counter()
    for match in NUMBER_RE.finditer(text):
        # Normalize Unicode decimal glyphs and spacing before a percent sign.
        # Keep signs and punctuation: do not guess decimal/date/unit semantics.
        value = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in match.group())
        value = re.sub(r"[ \t]+%$", "%", value)
        numeric[value] += 1
    return negative, numeric


def discrepancy(reference, prediction):
    omitted, inserted = reference-prediction, prediction-reference
    return {"reference_instances": sum(reference.values()), "prediction_instances": sum(prediction.values()),
            "omitted_instances": sum(omitted.values()), "inserted_instances": sum(inserted.values()),
            "exact_multiset_match": reference == prediction,
            "reference_presence_lost": bool(reference) and not bool(prediction),
            "prediction_presence_added": bool(prediction) and not bool(reference),
            "omitted_value_sha256_counts": {text_sha(k): v for k, v in sorted(omitted.items())},
            "inserted_value_sha256_counts": {text_sha(k): v for k, v in sorted(inserted.items())}}


def summarize(rows):
    result = {"clips": len(rows)}
    for kind in ("explicit_negation_markers", "digit_numeric_mentions"):
        values = [r[kind] for r in rows]
        result[kind] = {
            "reference_instances": sum(v["reference_instances"] for v in values),
            "prediction_instances": sum(v["prediction_instances"] for v in values),
            "reference_positive_clips": sum(v["reference_instances"] > 0 for v in values),
            "prediction_positive_clips": sum(v["prediction_instances"] > 0 for v in values),
            "clips_with_any_omission": sum(v["omitted_instances"] > 0 for v in values),
            "clips_with_any_insertion": sum(v["inserted_instances"] > 0 for v in values),
            "omitted_instances": sum(v["omitted_instances"] for v in values),
            "inserted_instances": sum(v["inserted_instances"] for v in values),
            "exact_multiset_match_clips": sum(v["exact_multiset_match"] for v in values),
            "all_reference_markers_absent_clips": sum(v["reference_presence_lost"] for v in values),
            "markers_added_when_reference_has_none_clips": sum(v["prediction_presence_added"] for v in values),
        }
    return result


def audit_lexical_originals(private, ids, episodes):
    models = {}
    reference_model = next(iter(private))
    references = {cid: private[reference_model]["original"][cid]["reference"] for cid in ids}
    for model, conditions in sorted(private.items()):
        rows = []
        for cid in ids:
            item = conditions["original"][cid]
            assert item["reference"] == references[cid]
            ref_neg, ref_num = markers(item["reference"])
            hyp_neg, hyp_num = markers(item["prediction"])
            rows.append({"clip_id_sha256": text_sha(cid), "recording": episodes[cid],
                         "reference_sha256": text_sha(item["reference"]), "prediction_sha256": text_sha(item["prediction"]),
                         "explicit_negation_markers": discrepancy(ref_neg, hyp_neg),
                         "digit_numeric_mentions": discrepancy(ref_num, hyp_num)})
        models[model] = {"summary": summarize(rows),
                         "by_recording": {ep: summarize([r for r in rows if r["recording"] == ep]) for ep in sorted(set(episodes.values()))},
                         "flagged_cases_by_hash": [r for r in rows if not all(r[k]["exact_multiset_match"] for k in ("explicit_negation_markers", "digit_numeric_mentions"))]}
    return {
        "scope": "post-hoc textual marker discrepancies on original historical CAL only; no visual factual annotation",
        "rules_frozen_before_T51_predictions_opened": True,
        "used_for_checkpoint_or_model_selection": False,
        "definitions": {
            "negation_markers": sorted(NEGATION_MARKERS), "word_pattern": WORD_PATTERN,
            "number_pattern": NUMBER_PATTERN,
            "normalization": "NFC/casefold; numeric Unicode decimal glyphs to ASCII; spacing before percent sign removed",
            "matching": "per-clip exact multiset matching; omitted=max(ref-hyp,0), inserted=max(hyp-ref,0)",
            "numeric_scope": "digit-written mentions only; preserve sign and punctuation; ignore number words and implied quantities",
            "case_privacy": "clip/reference/prediction and changed marker values identified by SHA256; no caption or numeric value text",
        },
        "models": models,
        "not_evaluated": ["certified fact fidelity", "semantic negation scope", "referent identity", "general semantic hallucination", "semantic omissions", "number-word equivalence"],
        "limits": ["A marker mismatch is not a certified semantic error; matching markers do not establish correctness.",
                   "Paraphrases and equivalent numeric/date formats can be flagged as omissions plus insertions.",
                   "Abbreviations, quoted speech and names can contain apparent negation markers.",
                   "The four-marker vocabulary intentionally omits ambiguous words such as nada, sin and un/una.",
                   "Numeric reordering, role changes, units and referents are not interpreted.",
                   "No video annotation, scoring threshold or re-selection is performed."]}


def self_test():
    assert markers("No, nunca. JAMÁS; tampoco.")[0] == collections.Counter({"no": 1, "nunca": 1, "jamás": 1, "tampoco": 1})
    assert not markers("noche anotación tampocoextra no2 no_1")[0]
    assert markers("12/05/2020 y -3,5 y 20 %")[1] == collections.Counter({"12/05/2020": 1, "-3,5": 1, "20%": 1})
    assert markers("tres personas")[1] == collections.Counter()
    assert markers("abc12 abc-12 1,000a")[1] == collections.Counter()
    assert markers("١٢")[1] == collections.Counter({"12": 1})
    assert discrepancy(collections.Counter({"no": 2}), collections.Counter({"no": 1}))["omitted_instances"] == 1
    d = discrepancy(collections.Counter({"12": 1}), collections.Counter({"21": 1}))
    assert d["omitted_instances"] == d["inserted_instances"] == 1 and not d["exact_multiset_match"]
    same = discrepancy(collections.Counter(), collections.Counter())
    assert same["exact_multiset_match"] and same["omitted_instances"] == same["inserted_instances"] == 0
    # Deliberately preserve formatting rather than claiming numerical equivalence.
    assert markers("1,000")[1] != markers("1000")[1]


if __name__ == "__main__":
    self_test()
    print("lexical_self_test_pass: synthetic fixtures only")
