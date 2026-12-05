"""Rebuild the eight-fact, condition-masked review from private free-decoder outputs."""
import collections
import hashlib
import json
import pathlib
import sys

FACTS = {"p14-u03","p16-u03","p18-u03","p18-u05","p20-u05","p24-u02","p24-u04","p24-u05"}
# Omitted = no specific predicate with a corresponding argument, not simply a nonverbatim output.
# Blind review used one row per unique (fact ID, hypothesized text); conditions and checkpoint were concealed.
LABELLED_OMISSIONS = set("""
00df5d262607 27184e3485de 28b97aa47885 36248ca6c094 3b174de92dd4 3ba8225a6667
3dfc2cc7440d 41f5d7554198 51272e1be64f 564b405be7e7 59e2ab4ba16d 6159b83537f1
63b49fe6cff8 7042f0dec4d1 72ed8ea2661a 76e55f267a5b 770f0ad74433 7aaa8032c711
840c1a6c8554 885b26c7f90a 8c49340124fc 8cf29d72d74d 9fa89c615d04 b80812c4965d
ce400e99090d cfa6c624051d d0a175519116 d3517231a34b ec672eb9f800 f6d949973d7e fe634ca84d4e
""".split())
# Unambiguous unrelated assertions or announcements, excluded elliptical times / malformed phrases / questions.
EXTRA_ASSERTIONS = set("00df5d262607 27184e3485de 36248ca6c094 76e55f267a5b 9fa89c615d04 d3517231a34b".split())
MODES = {"original","static","wrong_source"}


def review(rows):
    seen = set()
    aggregate = {}
    for row in rows:
        if row["id"] not in FACTS or row["mode"] not in MODES:
            continue
        key = hashlib.sha256(("fidelidad-rubrica-v1|"+row["id"]+"|"+row["hyp"]).encode()).hexdigest()[:12]
        if key not in LABELLED_OMISSIONS:
            raise ValueError("Unknown hypothesis. This requires a new masked review.")
        seen.add(key)
        counter = aggregate.setdefault(row["model"],{}).setdefault(row["mode"],collections.Counter())
        counter.update(cases=1,omitted=1,complete=0,partial=0,contradicted=0,unsupported_assertion=int(key in EXTRA_ASSERTIONS))
    assert seen == LABELLED_OMISSIONS and all(c["cases"]==8 for by in aggregate.values() for c in by.values())
    return dict(source="Independent Spanish editorial reference and frozen eight-fact review. No verification by an LSA signer.",
                rubric_commit="22cb8568c6e80014c39ef424faeadf0be554e29a",one_work=1,
                distinct_case_hypotheses=len(seen),assessor="One assistant, mode and checkpoint masked until adjudication; no inter-rater reliability.",
                extra_assertion_rule="High specificity; questions and uninterpretable/elliptical fragments excluded.",
                metrics=aggregate)


if __name__=="__main__":
    items=json.loads(pathlib.Path(sys.argv[1]).read_text())
    print(json.dumps(review(items),ensure_ascii=False,indent=2))
