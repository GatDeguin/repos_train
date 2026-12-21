"""Per-edge necessary lexical conditions on sealed events. No training."""

import argparse
import re
from collections import Counter
from pathlib import Path

from slt_lsa.transfer import digest
from slt_lsa.v6_score import load
from slt_lsa.v9_data import save


def audit(gold, visual, changed, subset):
    res = Counter(
        {"targets": 0, "both_words": 0, "both_and_role": 0, "v11": 0, "v11_3": 0}
    )
    for ref, y, z in zip(gold, visual, changed, strict=True):
        if Counter((w, r) for w, r, h in y) != Counter((w, r) for w, r, h in z):
            raise ValueError("role drift")
        counts = Counter(w for w, r, h in y)
        tags = Counter((w, r) for w, r, h in y)
        targets = [e for e in ref if e[2] and (not subset or e[1] in subset)]
        for w, r, h in targets:
            res["targets"] += 1
            # Necessary per edge. Different edges can reuse a surviving word.
            if counts[w] and counts[h] > int(h == w):
                res["both_words"] += 1
                res["both_and_role"] += int(tags[w, r] > 0)
        for k, e in (("v11", y), ("v11_3", z)):
            res[k] += (Counter(map(tuple, targets)) & Counter(map(tuple, e))).total()
    return dict(res)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    root = Path("r11")
    trans = Path("transfer11")
    result = {}
    for panel, checksum in load(trans / "seals.json").items():
        base = "test" if panel == "mp4" else panel
        path = root / (base + ".json")
        tmp = trans / (panel + ".json")
        if digest(path) != load(root / "seals.json")[base] or digest(tmp) != checksum:
            raise ValueError("panel mismatch")
        gold = load(path)["reference_events"]
        orig = (
            Path("pixels11/predictions.json")
            if panel == "mp4"
            else root / "visual" / (panel + ".json")
        )
        if digest(orig) != load(tmp)["source"]:
            raise ValueError("source drift")
        y = load(orig)["events"]["real"]
        z = load(tmp)["events"]["real"]
        result[panel] = {
            k: audit(gold, y, z, s)
            for k, s in {
                "all": None,
                "neg": ["neg"],
                "participant": ["subject", "object", "indirect"],
                "quantity": ["quantity"],
                "question": ["question"],
            }.items()
        }
        if panel in ("test", "mp4", "unseen"):
            print(panel, result[panel])
        controls = {}
        for mode in ("real", "blank", "availability", "shuffle", "permuted", "prior"):
            count = Counter(
                {"matches": 0, "neg": 0, "negative_word": 0, "negated_head": 0}
            )
            for text, items in zip(load(orig)["modes"][mode], gold, strict=True):
                words = re.findall(r"\w+", text.lower())
                for word, role, head in items:
                    if not head:
                        continue
                    both = (
                        word in words
                        and head in words
                        and (word != head or words.count(word) > 1)
                    )
                    count["matches"] += int(both)
                    if role == "neg":
                        count["neg"] += int(both)
                        count["negative_word"] += int(word in words)
                        count["negated_head"] += int(head in words)
            controls[mode] = dict(count)
        if (
            controls["real"]["matches"] != result[panel]["all"]["both_words"]
            or controls["real"]["neg"] != result[panel]["neg"]["both_words"]
        ):
            raise ValueError("events disagree with surface recount")
        result[panel].update(controls)
    total = {
        k: {
            field: sum(t[k][field] for p, t in result.items() if p != "mp4")
            for field in result["test"][k]
        }
        for k in result["test"]
    }
    print("all", total)
    f = Path("endpoints11.json")
    if a.check and not f.exists():
        raise ValueError("no report")
    save(f, {"post_hoc": True, "panels": result, "total_excluding_mp4": total})


if __name__ == "__main__":
    run()
