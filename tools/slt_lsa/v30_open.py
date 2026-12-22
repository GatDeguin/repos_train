"""Post-seal assessment only. References must never enter hypothesis generation."""

import sys
from pathlib import Path
from statistics import mean

from safetensors.numpy import load

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v26_data import verify
from .v30_blind import KEYS, PROBE, REFS, TRIALS, freeze
from .v30_dev import FIT
from .v30_probe import evaluate
from .v30_score import assess, sentence

NULL = ("prior", "static", "zero", "mask", "shuffle", "reverse")
GROUPS = ("", "3001_", "3007_")


def clean(r):
    if r["wer"] >= 0.35 or r["f1"] < 0.75 or r["exact"] < 2 or r["unmatched"]:
        return False
    # Even a lexical pass would need a semantic audit. A zero-error transcript is sufficient.
    return r["reference"] == r["generated"] and r["edits"] == 0


def gate(by, cross, prefix):
    video = prefix + "video"
    gain = {
        m: mean(r[video]["f1"] - r[prefix + m]["f1"] for r in by.values()) for m in NULL
    }
    good = []
    own = []
    for k, r in by.items():
        v = r[video]
        p = r[prefix + "prior"]
        if v["wer"] < p["wer"] and v["f1"] > p["f1"]:
            good.append(k)
        if all(
            v["f1"] > alt["f1"] and v["wer"] < alt["wer"]
            for alt in cross[k][video].values()
        ):
            own.append(k)
    return {
        "gain": gain,
        "better": good,
        "own": own,
        "passed": bool(
            len(good) >= 2 and len(own) == len(by) and min(gain.values()) >= 0.05
        ),
    }


def assessment(root, stamp, blind):
    verify(stamp == freeze(root))
    lock = read(root / "r30/lock.json", stamp)
    raw = read(root / "r30/blind.json", blind)
    verify(
        raw["lock"] == stamp and raw["passes"] == 2 and set(raw["pred"]) == set(KEYS)
    )
    verify(all(set(row) == {x[0] for x in TRIALS} for row in raw["pred"].values()))
    path = root / "r30/probe.safetensors"
    verify(digest(path) == raw["probe"])
    curves = load(path.read_bytes())
    rec = read(root / "r30/fit.json", FIT)["models"][0]
    vocab = set(rec["vocab"])
    hashes = read(root / "nuevo30/ref_hashes.json", REFS)
    cues = {k: read(root / f"nuevo30/refs/{k}.json", hashes[k]) for k in KEYS}
    ref = {k: sentence(cues[k]) for k in KEYS}
    by = {}
    cross = {}
    probe = {}
    for k in KEYS:
        y = {mode: sentence(rows) for mode, rows in raw["pred"][k].items()}
        by[k] = {mode: assess(ref[k], h, vocab) for mode, h in y.items()}
        cross[k] = {
            mode: {
                other: assess(ref[other], y[mode], vocab)
                for other in KEYS
                if other != k
            }
            for mode in [g + "video" for g in GROUPS]
        }
        fps = read(root / f"tracks30/{k}.json", lock["tracks"][k])["fps"]
        probe[k] = {
            mode: evaluate(
                cues[k], fps, rec["vocab"], rec["df"], curves[k], curves[k + "_" + mode]
            )
            for mode in PROBE
        }
    checks = {g or "both": gate(by, cross, g) for g in GROUPS}
    signals = all(row["passed"] for row in checks.values())
    clear = all(clean(row[g + "video"]) for row in by.values() for g in GROUPS)
    macro = {
        m: {q: mean(row[m][q] for row in by.values()) for q in ("wer", "f1")}
        for m, _, _ in TRIALS
    }
    counts = {
        m: {
            q: sum(row[m][q] for row in by.values())
            for q in (
                "ref_words",
                "hyp_words",
                "content",
                "ref_content",
                "hits",
                "unmatched",
                "outside",
                "outside_content",
                "exact",
                "sentences",
                "edits",
                "substitutions",
                "omissions",
                "insertions",
            )
        }
        for m, _, _ in TRIALS
    }
    result = {
        "by": by,
        "cross": cross,
        "checks": checks,
        "probe": probe,
        "macro": macro,
        "counts": counts,
        "v29": raw["v29"],
        "signal": signals,
        "narrative_minima": all(
            row[g + "video"]["wer"] < 0.35
            and row[g + "video"]["f1"] >= 0.75
            and row[g + "video"]["exact"] >= 2
            for row in by.values()
            for g in GROUPS
        ),
        "narrative_exact_certified": clear and signals,
        "release": False,
        "blind": blind,
        "lock": stamp,
    }
    return save(root / "r30/report.json", result)


if __name__ == "__main__":
    print(assessment(Path("."), *sys.argv[1:]))
