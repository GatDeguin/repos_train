"""Open the parallel references only after the independent queries have been committed."""

import re
import sys
from itertools import combinations, permutations
from pathlib import Path
from statistics import mean

import numpy as np
from safetensors.numpy import load

from .v15_text_score import read
from .v21_data import save
from .v26_data import verify
from .v30_data import tokens
from .v30_dev import FIT
from .v30_score import STOP, edits, sentence
from .v31_blind import KEYS, digest, freeze
from .v31_score import aggregate, catalog, evaluate, scalar


def anchors_in_sentences(text):
    return [tokens(x) for x in re.split(r"[.!?]+(?=\s|$)", text) if len(tokens(x)) >= 4]


def candidate_pairs(ref):
    """Screen only. Human semantic equivalence is not inferred from edit distance."""
    out = []
    for a, b in combinations(KEYS, 2):
        for i, x in enumerate(anchors_in_sentences(ref[a])):
            for j, y in enumerate(anchors_in_sentences(ref[b])):
                if len((set(x) & set(y)) - STOP) < 2:
                    continue
                if edits(x, y)[0] == 1:
                    out.append([a, i, b, j])
    return out


def metrics(gold, data, words):
    out = {}
    for mode, curve in data.items():
        if mode == "v30_time":
            continue
        times = data["v30_time"] if mode == "v30" else np.arange(len(curve)) / 12.5
        r = evaluate(gold, times, curve, words)
        r["expected"] = sum(v["expected"] for v in r["detail"].values())
        out[mode] = r
    return out


def opened(root, lockhash, blindhash):
    verify(freeze(root) == lockhash)
    lock = read(root / "r31/lock.json", lockhash)
    blind = read(root / "r31/blind.json", blindhash)
    verify(
        blind["lock"] == lockhash
        and blind["passes"] == 2
        and set(blind["by"]) == set(KEYS)
    )
    words = read(root / "r31/local.json", lock["train"]["local"])["vocab"]
    vocab = set(read(root / "r30/fit.json", FIT)["models"][0]["vocab"])
    result = {}
    ref = {}
    for k in KEYS:
        path = root / f"r31/{k}.safetensors"
        verify(blind["curves"][k] == digest(path))
        data = load(path.read_bytes())
        meta = read(root / f"tracks31/{k}.json", lock["records"][k])
        a, b = meta["span"]
        folder = "alt31" if k != "n17_10" else "fresh31"
        cues = read(root / folder / f"refs/{k}.json", lock["refs"][k])
        gold = catalog(cues, meta["fps"], a)
        ref[k] = sentence(cues)
        local = metrics(gold, data, words)
        row = blind["by"][k]
        y = row["pred"]
        translation = {mode: scalar(ref[k], out, vocab) for mode, out in y.items()}
        trans = []
        for q in row["probes"]:
            trans.append(
                {
                    field: scalar(ref[k], [{"text": q["after_" + field]}], vocab)
                    for field in ("frames", "control_frames")
                }
            )
        result[k] = {
            "local": local,
            "translation": translation,
            "n_intervals": len(cues),
            "probe_translation": trans,
            "duration": (b - a) / meta["fps"],
            "accepted": sum(bool(x["text"]) for x in y["accepted"]),
            "windows": len(y["video"]),
        }
    cross = {k: {} for k in KEYS}
    for k, j in permutations(KEYS, 2):
        s = scalar(ref[j], blind["by"][k]["pred"]["video"], vocab)
        cross[k][j] = {key: s[key] for key in ("wer", "f1")}
    means = {
        m: {
            q: mean(r["translation"][m][q] for r in result.values())
            for q in ("wer", "f1")
        }
        for m in result[KEYS[0]]["translation"]
    }
    stats = {
        m: aggregate([r["local"][m] for r in result.values()])
        for m in result[KEYS[0]]["local"]
    }
    preferred = [
        k
        for k, r in result.items()
        if all(
            r["translation"]["video"]["wer"] < s["wer"]
            and r["translation"]["video"]["f1"] > s["f1"]
            for s in cross[k].values()
        )
    ]
    pairs = candidate_pairs(ref)
    minima = all(
        r["translation"][m]["wer"] < 0.35
        and r["translation"][m]["f1"] >= 0.75
        and r["translation"][m]["exact"] >= 2
        for r in result.values()
        for m in ("video", "3101", "3107")
    )
    possible = [
        k
        for k, r in result.items()
        if all(
            r["translation"][m]["complete"]
            for m in ("video", "3101", "3107", "accepted")
        )
    ]
    return save(
        root / "r31/report.json",
        {
            "lock": lockhash,
            "blind": blindhash,
            "by": result,
            "macro": means,
            "local": stats,
            "cross": cross,
            "preferred": preferred,
            "natural_candidates": pairs,
            "exact_and_supported": possible,
            "narrative_minima": minima,
            "release": False,
        },
    )


if __name__ == "__main__":
    print(opened(Path("."), *sys.argv[1:]))
