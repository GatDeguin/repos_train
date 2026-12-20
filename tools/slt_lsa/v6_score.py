"""Rescore signed-off generations and matched controls. Text indicators are weak labels."""

import argparse
import json
import re
from pathlib import Path
from statistics import mean, median

import numpy as np

from .assessment import lexical_f1
from .corpus import catalog, key, sha
from .evaluate import edit
from .train import tokens, write
from .transfer import digest
from .v6 import ARMS, SEEDS
from .v6_data import NEG, build, labels, seconds
from .v6_inputs import check_groups
from .v6_pixels import subset
from .v6_train import SOURCE

COMMON = {
    "a",
    "con",
    "de",
    "del",
    "el",
    "en",
    "es",
    "la",
    "las",
    "los",
    "no",
    "para",
    "por",
    "que",
    "se",
    "un",
    "una",
    "y",
}
EXCLUDE = (
    COMMON
    | NEG
    | {
        "qué",
        "quién",
        "quiénes",
        "cuál",
        "cuáles",
        "cómo",
        "dónde",
        "cuándo",
        "porqué",
        "cuánto",
        "cuánta",
        "cuántos",
        "cuántas",
        "adónde",
    }
)
NAMES = ["V5"] + [f"{a}{s}" for s in SEEDS for a in ARMS]


def load(p):
    return json.loads(p.read_bytes())


def indicators(text):
    a, b = labels(text)
    return [a, b, int(bool(re.search(r"¿[^¿?]*\w[^¿?]*\?", text)))]


def summary(reference, prediction):
    n = len(reference)
    if len(prediction) != n or n % 2 or not n:
        raise ValueError("bad panel")
    refs = [indicators(r) for r in reference]
    hyps = [p["text"] for p in prediction]
    pred = [indicators(h) for h in hyps]
    content = [lexical_f1(r, h, COMMON) for r, h in zip(reference, hyps, strict=True)]
    hits = [lexical_f1(r, h, EXCLUDE) > 0 for r, h in zip(reference, hyps, strict=True)]
    pairs = [(tokens(r), tokens(h)) for r, h in zip(reference, hyps, strict=True)]
    res = {
        "n": n,
        "word": mean(
            lexical_f1(r, h, set()) for r, h in zip(reference, hyps, strict=True)
        ),
        "content": mean(content),
        "wer": sum(edit(a, b) for a, b in pairs)
        / max(1, sum(len(a) for a, _ in pairs)),
        "exact": sum(a == b for a, b in pairs),
        "hits": sum(hits),
    }
    for k, field in enumerate(["neg", "question", "complete_question"]):
        tp = sum(bool(a[k] and b[k]) for a, b in zip(refs, pred, strict=True))
        fp = sum(bool(not a[k] and b[k]) for a, b in zip(refs, pred, strict=True))
        fn = sum(bool(a[k] and not b[k]) for a, b in zip(refs, pred, strict=True))
        idx = [i for i in range(n) if refs[i][k]]
        if any(refs[i ^ 1][k] for i in idx):
            raise ValueError("two positives")
        both = [i for i in idx if pred[i][k] and not pred[i ^ 1][k]]
        strict = [
            i
            for i in both
            if hits[i]
            and hits[i ^ 1]
            and all(pred[j][:2] == refs[j][:2] for j in (i, i ^ 1))
            and (k == 0 or pred[i][2])
        ]
        res[field] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "pairs": len(idx),
            "both": len(both),
            "strict": len(strict),
        }
        if k < 2 and "prob" in prediction[0]:
            d = [prediction[i]["prob"][k] - prediction[i ^ 1]["prob"][k] for i in idx]
            pos = [p["prob"][k] >= 0.5 for p in prediction]
            res[field].update(
                wins=sum(x > 1e-6 for x in d),
                ties=sum(abs(x) <= 1e-6 for x in d),
                aux_tp=sum(pos[i] for i in idx),
                aux_fp=sum(pos) - sum(pos[i] for i in idx),
            )
    return res


def duration(train, rows):
    sizes = np.log([seconds(r) for r in train])
    truth = np.asarray([labels(r["text"]) for r in train])
    out = []
    for r in rows:
        w = np.exp(-0.5 * ((sizes - np.log(seconds(r))) / 0.3) ** 2)
        out.append({"prob": (w @ truth / w.sum()).tolist(), "text": ""})
    values = summary([r["text"] for r in rows], out)
    return {
        k: {f: values[k][f] for f in ["wins", "ties", "pairs"]}
        for k in ["neg", "question"]
    }


def average(vals):
    if isinstance(vals[0], dict):
        return {k: average([v[k] for v in vals]) for k in vals[0]}
    return mean(vals)


def summarize_modes(rows, sealed):
    ref = [r["text"] for r in rows]
    result = {
        name: {mode: summary(ref, out) for mode, out in sets.items()}
        for name, sets in sealed.items()
    }
    avg = {a: average([result[f"{a}{s}"] for s in SEEDS]) for a in ARMS}
    return result, avg


def verify_rows(rows, audit):
    if len(rows) != len(audit) or len(rows) % 2:
        raise ValueError("panel length")
    for i, (r, a) in enumerate(zip(rows, audit, strict=True)):
        if (
            key(r) != a["key"]
            or sha(r["video_ref"].encode()) != a["episode"]
            or abs(seconds(r) - a["seconds"]) > 1e-6
            or a["episode"] != audit[i ^ 1]["episode"]
        ):
            raise ValueError("source alignment")
        if (
            not 0 <= a["observed"] <= a["samples"]
            or a["samples"] != (a["frames"] + 1) // 2
        ):
            raise ValueError("invalid support")
        if i % 2 == 0:
            y = np.array(labels(r["text"])) + labels(rows[i + 1]["text"])
            if y.sum() != 1:
                raise ValueError("mismatched pair")


def digest_check(root, folder, name, prior, src):
    checkpoint = prior / "units5" if name == "V5" else root / name
    if (
        src["name"] != name
        or src["audit"] != digest(folder / "audit.json")
        or src["model"] != digest(checkpoint / "adapter.safetensors")
    ):
        raise ValueError("seal")
    z = src["outputs"]
    if set(z) != (
        {"real", "swap", "blank"} | ({"cross", "without"} if name[0] in "BC" else set())
    ):
        raise ValueError("missing modes")
    if z["swap"] != [z["real"][i ^ 1] for i in range(len(z["real"]))]:
        raise ValueError("wrong swaps")
    if name != "V5":
        cfg = load(checkpoint / "model.json")
        if (
            cfg["arm"] + str(cfg["seed"]) != name
            or cfg["source"] != SOURCE
            or cfg["manifest"] != digest(root / "training.json")
            or any(digest(checkpoint / k) != v for k, v in cfg["hashes"].items())
        ):
            raise ValueError("incorrect model")
    return z


def run(csv, prior, root, panels):
    groups = build(catalog(csv), prior)
    training = load(root / "training.json")
    verify_rows(groups["train"], training)
    prior_fit = load(prior / "units5/training.json")
    if any(digest(prior / "units5" / k) != v for k, v in SOURCE.items()):
        raise ValueError("V5 mismatch")
    source = {r["key"]: r for r in prior_fit}
    if any(source[r["key"]]["pose"] != r["pose"] for r in training):
        raise ValueError("fit mismatch")
    seen = [prior_fit]
    result = {}
    for panel in panels:
        folder = root / panel
        rows = subset(groups) if panel == "pixels" else groups[panel]
        audit = load(folder / "audit.json")
        verify_rows(rows, audit)
        if panel != "pixels":
            seen.append(audit)
            check_groups(seen, prior=True)
            check_groups([training] + seen[1:])
        else:
            main = {
                r["key"]: r["video"]
                for p in ("dev", "test")
                for r in load(root / p / "audit.json")
            }
            if any(main[a["key"]] != a["video"] for a in audit):
                raise ValueError("pixel subset changed")
        sealed = {
            name: digest_check(
                root, folder, name, prior, load(folder / (name + ".json"))
            )
            for name in NAMES
        }
        runs, means = summarize_modes(rows, sealed)
        episodes = {}
        for ep in sorted({a["episode"] for a in audit}):
            ids = [i for i, r in enumerate(audit) if r["episode"] == ep]
            parts = {
                name: {"real": [out["real"][i] for i in ids]}
                for name, out in sealed.items()
            }
            _, sub = summarize_modes([rows[j] for j in ids], parts)
            episodes[ep] = {a: sub[a]["real"] for a in ARMS}
        result[panel] = {
            "n": len(rows),
            "median_gap": median(
                abs(seconds(r) - seconds(rows[i ^ 1])) for i, r in enumerate(rows)
            ),
            "observed": sum(a["observed"] for a in audit),
            "samples": sum(a["samples"] for a in audit),
            "absent": sum(not a["observed"] for a in audit),
            "duration": duration(groups["train"], rows),
            "runs": runs,
            "arms": means,
            "episodes": episodes,
        }
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("prior", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pixels", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    result = run(
        a.csv, a.prior, a.out, ["dev", "test"] + (["pixels"] if a.pixels else [])
    )
    dest = a.out / "summary.json"
    if a.check:
        if load(dest) != result:
            raise ValueError("score mismatch")
    else:
        write(dest, result)
    for k, v in result.items():
        for arm, r in v["arms"].items():
            m = r["real"]
            print(k, arm, m["content"], m["wer"], m["neg"], m["question"])


if __name__ == "__main__":
    main()
