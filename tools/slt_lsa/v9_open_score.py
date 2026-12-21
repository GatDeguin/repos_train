"""Audit the exploratory subword model independently of the fixed K/L/C panels."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from .corpus import catalog
from .train import tokens
from .transfer import digest
from .v6 import SEEDS
from .v6_score import average, load
from .v8 import Translator as V8
from .v8_score import parse
from .v9 import BASE, Translator, words
from .v9_data import save
from .v9_open import PANELS_D
from .v9_predict import MODES, STRESS, setup
from .v9_score import canonical, metrics
from .v9_train import EPOCHS


def missing_known(ref, pred, known, seen):
    total = Counter()
    for target, record in zip(ref, pred, strict=True):
        t = Counter(w for w in tokens(target) if w not in known)
        p = Counter(w for w in tokens(record["text"]) if w not in known)
        total.update(
            missing=t.total(),
            produced=p.total(),
            matched=(p & t).total(),
            not_in_fit=sum(v for w, v in t.items() if w not in seen),
            matched_outside_fit=sum(v for w, v in (p & t).items() if w not in seen),
            malformed=record["text"].count("\ufffd"),
        )
    return dict(total)


def roundtrip(texts, v):
    enc = [v.encode(t)[1:] for t in texts]
    return {
        "n": len(texts),
        "reconstructed": sum(
            words(v.decode(i)) == words(t) for i, t in zip(enc, texts, strict=True)
        ),
        "unknown": sum(i.count(3) for i in enc),
        "over96": sum(len(i) > 96 for i in enc),
        "max_steps": max(map(len, enc)),
    }


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "v8", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    g, _ = setup(a)
    root = a.out / "open"

    def emit(name, d):
        if a.check and not (root / name).is_file():
            raise ValueError("missing result")
        save(root / name, d)

    if digest(root / "training.json") != digest(a.out / "training.json"):
        raise ValueError("fit drift")
    preds = {k: {} for k in PANELS_D}
    seals = {}
    pieces = set()
    for s in SEEDS:
        name = f"D{s}"
        model = Translator(root / name)
        v = model.vocab
        cfg = model.config
        base = V8(a.v8 / "run8" / f"V{s}").net.state_dict()
        b = model.net.base.state_dict()
        if (
            cfg["arm"] != "D"
            or cfg["seed"] != s
            or cfg["epochs"] != EPOCHS
            or cfg["manifest"] != digest(root / "training.json")
            or set(base) != set(b)
            or any(not torch.equal(t, b[k]) for k, t in base.items())
            or any(digest(root / name / k) != h for k, h in cfg["hashes"].items())
        ):
            raise ValueError("model identity")
        pieces.add(cfg["hashes"]["pieces.model"])
        for k, packets in preds.items():
            file = root / k / (name + ".json")
            packet = load(file)
            modes = {"real", "swap"} if k == "train" else set(MODES)
            if k == "focus":
                modes.update(STRESS)
            out = packet["outputs"]
            if (
                packet["model"] != cfg["hashes"]["adapter.safetensors"]
                or packet["name"] != name
                or packet["audit"] != digest(root / k / "audit.json")
                or packet["audit"] != digest(a.out / k / "audit.json")
                or set(out) != modes
                or any(len(x) != len(g[k]) for x in out.values())
                or out["swap"] != [out["real"][i ^ 1] for i in range(len(g[k]))]
            ):
                raise ValueError("misaligned prediction")
            seals[k + "/" + name] = digest(file)
            packets[name] = out
    if len(pieces) != 1:
        raise ValueError("inconsistent BPE")
    emit("seals.json", seals)
    checks = roundtrip([r["text"] for r in catalog(a.csv).values()], v)
    print("catalog", checks, flush=True)
    known = set(v.table[4:BASE])
    seen = {w for r in g["fit"] for w in tokens(r["text"])}
    texts = {r["text"] for k in preds for r in g[k]}
    texts.update(
        x["text"]
        for q in preds.values()
        for d in q.values()
        for mode in d.values()
        for x in mode
    )
    texts.update(canonical(t) for t in list(texts))
    old, desc = parse(sorted(texts))
    result = {"catalog": checks, "panels": {}}
    ids = load(a.v8 / "run8/summary.json")["test_filtered"]["indices"]
    for label in (*PANELS_D, "test_filtered"):
        k = label.removesuffix("_filtered")
        ix = ids if k != label else list(range(len(g[k])))
        ref = [g[k][j]["text"] for j in ix]
        runs = {}
        for name, q in preds[k].items():
            runs[name] = {}
            for mode, d in q.items():
                data = [d[j] for j in ix]
                m = metrics(ref, data, old, desc)
                m["oov"] = missing_known(ref, data, known, seen)
                runs[name][mode] = m
        avg = average(list(runs.values()))
        result["panels"][label] = {
            "indices": ix,
            "runs": runs,
            "mean": avg,
            "codec": roundtrip(ref, v),
        }
        m = avg["real"]
        print(
            label,
            len(ix),
            round(m["content"] * 100, 3),
            round(m["wer"] * 100, 3),
            m["exact_clips"],
            m["exact_pairs"],
            m["semantic"]["successes"],
            m["oov"],
            flush=True,
        )
    emit("summary.json", result)


if __name__ == "__main__":
    main()
