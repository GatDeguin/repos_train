"""Negative control for memorization: flip two TRAIN captions before fitting C.

All weights from this corrupt-label experiment stay in a temporary directory.
This is not a model candidate. No held-out captions or predictions are used.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from .v6 import SEEDS
from .v6_score import load
from .v7_predict import generate
from .v8 import Translator as V8
from .v9 import START, Translator, extension, words
from .v9_data import groups, inputs, save
from .v9_train import memories, train


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "v8", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    g, records = groups(a.csv, a.v8, a.root)
    rows = [r.copy() for r in g["fit"]]
    focus = [rows.index(r) for r in g["focus"]]
    i, j = focus[:2]
    items, audit = inputs(rows, a.root, records)
    if audit != load(a.out / "training.json") or min(i, j) < 360:
        raise ValueError("unexpected support")
    probe = [items[i], items[j]]
    truth = [rows[i]["text"], rows[j]["text"]]
    base = V8(a.v8 / "run8" / f"V{a.seed}")
    if base.config["hashes"]["adapter.safetensors"] != START[SEEDS.index(a.seed)]:
        raise ValueError("wrong base")
    name = f"C{a.seed}"
    original = generate(Translator(a.out / name), probe)
    if original != load(a.out / "focus" / (name + ".json"))["outputs"]["real"][:2]:
        raise ValueError("failed positive control")
    rows[i]["text"], rows[j]["text"] = truth[::-1]
    lex = extension(base.vocab, rows)
    if lex != load(a.out / name / "model.json")["extra"]:
        raise ValueError("changed vocabulary")
    with TemporaryDirectory() as tmp:
        opt = SimpleNamespace(seed=a.seed, v8=a.v8, out=Path(tmp))
        save(opt.out / "training.json", audit)
        train(opt, base, memories(base.net, items), rows, focus, "C", lex)
        other = Translator(opt.out / name)
        output = generate(other, probe)
        result = {
            "control": "swapped_train_captions",
            "seed": a.seed,
            "keys": [audit[k]["key"] for k in (i, j)],
            "original": original,
            "flipped": output,
            "history": load(opt.out / name / "history.json"),
            "correct": [
                words(h["text"]) == words(t) for h, t in zip(output, truth, strict=True)
            ],
            "follows_corruption": [
                words(h["text"]) == words(t)
                for h, t in zip(output, truth[::-1], strict=True)
            ],
        }
        save(a.out / ("flip_" + name + ".json"), result)
        print("corrupt label followed", result["follows_corruption"], flush=True)


if __name__ == "__main__":
    main()
