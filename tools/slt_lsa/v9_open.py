"""Exploratory D: test a reversible BPE fallback under the same schedule as L."""

import argparse
from io import BytesIO
from pathlib import Path

import sentencepiece as sp
import torch

from .v6 import SEEDS
from .v8 import Translator as V8
from .v8_data import jobs
from .v9 import START, Pieces, Translator, words
from .v9_data import inputs, save
from .v9_predict import panel, setup
from .v9_train import memories, train

PANELS_D = ("focus", "prospect", "test", "unseen", "train")


def piece_model(rows, base):
    known = set(base.table[4:])
    if any(r["split"] != "train" for r in rows):
        raise ValueError("training only")
    corpus = [w for r in rows for w in words(r["text"]) if w not in known]
    out = BytesIO()
    sp.SentencePieceTrainer.train(
        sentence_iterator=iter(corpus),
        model_writer=out,
        model_type="bpe",
        vocab_size=768,
        byte_fallback=True,
        character_coverage=1.0,
        unk_id=0,
        bos_id=-1,
        eos_id=-1,
        pad_id=-1,
        num_threads=1,
        shuffle_input_sentence=False,
        normalization_rule_name="identity",
        minloglevel=2,
    )
    return out.getvalue()


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "v8", "root", "stress", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", type=int, required=True, choices=SEEDS)
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    a.wait = 0
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    g, records = setup(a)
    rows = g["fit"]
    basepath = a.v8 / "run8" / f"V{a.seed}"
    base = V8(basepath)
    if base.config["hashes"]["adapter.safetensors"] != START[SEEDS.index(a.seed)]:
        raise ValueError("unexpected source")
    a.out.mkdir(exist_ok=True, parents=True)
    if not a.replay:
        raw = piece_model(
            [r for r, h in jobs(a.csv, a.v8 / "prior/units5/training.json")], base.vocab
        )
        vocab = Pieces(basepath / "es.model", raw)
        if any(
            words(vocab.decode(vocab.encode(r["text"])[1:])) != words(r["text"])
            for r in rows
        ):
            raise ValueError("fit roundtrip failed")
        items, audit = inputs(rows, a.root, records)
        save(a.out / "training.json", audit)
        train(
            a,
            base,
            memories(base.net, items),
            rows,
            [rows.index(r) for r in g["focus"]],
            "D",
            [],
            raw,
        )
    name = f"D{a.seed}"
    model = Translator(a.out / name)
    for k in PANELS_D:
        panel(a, k, g[k], records, [(name, model)])


if __name__ == "__main__":
    main()
