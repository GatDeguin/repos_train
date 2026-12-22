"""Evaluation of the post-opening subword repair on previously exposed data."""

import sys
from pathlib import Path
from statistics import mean

import numpy as np
import sentencepiece as sp
import torch
from safetensors.numpy import load
from scipy.sparse import csr_matrix

from . import pieces_v30
from .localize_v30 import LOCK, REPORT
from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v26_data import verify
from .v30_blind import KEYS, REFS, inputs
from .v30_data import features, tokens
from .v30_decode import LEX, MODES, VARIANTS, alter, generate, spans
from .v30_dev import FIT
from .v30_lex import restore, score
from .v30_model import Reader, configure, norm
from .v30_score import assess, sentence


def join(pieces):
    return " ".join("".join(pieces).replace("▁", " ").split())


def possible(w, v):
    # Can the output projection spell this word? Search every possible segmentation.
    s = "▁" + w
    reachable = {0}
    for i in range(len(s)):
        if i in reachable:
            for j in range(i + 1, len(s) + 1):
                if s[i:j] in v:
                    reachable.add(j)
    return len(s) in reachable


class Translator:
    def __init__(self, root, stamp):
        configure(3001)
        r = root / "r30"
        meta = read(r / "pieces.json", stamp)
        verify(
            meta["code"] == digest(Path(pieces_v30.__file__))
            and meta["model"] == digest(r / "bpe.model")
        )
        fit = read(r / "fit.json", FIT)
        verify(meta["train"] == fit["train"])
        self.vocab = meta["models"][0]["vocab"]
        self.df = np.array(meta["models"][0]["df"])
        self.models = []
        for rec in meta["models"]:
            path = r / f"piece{rec['seed']}.safetensors"
            verify(digest(path) == rec["weights"] and rec["vocab"] == self.vocab)
            weights = load(path.read_bytes())
            stats = weights.pop("stats")
            if self.models:
                verify(np.array_equal(stats, self.stats))
            self.stats = stats
            net = Reader(len(self.vocab))
            net.load_state_dict({k: torch.tensor(v) for k, v in weights.items()})
            self.models.append(net.eval())
        bank = restore(root, LEX, fit["models"][0]["vocab"])
        corpus = read(r / "train.json", meta["train"])["texts"]
        self.n = len(corpus)
        p = sp.SentencePieceProcessor(model_proto=(r / "bpe.model").read_bytes())
        lines = p.encode(corpus, out_type=str)
        verify([join(row) for row in lines] == corpus)
        lookup = {w: i for i, w in enumerate(self.vocab)}
        ii, jj = zip(
            *[(i, lookup[w]) for i, row in enumerate(lines) for w in sorted(set(row))],
            strict=True,
        )
        bank["index"] = csr_matrix(
            (np.ones(len(ii), dtype="f"), (ii, jj)), shape=(self.n, len(lookup))
        )
        self.bank = bank

    def predict(self, pair, mode, seed=None):
        pair = alter(pair, mode)
        cfg = VARIANTS["long"]
        windows = spans(min(map(len, pair)), cfg[0])
        f = np.stack([[features(x[a:b]) for x in pair] for a, b in windows])
        x = norm(f, self.stats)
        lex = score(self.bank, x.mean(1)) if mode != "prior" else None
        net = self.models if seed is None else [self.models[seed]]
        y = generate(
            net,
            torch.tensor(x),
            lex,
            self.df,
            self.n,
            cfg,
            prior=mode == "prior",
            limit=52,
        )
        return [
            {"frames": [2 * a, 2 * b], "text": join([self.vocab[j] for j in ids])}
            for (a, b), ids in zip(windows, y, strict=True)
        ]


def experiment(root, stamp):
    lock = read(root / "r30/lock.json", LOCK)
    prior = read(root / "r30/report.json", REPORT)
    m = Translator(root, stamp)
    pred = {}
    for k in KEYS:
        pair = inputs(root, k, lock["tracks"][k])
        pred[k] = {mode: m.predict(pair, mode) for mode in MODES}
        for i, seed in enumerate([3001, 3007]):
            for mode in ("video", "prior"):
                pred[k][str(seed) + "_" + mode] = m.predict(pair, mode, i)
        print("exploratory", k, flush=True)
    raw = save(
        root / "r30/pieces_raw.json",
        {"fit": stamp, "after": REPORT, "code": digest(Path(__file__)), "pred": pred},
    )
    hashes = read(root / "nuevo30/ref_hashes.json", REFS)
    scores = {}
    for k in KEYS:
        ref = sentence(read(root / f"nuevo30/refs/{k}.json", hashes[k]))
        lex = set(m.vocab)
        reachable = {w for w in tokens(ref) if possible(w, lex)}
        scores[k] = {
            mode: assess(ref, sentence(rows), reachable)
            for mode, rows in pred[k].items()
        }
    macro = {
        mode: {q: mean(s[mode][q] for s in scores.values()) for q in ("wer", "f1")}
        for mode in pred[KEYS[0]]
    }
    delta = {q: macro["video"][q] - prior["macro"]["video"][q] for q in ("wer", "f1")}
    return save(
        root / "r30/pieces_report.json",
        {
            "by": scores,
            "raw": raw,
            "macro": macro,
            "change": delta,
            "release": False,
            "independent": False,
        },
    )


if __name__ == "__main__":
    print(experiment(Path("."), sys.argv[1]))
