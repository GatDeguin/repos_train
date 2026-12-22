"""Post-opening repair of the vocabulary bottleneck. Fit only on V30 historical rows."""

import io
from pathlib import Path

import sentencepiece as sp

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v25_train import write_arrays
from .v26_data import verify
from .v30_data import build
from .v30_dev import FIT
from .v30_model import SEEDS, train


def encode(texts):
    buf = io.BytesIO()
    sp.SentencePieceTrainer.train(
        sentence_iterator=iter(texts),
        model_writer=buf,
        model_type="bpe",
        vocab_size=1024,
        character_coverage=1.0,
        num_threads=1,
        shuffle_input_sentence=False,
        normalization_rule_name="identity",
        minloglevel=2,
    )
    model = buf.getvalue()
    p = sp.SentencePieceProcessor(model_proto=model)
    seq = p.encode(texts, out_type=str)
    verify(all(p.decode(p.encode(t)) == t for t in texts))
    return model, [" ".join(r) for r in seq]


def fit(root):
    x, s, texts, h = build(root)
    verify(h == read(root / "r30/fit.json", FIT)["train"])
    b, seq = encode(texts)
    folder = root / "r30"
    path = folder / "bpe.model"
    if path.exists():
        verify(path.read_bytes() == b)
    else:
        path.write_bytes(b)
    print("pieces", sum(len(y.split()) for y in seq), flush=True)
    models = []
    for seed in SEEDS:
        state, rec = train(x, s, seq, seed)
        rec["weights"] = write_arrays(folder / f"piece{seed}.safetensors", state)
        models.append(rec)
    return save(
        folder / "pieces.json",
        {
            "after": "external_open",
            "train": h,
            "model": digest(path),
            "models": models,
            "code": digest(Path(__file__)),
        },
    )


if __name__ == "__main__":
    print(fit(Path(".")))
