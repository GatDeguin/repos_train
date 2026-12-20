"""Local TRAIN sentence targets. No captions or images are sent to a service."""

import argparse
import json
import os
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import torch

from .corpus import catalog, key, sha
from .expand import selection
from .transfer import digest

REV = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
SOURCE = (
    "https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/"
    + REV
    + "/"
)
HASH = {
    "config.json": "6300193cb75e01cf80c96decef7187dfb33094d97cc1490b7ead6ff134476e4e",
    "tokenizer_config.json": "5036ea374ffedd706e3bef33e2e0d6953cb868ef8a490e76e32ba0faa37a6b9b",
    "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
    "sentence_bert_config.json": "70f4448f31320443fe3557cacea5abf2dcc4915dda8c80646bec9f3bb0aa5a1f",
    "1_Pooling/config.json": "4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
    "special_tokens_map.json": "378eb3bf733eb16e65792d7e3fda5b8a4631387ca04d2015199c4d4f22ae554d",
    "model.safetensors": "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b",
}


def download(folder):
    for name, h in HASH.items():
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            tmp = dest.with_suffix(".part")
            with (
                urllib.request.urlopen(SOURCE + name, timeout=120) as r,
                tmp.open("wb") as f,
            ):
                shutil.copyfileobj(r, f, 2**20)
            if digest(tmp) != h:
                raise ValueError("wrong text checkpoint")
            tmp.replace(dest)
        if digest(dest) != h:
            raise ValueError("checkpoint changed")


@torch.inference_mode()
def embeddings(folder, texts):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoModel, AutoTokenizer

    download(folder)
    tokenizer = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    model = AutoModel.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False, use_safetensors=True
    ).eval()
    indices = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    result = np.zeros((len(texts), 384), dtype="f")
    for j in range(0, len(texts), 32):
        ids = indices[j : j + 32]
        x = tokenizer(
            [texts[i] for i in ids],
            padding=True,
            max_length=128,
            truncation=True,
            return_tensors="pt",
        )
        pooled = model(**x).last_hidden_state
        mask = x["attention_mask"].unsqueeze(-1)
        pooled = (pooled * mask).sum(1) / mask.sum(1)
        result[ids] = torch.nn.functional.normalize(pooled, dim=1).numpy()
    if not np.isfinite(result).all():
        raise ValueError("bad language target")
    return result


def main():
    p = argparse.ArgumentParser()
    for arg in ["csv", "training", "folder", "dest"]:
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    rows = catalog(a.csv)
    base = json.loads(a.training.read_bytes())
    existing = {t["key"] for t in base}
    train = [r for r in rows.values() if key(r) in existing] + selection(
        rows, base, 1536
    )["train"]
    if len(train) != 2474 or any(r["split"] != "train" for r in train):
        raise ValueError("only TRAIN captions allowed")
    train.sort(key=key)
    captions = [r["text"].strip() for r in train]
    z = embeddings(a.folder, captions)
    np.savez(
        a.dest,
        keys=[key(r) for r in train],
        texts=[sha(t.encode()) for t in captions],
        z=z,
        revision=REV,
    )
    print("TRAIN", z.shape, digest(a.dest), flush=True)


if __name__ == "__main__":
    main()
