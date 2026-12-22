"""Select only on historical diagnostics. Preserve old reference grouping."""

import json
from pathlib import Path

import numpy as np

from .localize_v30 import LOCK
from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v26_data import verify
from .v28_data import streams
from .v29_discriminative import infer, restore_e
from .v29_score import refs
from .v29_stress import FIT_E
from .v30_blind import KEYS, REFS, inputs
from .v30_data import DEV
from .v30_probe import trace
from .v30_score import sentence
from .v31_reader import KINDS, Reader, robust
from .v31_score import aggregate, catalog, evaluate, scalar


def historical(root, k):
    if k in KEYS:
        g = read(
            root / f"tracks30/{k}.json", read(root / "r30/lock.json", LOCK)["tracks"][k]
        )
        p = inputs(root, k, digest(root / f"tracks30/{k}.json"))
        rows = read(
            root / f"nuevo30/refs/{k}.json",
            read(root / "nuevo30/ref_hashes.json", REFS)[k],
        )
        return p, rows, g["fps"]
    return (
        streams(root, k),
        [
            {"frames": [a, b], "text": t}
            for a, b, t in json.loads((root / f"lsat30/dev/{k}.json").read_bytes())
        ],
        25,
    )


def fitstamps(root):
    return {kind: digest(root / f"r31/{kind}.json") for kind in ("local", "permuted")}


def develop(root):
    stamps = fitstamps(root)
    m = Reader(root, stamps)
    old = restore_e(root, FIT_E)
    retained = {k: infer(old, streams(root, k)) for k in DEV}
    verify(retained == refs(root))
    result = {}
    for k in DEV + KEYS:
        pair, rows, fps = historical(root, k)
        gold = catalog(rows, fps)
        modes = {}
        p, v = m.encode(pair)
        for mode in KINDS:
            z = robust(v, mode)
            modes[mode] = evaluate(gold, np.arange(len(z)) / 12.5, z, m.words)
        t, u = trace(m.writer, pair, "video")
        modes["v30"] = evaluate(gold, t, u[:, m.cols], m.words)
        result[k] = {"loc": modes}
    macro = {
        q: aggregate([v["loc"][q] for v in result.values()]) for q in [*KINDS, "v30"]
    }
    chosen = max(KINDS, key=lambda q: macro[q]["auc"] + 0.2 * macro[q]["mrr"])
    print(macro, chosen, flush=True)
    for k in DEV + KEYS:
        pair, rows, fps = historical(root, k)
        gold = catalog(rows, fps)
        for mode in [
            "reverse",
            "shuffle",
            "permuted",
            "hands_only",
            "face_only",
            "mask",
        ]:
            fake = mode == "permuted"
            p, v = m.encode(pair, "video" if fake else mode, fake)
            z = robust(v, chosen)
            result[k]["loc"][mode] = evaluate(
                gold, np.arange(len(z)) / 12.5, z, m.words
            )
        p, v = m.encode(pair)
        out = m.decode(p, v, chosen)
        result[k].update(
            pred=out,
            translation=scalar(sentence(rows), out, set(m.writer.vocab)),
            emitted=sum(bool(x["said"]) for x in out),
        )
    return save(
        root / "r31/dev.json",
        {
            "train": stamps,
            "retained": retained,
            "by": result,
            "macro": macro,
            "chosen": chosen,
        },
    )


if __name__ == "__main__":
    print(develop(Path(".")))
