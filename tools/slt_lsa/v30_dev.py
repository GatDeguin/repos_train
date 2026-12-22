"""Choose only on four historical recordings and verify retention separately."""

import json
from pathlib import Path

from .v21_data import save
from .v26_data import verify
from .v28_data import streams
from .v29_discriminative import infer, restore_e
from .v29_score import refs
from .v29_stress import FIT_E
from .v30_data import DEV
from .v30_decode import VARIANTS, Translator
from .v30_score import assess, select, sentence

FIT = "6c2ec085d92b51d890eec7eba538e1d31987de60e4ef233e731109028a37917f"


def develop(root):
    m = Translator(root, FIT)
    old = restore_e(root, FIT_E)
    retained = {k: infer(old, streams(root, k)) for k in DEV}
    verify(retained == refs(root))
    ref = {
        k: " ".join(
            t for a, b, t in json.loads((root / f"lsat30/dev/{k}.json").read_bytes())
        )
        for k in DEV
    }
    raw = {}
    scores = {}
    for v in VARIANTS:
        raw[v] = {k: m.predict(streams(root, k), v) for k in DEV}
        scores[v] = {k: assess(ref[k], sentence(raw[v][k]), set(m.vocab)) for k in DEV}
        print(
            v,
            [
                (round(d["wer"], 3), round(d["f1"], 3), d["exact"], d["hyp_words"])
                for d in scores[v].values()
            ],
            flush=True,
        )
    chosen, values = select(scores)
    print(chosen, values)
    return save(
        root / "r30/dev.json",
        {
            "chosen": chosen,
            "values": values,
            "raw": raw,
            "scores": scores,
            "v29": retained,
        },
    )


if __name__ == "__main__":
    print(develop(Path(".")))
