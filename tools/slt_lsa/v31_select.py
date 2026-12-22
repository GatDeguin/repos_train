"""Sensitivity to local evidence strength on previously exposed recordings."""

from pathlib import Path
from statistics import mean

from .v15_text_score import read
from .v21_data import save
from .v26_data import verify
from .v30_blind import KEYS
from .v30_data import DEV
from .v30_score import sentence
from .v31_dev import Reader, historical, scalar

DEVSTAMP = "a1cc018ca8c6a6a200074d7081793fdf4676b7763850e2d1f9da31cf1b96c9ca"
SCALE = [0.0, 0.12, 0.25, 0.5, 1.0]


def select(root):
    d = read(root / "r31/dev.json", DEVSTAMP)
    m = Reader(root, d["train"])
    res = {}
    for key in DEV + KEYS:
        pair, rows, _ = historical(root, key)
        p, v = m.encode(pair)
        res[key] = {}
        for gain in SCALE:
            out = m.decode(p, v, d["chosen"], gain=gain)
            scores = scalar(sentence(rows), out, set(m.writer.vocab))
            if gain == 1.0:
                verify(out == d["by"][key]["pred"])
            res[key][str(gain)] = {
                "wer": scores["wer"],
                "f1": scores["f1"],
                "unsupported": scores["unmatched"],
                "emitted": sum(bool(r["said"]) for r in out),
            }
    values = {
        str(g): mean(r[str(g)]["f1"] - 0.35 * r[str(g)]["wer"] for r in res.values())
        for g in SCALE
    }
    # Keep V30 unchanged as comparator. Choose among interventions only.
    best = max(SCALE[1:], key=lambda g: values[str(g)])
    print(values, best)
    return save(
        root / "r31/choice.json",
        {"dev": DEVSTAMP, "gain": best, "values": values, "stats": res},
    )


if __name__ == "__main__":
    print(select(Path(".")))
