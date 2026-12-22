"""Exploratory control after opening V31. Can the previous BPE reader spell and translate?"""

from pathlib import Path
from statistics import mean

from .decode_pieces_v30 import Translator, possible
from .regions_v31 import LOCK, REPORT
from .v15_text_score import read
from .v21_data import save
from .v30_data import tokens
from .v30_decode import MODES
from .v30_score import sentence
from .v31_blind import KEYS, get_pair
from .v31_score import scalar

WEIGHTS = "512442d5bdb093ac1f4591aaae7509d9bd410023477bf8c60b5bacf79e5e3b18"


def run(root):
    lock = read(root / "r31/lock.json", LOCK)
    read(root / "r31/report.json", REPORT)
    model = Translator(root, WEIGHTS)
    pred = {}
    for k in KEYS:
        pair = get_pair(root, k, lock["records"][k])
        pred[k] = {m: model.predict(pair, m) for m in MODES}
    raw = save(
        root / "r31/subwords.json", {"pred": pred, "weights": WEIGHTS, "after": REPORT}
    )
    data = {}
    for k in KEYS:
        folder = "alt31" if k != "n17_10" else "fresh31"
        ref = sentence(read(root / folder / f"refs/{k}.json", lock["refs"][k]))
        lex = set(model.vocab)
        allowed = {w for w in tokens(ref) if possible(w, lex)}
        data[k] = {m: scalar(ref, r, allowed) for m, r in pred[k].items()}
    macro = {
        m: {q: mean(r[m][q] for r in data.values()) for q in ("f1", "wer")}
        for m in MODES
    }
    return save(
        root / "r31/spelling.json",
        {"by": data, "raw": raw, "macro": macro, "exploratory": True},
    )


if __name__ == "__main__":
    print(run(Path(".")))
