"""Hold out ten complete TRAIN broadcasts from both language realizers."""

import argparse
from pathlib import Path

import torch

from .corpus import key, sha
from .transfer import digest
from .v9_data import save
from .v11 import Realizers
from .v11_realizer import ARMS, SEEDS, source
from .v11_roles import MODES


def main():
    p = argparse.ArgumentParser()
    for k in ["csv", "training", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit, held, events = source(a.csv, a.training, a.out)
    language = Realizers(a.out)
    keys = list(map(key, held))
    if language.train != sha("".join(map(key, fit)).encode()) or language.held != sha(
        "".join(keys).encode()
    ):
        raise ValueError("wrong held cohort")
    observations = [events[k] for k in keys]

    def emit(m, s=None):
        if a.replay:
            reordered = [list(reversed(e)) for e in reversed(observations)]
            vals = []
            for i in range(0, len(observations), 37):
                vals.extend(language.generate(reordered[i : i + 37], m, s))
            out = vals[::-1]
        else:
            out = language.generate(observations, m, s)
        print(m, s, len(out), flush=True)
        return out

    result = {
        "keys": keys,
        "checkpoints": language.cards,
        "modes": {m: emit(m) for m in MODES},
        "seeds": {str(s): {m: emit(m, s) for m in ARMS} for s in SEEDS},
    }
    dest = a.out / "holdout.json"
    if a.replay and not dest.exists():
        raise ValueError("missing prior predictions")
    save(dest, result)
    save(a.out / "holdout_seal.json", {"sha": digest(dest)})
    print(digest(dest), flush=True)


if __name__ == "__main__":
    main()
