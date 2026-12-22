"""Apply the same time interventions to a separately fitted Spanish decoder."""

import argparse
from pathlib import Path

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v23 import ALERT, ROUTES, inputs
from .v23_motion import intervene
from .v23_score import verified
from .v23_text import load_group


def versions(x, row):
    start = row["start"]
    out = {"real": x}
    for win, tag in [("window", "selected"), ("control", "matched")]:
        a, b = row["archive"][win]
        if not 0 <= a < b <= row["end"] - start:
            raise ValueError("outside segment")
        for action, suffix in [("turn", ""), ("bridge", "_bridge")]:
            z = x.copy()
            z[start : row["end"]] = intervene(x[start : row["end"]], [a, b], action)
            out[tag + suffix] = z
    return out


def run(root, out):
    rows, task, _, original = verified(root, out)
    _, _, tracks = inputs(root)
    folder = root / "open23"
    h = digest(folder / "blind.json")
    seal = read(folder / "blind.json", h)
    free = read(folder / "real.json", seal["outputs"]["real"])
    alerts = set(read(folder / "excluded.json", seal["excluded"]))
    if not ALERT <= alerts:
        raise ValueError("media alert lost")
    ids = sorted(
        set(task["pair"] + task["brief"] + task["outside"] + [task["paraphrase"]])
    )
    result = {}
    for g in sorted({rows[i]["group"] for i in ids}):
        mode = folder / "models" / str(g)
        b = read(mode / "blind.json", seal["models"][str(g)])
        rec = b["receipt"]
        if (
            set(rec["train"])
            != {i for i, r in enumerate(rows) if r["group"] != g and i not in alerts}
            or rec["config"] != digest(mode / "config.json")
            or rec["weights"] != digest(mode / "state.npz")
        ):
            raise ValueError("wrong decoder or training set")
        decoder = load_group(root, g)
        for i in ids:
            if rows[i]["group"] != g:
                continue
            result[i] = {}
            for route, x in zip(ROUTES, tracks[i][2:], strict=True):
                v = versions(x, original[i])
                result[i][route] = dict(
                    zip(v, decoder.predict(list(v.values())), strict=True)
                )
            if result[i]["archive"]["real"] != free[str(i)]:
                raise ValueError("replay changed original Spanish")
    return save(
        out / "spanish_seal.json",
        {
            "spanish": save(out / "spanish.json", result),
            "reader": digest(out / "seal.json"),
            "decoder": h,
            "release": False,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("r23"))
    args = p.parse_args()
    print(run(args.root, args.out))
