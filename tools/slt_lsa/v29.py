"""Fit, seal, then open pose-only predictions without scoring them."""

import argparse
from pathlib import Path

from safetensors.numpy import load

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v25_train import write_arrays
from .v26_data import verify
from .v29_data import (
    BROAD,
    CAL,
    FOCUS,
    GREET,
    LITERAL,
    STUDY,
    TEST,
    UNSEEN,
    controls,
    data,
    held_frames,
    inspect,
    panel,
    resample,
)
from .v29_model import build, decide, train_verb


def variants():
    early = {"laguna negra": ("ti0", 2686, 2718), "bahía lapataia": ("ti1", 3070, 3118)}
    out = {}
    for k, spec in [
        ("A", FOCUS),
        ("broad", BROAD),
        ("literal", LITERAL),
        ("early", early),
    ]:
        out[k] = (dict(list(spec.items())[:2]), "joint")
    for k in ("change", "posture", "mask"):
        out[k] = (out["A"][0], k)
    out["four"] = (FOCUS, "joint")
    for k in ("joint", "change", "posture", "mask"):
        out["dev_" + k] = (dict(list(FOCUS.items())[2:]), k)
    return out


def fingerprint():
    return {
        p.name: digest(p)
        for p in [
            Path(__file__).with_name("v29" + s + ".py") for s in ("", "_data", "_model")
        ]
    }


def train(root):
    stem, sources = inspect(root)
    bank = data(root, GREET + CAL)
    verb = train_verb(bank)
    output = root / "r29"
    output.mkdir(exist_ok=True)
    frozen = {}
    for name, (spec, kind) in variants().items():
        params, meta = build(bank, spec, stem, kind, verb)
        meta["weights"] = write_arrays(output / (name + ".safetensors"), params)
        frozen[name] = meta
    return save(
        output / "fit.json",
        {
            "models": frozen,
            "code": fingerprint(),
            "train": GREET,
            "calibration": CAL,
            "hashes": {k: sources[k]["source"] for k in bank},
        },
    )


def restore(root, stamp):
    out = root / "r29"
    info = read(out / "fit.json", stamp)
    verify(info["code"] == fingerprint())
    for name, meta in info["models"].items():
        path = out / (name + ".safetensors")
        verify(digest(path) == meta["weights"])
        yield name, (load(path.read_bytes()), meta)


def suite(bank, positives, frames):
    tests = panel(bank, positives)
    for k in positives:
        if k in frames:
            tests[k + "_tight"] = resample(bank[k], *frames[k])
        for name in controls(bank[k][0][:75]):
            tests[k + "_" + name] = [controls(x[:75])[name] for x in bank[k]]
    return tests


def call(model, pair):
    return [decide(*model, x) for x in pair]


def predict(root, stamp):
    inspect(root)
    test = data(root, TEST + UNSEEN)
    sets = [
        suite(test, TEST, held_frames(root)),
        suite(data(root, STUDY + UNSEEN), STUDY, {}),
    ]
    pred = {}
    for k, m in restore(root, stamp):
        tests = sets[int(k.startswith("dev_"))]
        pred[k] = {q: call(m, pair) for q, pair in tests.items()}
        verify(all(call(m, pair) == pred[k][q] for q, pair in reversed(tests.items())))
    return save(
        root / "r29/open.json", {"fit": stamp, "pred": pred, "reverse_order": True}
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fit", help="Hash required to open previously frozen readers.")
    p.add_argument("--root", type=Path, default=Path("."))
    a = p.parse_args()
    print(predict(a.root, a.fit) if a.fit else train(a.root))


if __name__ == "__main__":
    main()
