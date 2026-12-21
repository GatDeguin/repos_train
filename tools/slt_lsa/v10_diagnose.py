"""After sealing, separate visual errors from losses in the text representation.

Reference-derived labels below are forbidden at visual inference. These
diagnostics cannot enter the model selection, the release gate or the viewer.
"""

import argparse
from pathlib import Path

import torch

from .corpus import sha
from .transfer import digest
from .v6_score import load
from .v8_score import parse
from .v9_data import save
from .v9_score import canonical, metrics
from .v10 import Translator, transform
from .v10_loop import aligned, targets
from .v10_predict import PANELS, panels, verify_media
from .v10_score import simple, verify

TRAIN = {
    "focus": "5f502e5d35d970ae75d45fccc371f5d687c4622ae6d14ff34543dc5582c5799d",
    "train": "399dbe1b30c504e800139803d3b031784fe86aefaeee78551fb224a19de4313a",
}


def measure(ref, result, paired):
    if not paired:
        return {k: simple(ref, v) for k, v in result.items()}
    texts = set(ref)
    for predictions in result.values():
        texts.update(d["text"] for d in predictions)
    texts.update(canonical(t) for t in list(texts))
    old, desc = parse(sorted(texts))
    return {k: metrics(ref, v, old, desc) for k, v in result.items()}


def replacements(z, y):
    if (
        z.shape != y.shape
        or z.ndim != 2
        or z.size(1) <= 2
        or not torch.isfinite(z).all()
    ):
        raise ValueError("incompatible scores")
    gold = y * 20 - 10
    return {
        "reference_operators": torch.cat((gold[:, :2], z[:, 2:]), 1),
        "reference_words": torch.cat((z[:, :2], gold[:, 2:]), 1),
        "reference_all": gold,
    }


def diagnose(a):
    seals = load(a.out / "seals.json")
    if set(seals) != set(PANELS):
        raise ValueError("require sealed predictions")
    model = Translator(a.out)
    selection = model.selection
    b = selection["selected"]["budget"]
    source = a.out / f"train-{b}.json"
    if digest(source) != selection["train"]:
        raise ValueError("wrong fit cohort")
    fit = {r["key"] for r in load(source)}
    root = a.out / "diagnostic"
    if not a.check:
        root.mkdir(exist_ok=True)
    summary = {}
    groups = panels(a)
    for name, h in TRAIN.items():
        audit = load(a.run9 / name / "audit.json")
        if sha("".join(d["key"] for d in audit).encode()) != h or any(
            d["key"] not in fit for d in audit
        ):
            raise ValueError("not a training diagnosis")
        groups[name] = audit

    def write(name, obj):
        path = root / (name + ".json")
        if a.check and not path.is_file():
            raise ValueError("missing diagnosis")
        save(path, obj)

    for name, audit in groups.items():
        keys = [r["key"] for r in audit]
        split = "dev" if name.endswith("dev") else "test"
        if name in TRAIN:
            split = "train"
            if not a.check:
                xs = verify_media(a.data, audit)

                def infer(m, xs=xs):
                    return model.detect([transform(x, m) for x in xs]).mean(0)

                write(
                    name + "_fit",
                    {
                        "keys": keys,
                        "model": digest(a.out / "frozen.json"),
                        "real": infer("real").tolist(),
                        "shuffle": infer("shuffle").tolist(),
                    },
                )
            record = load(root / (name + "_fit.json"))
            if record["keys"] != keys or record["model"] != digest(
                a.out / "frozen.json"
            ):
                raise ValueError("wrong training diagnosis")
            z = torch.tensor(record["real"])
            orig = model.language.generate(z)
            additional = {
                "shuffle": model.language.generate(torch.tensor(record["shuffle"])),
                "swap": [orig[i ^ 1] for i in range(len(orig))],
            }
        else:
            packet = verify(a.out, name, audit, seals)
            z = torch.tensor(packet["modes"]["real"]["logits"])
            orig = packet["modes"]["real"]["outputs"]
            additional = {}
        rows = aligned(a.csv, audit, split)
        y = targets(rows, model.concepts)
        altered = {k: model.language.generate(v) for k, v in replacements(z, y).items()}
        result = {"real": orig, **additional, **altered}
        write(
            name, {"keys": keys, "reference_assisted": list(altered), "outputs": result}
        )
        summary[name] = measure([r["text"] for r in rows], result, name != "novel")
        print(
            name,
            [
                (
                    k,
                    round(d["content"] * 100, 2),
                    d["exact_clips"],
                    d.get("semantic", {}).get("successes"),
                )
                for k, d in summary[name].items()
            ],
            flush=True,
        )
    write("summary", summary)


def main():
    p = argparse.ArgumentParser()
    for name in ("csv", "run9", "data", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--check", action="store_true")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    diagnose(p.parse_args())


if __name__ == "__main__":
    main()
