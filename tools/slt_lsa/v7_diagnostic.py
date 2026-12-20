"""Post-fit TRAIN contrast. Never select weights or thresholds with this diagnostic."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from .train import write
from .v6 import SEEDS
from .v6_inputs import load_one, plan
from .v6_score import average, load
from .v7_language import describe_many, parser
from .v7_predict import MODELS, generate, models
from .v7_score import metric


def main():
    p = argparse.ArgumentParser()
    for arg in ("csv", "prior", "root", "original", "marks", "out"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    rows = plan(a.csv, a.root, a.prior)["train"]
    items, audit = map(list, zip(*(load_one(a.root, r) for r in rows), strict=True))
    if audit != load(a.out / "training.json") or any(
        r["split"] != "train" for r in rows
    ):
        raise ValueError("wrong diagnosis split")
    outputs = {}
    for name, model, _ in models(a):
        if name[0] not in ("B", "P"):
            base = load_file(str(a.marks / ("B" + name[1:]) / "adapter.safetensors"))
            state = model.net.state_dict()
            if set(base) != {
                key for key in state if not key.startswith("roles.")
            } or any(not torch.equal(w, state[k]) for k, w in base.items()):
                raise ValueError("frozen parameters changed")
        outputs[name] = generate(model, items)
        print(name, len(items), "TRAIN", flush=True)
    ref = [r["text"] for r in rows]
    desc = describe_many(
        ref + [h["text"] for v in outputs.values() for h in v], parser()
    )
    results = {k: metric(ref, v, desc) for k, v in outputs.items()}
    means = {arm: average([results[f"{arm}{s}"] for s in SEEDS]) for arm in MODELS}
    write(
        a.out / "fit.json",
        {"runs": results, "arms": means, "cohort": "TRAIN", "backbones_verified": True},
    )


if __name__ == "__main__":
    main()
