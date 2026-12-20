"""Quantify memorization on the same 360 training clips as V6 and V7."""

from pathlib import Path

import torch

from .v6 import SEEDS
from .v6_inputs import load_one, plan
from .v6_score import load
from .v7_predict import generate
from .v7_score import metric
from .v8_contrast import evaluate
from .v8_predict import MODELS, args, model, save
from .v8_score import mean_arms, parse


def main():
    p = args()
    p.add_argument("prior", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    rows = plan(a.csv, a.root, a.prior)["train"]
    items, audit = map(list, zip(*(load_one(a.root, r) for r in rows), strict=True))
    if (
        audit != load(a.seven / "training.json")
        or len(rows) != 360
        or any(r["split"] != "train" for r in rows)
    ):
        raise ValueError("wrong training support")
    predictions = {}
    for s in SEEDS:
        for arm in MODELS:
            m, h = model(a, arm, s)
            name = f"{arm}{s}"
            predictions[name] = generate(m, items)
            print(name, h, flush=True)
    save(a.out / "fitted.json", predictions)
    ref = [r["text"] for r in rows]
    old, desc = parse(
        ref + [r["text"] for outputs in predictions.values() for r in outputs]
    )
    runs = {
        k: dict(
            metric(ref, out, old),
            semantic=evaluate(ref, [r["text"] for r in out], desc),
        )
        for k, out in predictions.items()
    }
    report = {"cohort": "TRAIN RGB 360", "runs": runs, "arms": mean_arms(runs)}
    save(a.out / "fit.json", report)
    for arm, t in report["arms"].items():
        print(
            arm, t["content"], t["wer"], t["strict_pairs"], t["semantic"]["successes"]
        )


if __name__ == "__main__":
    main()
