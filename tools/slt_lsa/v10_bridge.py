"""Secondary full TRAIN fit. Frozen before the primary external scores were read."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .corpus import sha
from .transfer import digest
from .v6_score import load
from .v9_data import save
from .v10 import Translator
from .v10_diagnose import measure
from .v10_loop import aligned, packed, targets
from .v10_predict import PANELS, panels
from .v10_score import unit_stats
from .v10_within import MODELS, features, load_train, predict

PROTOCOL = Path(__file__).resolve().parents[2] / "research/SLT_V10_BRIDGE.md"


def translate(language, z):
    # Do not change raw ordering scores, even for pairs clipped in decoding.
    u = torch.tensor(z, dtype=torch.float32).clamp(0.0001, 0.9999)
    return language.generate(u.logit())


def fit(a, groups):
    model = Translator(a.out)
    x, ctrl, y, episodes, *_ = load_train(
        a.csv, a.training, a.poses, a.out / "concepts.json"
    )
    if {sha(e.encode()) for e in episodes} & {
        v["episode"] for values in groups.values() for v in values
    }:
        raise ValueError("overlapping broadcasts")
    op = predict(x, ctrl, y, episodes, 5)
    seals = {}
    for name, audit in groups.items():
        xs = [packed(a.data, r) for r in audit]
        feats = [features(v, len(v) / 16) for v in xs]
        pred = op(*[np.asarray(w, dtype=np.float64) for w in zip(*feats, strict=True)])
        f = a.dest / (name + ".json")
        text = {k: translate(model.language, v) for k, v in pred.items()}
        save(
            f,
            {
                "keys": [r["key"] for r in audit],
                "scores": {k: v.tolist() for k, v in pred.items()},
                "outputs": text,
            },
        )
        seals[name] = digest(f)
        print(name, len(xs), seals[name], flush=True)
    save(
        a.dest / "seal.json",
        {
            "panels": seals,
            "freeze": digest(a.out / "frozen.json"),
            "protocol": digest(PROTOCOL),
        },
    )


def assess(a, groups):
    s = load(a.dest / "seal.json")
    if (
        s["freeze"] != digest(a.out / "frozen.json")
        or s["protocol"] != digest(PROTOCOL)
        or set(s["panels"]) != set(PANELS)
    ):
        raise ValueError("invalid bridge")
    for name, h in s["panels"].items():
        if digest(a.dest / (name + ".json")) != h:
            raise ValueError("unsealed predictions")
    summary = {}
    main = load(a.out / "summary.json")
    vocab = load(a.out / "concepts.json")
    language = Translator(a.out).language
    for name, audit in groups.items():
        data = load(a.dest / (name + ".json"))
        if data["keys"] != [r["key"] for r in audit] or set(data["scores"]) != set(
            MODELS
        ):
            raise ValueError("different keys")
        rows = aligned(a.csv, audit, "dev" if name.endswith("dev") else "test")
        ref = [r["text"] for r in rows]
        y = targets(rows, vocab)
        results = measure(ref, data["outputs"], name != "novel")
        for k in MODELS:
            z = torch.tensor(data["scores"][k], dtype=torch.float64)
            if translate(language, z.tolist()) != data["outputs"][k]:
                raise ValueError("translation drift")
            results[k]["rank"] = unit_stats(
                y, z, [r["video_ref"] for r in rows], name != "novel"
            )
        summary[name] = results
        print(
            name,
            [
                (k, round(d["content"], 4), d["rank"]["specific"]["tolerant"])
                for k, d in results.items()
            ],
            flush=True,
        )
    checks = {}
    for p in ("fresh_dev", "test"):
        scores = {k: d["rank"]["specific"]["tolerant"] for k, d in summary[p].items()}
        checks[p + "_specific"] = scores["base"] > max(
            0.5, scores["availability"], scores["shuffle"]
        )
        checks[p + "_beats_v10"] = (
            scores["base"]
            > main[p]["conditions"]["real"]["rank"]["specific"]["tolerant"]
        )
    for p in ("test", "unseen"):
        d = summary[p]["base"]
        base = main[p]["conditions"]["real"]
        checks[p + "_translation"] = (
            d["semantic"]["successes"] > 0
            and d["content"] > base["content"]
            and d["wer"] <= base["wer"]
        )
    result = a.dest / "summary.json"
    if a.check and not result.is_file():
        raise ValueError("missing result")
    save(result, {"panels": summary, "checks": checks, "release": False})
    print(checks)


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "training", "poses", "run9", "data", "out", "dest"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--fit-only", action="store_true")
    mode.add_argument("--score-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    groups = panels(a)
    if not a.check and not a.score_only:
        a.dest.mkdir(parents=True, exist_ok=True)
        fit(a, groups)
    if not a.fit_only:
        assess(a, groups)


if __name__ == "__main__":
    main()
