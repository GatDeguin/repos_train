"""Check archived generations, contrasts, and pair criteria without the video cache."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .assessment import lexical_f1, preference
from .corpus import catalog, key, sha
from .encode import read
from .evaluate import score
from .evidence import by_recording, difference
from .localization import aggregate_queries, analyze, load, positional_controls, verify
from .substitute import plan, score_pairs
from .temporal_panel import heldout, replication
from .train import tokens, write
from .transfer import digest


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def check(data, base):
    runs = base / "runs"
    original = load(runs / "fusion" / "training.json")
    training = load(runs / "plus3" / "training.json")
    train = {key(r): r for r in data.values() if r["split"] == "train"}
    texts = [train[t["key"]]["text"] for t in training]
    counts = Counter(w for t in texts for w in set(tokens(t)))
    common = {w for w, n in counts.items() if n >= len(texts) * 0.1}
    report = {"excluded_frequent_words": sorted(common)}
    eps = {sha(train[t["key"]]["video_ref"].encode()) for t in training}
    require(
        eps == {t["episode"] for t in training}
        and len(training) == len({t["key"] for t in training}) == 2474,
        "training panel",
    )
    seen = {t[f] for t in training for f in ("pose", "video") if t[f]}
    for name, func in [("round4", heldout), ("round4dev", replication)]:
        dest = base / name
        report[name] = {}
        rows = func(data, original)
        source = {key(r): r for r in rows}
        audit = load(dest / "plus3" / "audit.json")
        got = [t[f] for t in audit for f in ("pose", "video")]
        require(
            all(got) and len(set(got)) == len(got) and not seen.intersection(got),
            "duplicate content",
        )
        seen.update(got)
        groups = [sha(r["video_ref"].encode()) for r in rows]
        require(
            groups == [t["episode"] for t in audit] and not eps.intersection(groups),
            "episode mismatch",
        )
        eps.update(groups)
        costs = load(dest / "verifier_costs.json")
        for model in ("plus3", "timed4", "plain4"):
            path = dest / model
            require(
                load(runs / model / "training.json") == training,
                "inconsistent training sets",
            )
            require(
                verify(path, runs / model) == list(source)
                and load(path / "audit.json") == audit,
                "panel",
            )
            metrics, preds = score(load(path / "sealed.json"), source)
            require(
                metrics == load(path / "metrics.json")
                and preds == load(path / "scored.json"),
                "free prediction scores",
            )
            require(
                all(
                    r["hypothesis"] == preds["real"][i ^ 1]["hypothesis"]
                    for i, r in enumerate(preds["swap"])
                ),
                "duration pairs",
            )
            arm = report[name][model] = {}
            for label, skip in [("all", set()), ("beyond_common", common)]:
                values = {
                    m: np.array(
                        [
                            lexical_f1(t["reference"], t["hypothesis"], skip)
                            for t in preds[m]
                        ]
                    )
                    for m in ("real", "swap")
                }
                diff = values["real"] - values["swap"]
                arm[label] = {
                    **{m: float(v.mean()) for m, v in values.items()},
                    "paired": preference(diff.reshape(-1, 2).sum(1)),
                }
            arm["by_recording"] = difference(
                by_recording(preds["real"]), by_recording(preds["swap"])
            )
            if model == "plus3":
                frozen = preds
                continue
            prop = read(path / "proposals.npz")
            rec = analyze(rows, prop, costs, frozen)
            require(rec == load(path / "queries.json"), "query records")
            require(
                aggregate_queries(rec, rows) == load(path / "localization.json"),
                "query summary",
            )
            require(
                positional_controls(rows, prop, costs, frozen)
                == load(path / "position.json"),
                "temporal controls",
            )
            print(
                name,
                model,
                "queries",
                len(rec),
                "strict",
                sum(r["strict"] for r in rec),
            )
        if name == "round4":
            folder = dest / "substitution_timed4"
            pairs = plan(rows, read(dest / "timed4" / "proposals.npz"), texts)
            require(pairs == load(folder / "pairs.json"), "pair selection")
            for model in ["plus3", "timed4"]:
                file = folder / (model + "_predictions.json")
                predictions = load(file)
                real = {
                    r["key"]: r["hypothesis"]
                    for r in load(dest / model / "scored.json")["real"]
                }
                require(
                    all(v["real"] == real[k] for k, v in predictions.items()),
                    "wrong original",
                )
                result = score_pairs(pairs, predictions)
                result.update(
                    predictions_sha256=digest(file), candidate_pairs=len(rows) // 2
                )
                require(
                    result == load(folder / (model + "_results.json")),
                    "substitution mismatch",
                )
                print(
                    name,
                    model,
                    "pairs",
                    len(pairs),
                    "strict",
                    result["summary"]["target_strict"],
                )

    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    results = check(catalog(a.csv), a.base)
    if a.save:
        write(a.save, results)


if __name__ == "__main__":
    main()
