"""Blind generation first. Same-source pair assignment and lexical probes run afterward."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .corpus import catalog, key, sha
from .encode import read
from .evaluate import MODES, audit, generate, interventions, score
from .expand import selection
from .grounded import STEPS, visual_data
from .model import Predictor
from .paircheck import pairing
from .train import tokens, write
from .trajectory import summarize
from .transfer import digest


def order_by_duration(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["video_ref"]].append(r)
    if any(len(v) % 2 for v in by.values()):
        raise ValueError("even episode sizes required")
    return [
        r
        for ep in sorted(by)
        for r in sorted(
            by[ep], key=lambda r: (int(r["n_frames"]) / float(r["fps"]), key(r))
        )
    ]


def lexical_f1(ref, hyp, common):
    a = Counter(w for w in tokens(ref) if w not in common)
    b = Counter(w for w in tokens(hyp) if w not in common)
    return 2 * sum((a & b).values()) / max(1, sum(a.values()) + sum(b.values()))


def preference(values, eps=1e-5):
    v = np.array(values)
    return {
        "n": len(v),
        "wins": int((v > eps).sum()),
        "ties": int((abs(v) <= eps).sum()),
        "losses": int((v < -eps).sum()),
    }


@torch.inference_mode()
def aligned(model, xx):
    n = model.net
    return [
        v.cpu().numpy()
        for v in n.align(n.encode(torch.stack([summarize(t, STEPS) for t in xx])))
    ]


def presence(scores, words, rows, common):
    # For each word occurring on only one side, rank the two videos by its learned
    # score. No list of candidate words enters generation. Count pair dependence.
    observed = [set(tokens(r["text"])) for r in rows]
    margins = defaultdict(list)
    paired = []
    for i in range(0, len(rows), 2):
        a, b = observed[i : i + 2]
        values = []
        for j, w in enumerate(words):
            if w in common or (w in a) == (w in b):
                continue
            diff = float(scores[i, j] - scores[i + 1, j]) * (1 if w in a else -1)
            margins[w].append(diff)
            values.append(np.sign(diff) if abs(diff) > 1.0e-5 else 0.0)
        if values:
            paired.append(float(np.mean(values)))
    return {
        "per_pair": preference(paired),
        "comparisons": preference([x for v in margins.values() for x in v]),
        "words": {k: preference(v) for k, v in margins.items()},
    }


def load_mode(root, rows, mode):
    base = root / "rgb"
    result = {}
    for r in rows:
        k = key(r)
        p = (
            base / "packed" / (k + ".npz")
            if mode == "real"
            else base / "interventions" / (k + "." + mode + ".npz")
        )
        z = read(p)
        if z["source"].item() != digest(base / "features" / (k + ".npz")):
            raise ValueError("stale intervention")
        result[k] = z["x"]
    return result


def check_dev(train, selected, root):
    hashes = {r["pose"] for r in train}
    eps = {r["episode"] for r in train}
    audit = []
    data = {}
    for r in selected:
        k = key(r)
        x, ph = visual_data(root / "dev" / (k + ".npz"))
        ep = sha(r["video_ref"].encode())
        if r["split"] != "dev" or ph in hashes or ep in eps:
            raise ValueError("overlap in development")
        hashes.add(ph)
        data[k] = x
        audit.append({"key": k, "episode": ep, "pose": ph, "video": ""})
    return audit, data


def evaluate(model_dir, root, out, source, sets, split, common):
    model = Predictor(model_dir)
    training = json.loads((model_dir / "training.json").read_bytes())
    rows = sets[split]
    if split == "test":
        rows = order_by_duration(rows)
        check = audit(rows, root / "rgb", training, "test")
        for r in check:
            if (
                read(root / "test" / (r["key"] + ".npz"))["pose_sha"].item()
                != r["pose"]
            ):
                raise ValueError("mismatched pose")
    else:
        check, dev = check_dev(training, rows, root)
    out.mkdir(exist_ok=False, parents=True)
    write(out / "audit.json", check)
    modes = MODES if split == "test" else ["real"]
    predictions = {}
    records = []
    for mode in modes:
        data = load_mode(root, rows, mode) if split == "test" else dev
        predictions[mode] = generate(model, list(data.items()))
    if split == "test":
        swap = {key(r): key(rows[i ^ 1]) for i, r in enumerate(rows)}
        predictions["swap"] = {k: predictions["real"][v] for k, v in swap.items()}
        write(out / "swaps.json", swap)
    for mode, results in predictions.items():
        for k, pred in results.items():
            records.append(
                {
                    "mode": mode,
                    "key": k,
                    "hypothesis": pred["text"],
                    "ending": pred["ending"],
                    "mean_logp": pred["mean_logp"],
                }
            )
    write(out / "sealed.json", records)
    write(
        out / "seal.json",
        {
            "hypotheses_sha256": digest(out / "sealed.json"),
            "weights": model.info["hashes"],
            "model": digest(model_dir / "model.json"),
        },
    )
    metrics, scored = score(json.loads((out / "sealed.json").read_bytes()), source)
    seen = {tuple(tokens(source[t["key"]]["text"])) for t in training}
    for mode, data in scored.items():
        extra = {
            "beyond_common_f1": float(
                np.mean(
                    [lexical_f1(i["reference"], i["hypothesis"], common) for i in data]
                )
            ),
            "seen_refs": sum(tuple(tokens(i["reference"])) in seen for i in data),
            "seen_outputs": sum(tuple(tokens(i["hypothesis"])) in seen for i in data),
            "correct_novel": sum(
                tuple(tokens(i["hypothesis"])) == tuple(tokens(i["reference"]))
                and tuple(tokens(i["reference"])) not in seen
                for i in data
            ),
        }
        metrics[mode]["extra"] = extra
    write(out / "metrics.json", metrics)
    write(out / "scored.json", scored)
    print(
        model_dir, split, metrics["real"]["all"], metrics["real"]["extra"], flush=True
    )
    if split == "dev":
        return
    diagnostic = {}
    for mode in modes:
        data = load_mode(root, rows, mode)
        report = pairing(model, data, rows, predictions[mode])
        if model.info["version"] == 3:
            vectors, logits = aligned(model, list(data.values()))
            report["occurrence"] = presence(logits, model.info["words"], rows, common)
            np.savez_compressed(
                out / (mode + ".npz"),
                keys=list(data),
                visual=vectors,
                occurrence=logits,
            )
        diagnostic[mode] = report
    write(out / "pairs.json", diagnostic)


def main():
    p = argparse.ArgumentParser()
    for name in ("csv", "base", "root"):
        p.add_argument(name, type=Path)
    p.add_argument("--controls", type=Path, metavar="WEIGHTS")
    p.add_argument("--models", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--split", choices=["dev", "test", "both"], default="both")
    a = p.parse_args()
    cat = catalog(a.csv)
    source = {key(r): r for r in cat.values()}
    base = json.loads(a.base.read_bytes())
    sets = selection(cat, base, 1536)
    if a.controls:
        interventions(a.root / "rgb", sets["test"], a.controls, "test")
    if a.models and a.out:
        current = [r["key"] for r in base] + [key(r) for r in sets["train"]]
        doc = Counter(
            w for k in current for w in sorted(set(tokens(source[k]["text"])))
        )
        common = {w for w, n in doc.items() if n >= 0.1 * len(current)}
        for folder in a.models:
            cohort = json.loads((folder / "training.json").read_bytes())
            actual = {i["key"] for i in cohort}
            if actual not in (set(current), {t["key"] for t in base}) or len(
                actual
            ) != len(cohort):
                raise ValueError("unrecognized training cohort")
            for split in ["dev", "test"] if a.split == "both" else [a.split]:
                evaluate(
                    folder,
                    a.root,
                    a.out / folder.name / split,
                    source,
                    sets,
                    split,
                    common,
                )
    elif not a.controls or a.models or a.out:
        p.error("choose --controls or --models with --out")


if __name__ == "__main__":
    main()
