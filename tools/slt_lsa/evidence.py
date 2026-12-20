"""After sealing. Compare free translations and disambiguation within recordings."""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .assessment import preference
from .corpus import catalog, key
from .evaluate import aggregate, effect, score
from .language import embeddings
from .train import write
from .transfer import digest


def read_json(p):
    return json.loads(p.read_bytes())


def by_recording(rows):
    by = defaultdict(list)
    for item in rows:
        by[item["episode"]].append(effect(item["reference"], item["hypothesis"])["f1"])
    return {k: float(np.mean(v)) for k, v in sorted(by.items())}


def difference(left, right):
    if set(left) != set(right) or not left:
        raise ValueError("different recordings")
    values = np.array([left[k] - right[k] for k in sorted(left)])
    # Matched sign-flips, one per recording. A small exploratory check, not a
    # population test for independent people. Five blocks give just 32 outcomes.
    null = [
        np.mean(values * np.asarray(signs))
        for signs in itertools.product([-1, 1], repeat=len(left))
    ]
    return {
        "mean": float(np.mean(values)),
        "positive": int((values > 1.0e-9).sum()),
        "recordings": len(values),
        "two_sided_fraction": float(
            np.mean(np.abs(null) >= abs(np.mean(values)) - 1.0e-9)
        ),
        "delta": values.tolist(),
    }


def assign(vectors, references):
    # Total diagonal cosine minus the crossed assignment on adjacent sources.
    if vectors.shape != references.shape or len(vectors) % 2:
        raise ValueError("paired dimensions")
    diff = (vectors[::2] - vectors[1::2]) * (references[::2] - references[1::2])
    return preference(diff.sum(1))


def audit_one(out, model, source):
    manifest = read_json(model / "model.json")
    seal = read_json(out / "seal.json")
    if (
        digest(out / "sealed.json") != seal["hypotheses_sha256"]
        or seal["model"] != digest(model / "model.json")
        or manifest["hashes"] != seal["weights"]
    ):
        raise ValueError("changed model or predictions")
    for name, value in manifest["hashes"].items():
        if digest(model / name) != value:
            raise ValueError("changed weights")
    metrics, scored = score(read_json(out / "sealed.json"), source)
    if read_json(out / "scored.json") != scored:
        raise ValueError("changed scores")
    reported = read_json(out / "metrics.json")
    for mode in scored:
        if metrics[mode]["all"] != reported[mode]["all"]:
            raise ValueError("changed metric")
    return reported, scored


def align_rows(group, order):
    # Generation sorts by input length, while audit rows follow the pair order.
    # Join by the original key, reject collisions and leave sealed output untouched.
    index = {r["key"]: r for r in group}
    if len(index) != len(group) or len(group) != len(order) or set(index) != set(order):
        raise ValueError("missing or duplicate prediction key")
    return [index[k] for k in order]


def validate(results, runs, names, source):
    sets = {}
    for name in names:
        model = runs / name
        for split in ["dev", "test"]:
            out = results / name / split
            _, scored = audit_one(out, model, source)
            report = read_json(out / "audit.json")
            order = [r["key"] for r in report]
            if (
                len(set(order)) != len(order)
                or len(order) != {"test": 100, "dev": 85}[split]
            ):
                raise ValueError("duplicate or missing clip")
            if any(source[k]["split"] != split for k in order):
                raise ValueError("wrong split")
            for group in scored.values():
                align_rows(group, order)
            if sets.setdefault(split, report) != report:
                raise ValueError("incomparable inputs")
        training = read_json(model / "training.json")
        if any(source[t["key"]]["split"] != "train" for t in training):
            raise ValueError("bad training split")
        if len(training) != read_json(model / "model.json")["clips"]:
            raise ValueError("wrong training count")
        allrows = training + sets["dev"] + sets["test"]
        for field in ["pose", "video", "key"]:
            values = [r[field] for r in allrows if r[field]]
            if len(values) != len(set(values)):
                raise ValueError("duplicate source")
        groups = [
            {source[r["key"]]["video_ref"] for r in group}
            for group in [training, sets["dev"], sets["test"]]
        ]
        if sum(map(len, groups)) != len(set.union(*groups)):
            raise ValueError("episode overlap")
    return [r["key"] for r in sets["test"]]


def main():
    p = argparse.ArgumentParser()
    for n in ("csv", "runs", "results"):
        p.add_argument(n, type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--language", type=Path)
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    source = {key(r): r for r in catalog(a.csv).values()}
    order = validate(a.results, a.runs, a.names, source)
    output = {}
    groups = {}
    transcripts = {}
    for name in a.names:
        out = a.results / name / "test"
        metrics = read_json(out / "metrics.json")
        scored = read_json(out / "scored.json")
        paired = read_json(out / "pairs.json")
        groups[name] = by_recording(scored["real"])
        comparison = {}
        for mode, rows in scored.items():
            if mode != "swap":
                transcripts[name, mode] = [
                    r["hypothesis"] for r in align_rows(rows, order)
                ]
            comparison[mode] = {
                "full": aggregate(rows),
                "extra": metrics[mode]["extra"],
                "recordings": by_recording(rows),
                "difference_vs_control": difference(groups[name], by_recording(rows)),
            }
            if mode in paired:
                values = paired[mode]
                if (
                    preference(values["nll_margin"]) != values["teacher_forced"]
                    or preference(values["f1_margin"]) != values["free_word_f1"]
                ):
                    raise ValueError("inconsistent pair counts")
                comparison[mode].update(
                    {q: values[q] for q in ["teacher_forced", "free_word_f1"]}
                )
        output[name] = comparison
    if a.language:
        refs = [source[k]["text"].strip() for k in order]
        texts = sorted(
            set(refs + [t for seq in transcripts.values() for t in seq if t])
        )
        table = dict(zip(texts, embeddings(a.language, texts), strict=True))
        table[""] = np.zeros(384, "f")
        target = np.stack([table[t] for t in refs])
        for (name, mode), seq in transcripts.items():
            gen = np.stack([table[t] for t in seq])
            output[name][mode]["free_cosine_pairs"] = assign(gen, target)
            output[name][mode]["free_cosine"] = float((gen * target).sum(1).mean())
            model = read_json(a.runs / name / "model.json")
            if model.get("teacher"):
                from safetensors.torch import load_file

                center = load_file(str(a.runs / name / "adapter.safetensors"))[
                    "center"
                ].numpy()
                z = target - center
                z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1.0e-8)
                with np.load(a.results / name / "test" / (mode + ".npz")) as f:
                    if f["keys"].tolist() != order:
                        raise ValueError("latent order")
                    output[name][mode]["visual_cosine_pairs"] = assign(f["visual"], z)
    result = {
        "models": output,
        "differences": {
            m: {b: difference(groups[m], groups[b]) for b in groups if b != m}
            for m in groups
        },
    }
    if a.save:
        write(a.save, result)
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
