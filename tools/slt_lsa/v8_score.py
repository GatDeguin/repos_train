"""Score only sealed free generation. Never pass a reference to a translator."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from safetensors.torch import load_file

from .corpus import catalog, key, sha
from .transfer import digest
from .v6 import SEEDS
from .v6_data import build, labels, seconds
from .v6_inputs import check_groups
from .v6_pixels import subset
from .v6_score import average, load, verify_rows
from .v7 import BASE, START
from .v7_folds import keep
from .v7_language import describe
from .v7_panel import fresh
from .v7_score import KEYS, aligned, metric
from .v8 import CUTS
from .v8_contrast import _describe, _parser, evaluate, pairs
from .v8_data import jobs
from .v8_predict import MODELS, MODES, PANELS8, model, path, save
from .v8_reserve import reserve
from .v8_train import EPOCHS

TOPIC = {
    "dev": "2757231c1c3fe3df1f699bbc5fee29a5c2c26542cd4cac2003bd37e7207e0ec1",
    "test": "f59f2cee7d106af059079dab3c747857d46cb7abedce9f2ea2d8bbc2c0e8ec86",
}


def cohorts(a):
    rows = catalog(a.csv)
    groups = build(rows, a.prior)
    groups.update(fresh(rows, a.prior, groups))
    groups["pixels"] = subset(groups)
    groups["unseen"] = reserve(rows, a.prior)
    previous = jobs(a.csv, a.prior / "units5/training.json")
    training = load(a.out / "training.json")
    base = load(a.seven / "training.json")
    if base != load(a.original / "training.json") or base != load(
        a.marks / "training.json"
    ):
        raise ValueError("V6/V7 training changed")
    verify_rows(groups["train"], base)
    rgb = {d["key"]: d["video"] for d in base}
    for (r, h), d in zip(previous, training, strict=True):
        if (
            key(r) != d["key"]
            or h != d["pose"]
            or d["video"] != rgb.get(key(r), "")
            or d["episode"] != sha(r["video_ref"].encode())
        ):
            raise ValueError("training cohort changed")
    audits = {}
    indices = {}
    for p in PANELS8:
        audit = load(a.out / p / "audit.json")
        if p != "unseen" and audit != load(a.seven / p / "audit.json"):
            raise ValueError("different evidence from V7")
        if p in ("test", "dev", "pixels") and audit != load(
            a.original / p / "audit.json"
        ):
            raise ValueError("different evidence from V6")
        for i, (r, d) in enumerate(zip(groups[p], audit, strict=True)):
            if (
                key(r) != d["key"]
                or sha(r["video_ref"].encode()) != d["episode"]
                or groups[p][i ^ 1]["video_ref"] != r["video_ref"]
                or abs(seconds(r) - d["seconds"]) > 1e-6
            ):
                raise ValueError("wrong panel")
        audits[p] = audit
        indices[p] = list(range(len(audit)))
        if p in KEYS:
            ids = keep(groups[p], [r for r, h in previous])
            if sha("".join(audit[i]["key"] for i in ids).encode()) != KEYS[p]:
                raise ValueError("filter mismatch")
            indices[p + "_filtered"] = ids
    check_groups(
        [
            training,
            audits["dev"] + audits["fresh_dev"],
            audits["test"] + audits["fresh_test"] + audits["unseen"],
        ],
        prior=True,
    )
    return groups, indices


def sealed(a, groups):
    files = {}
    out = {p: {} for p in PANELS8}
    motion = load_file(str(a.out / "motion.safetensors"))
    for s in SEEDS:
        backbone = load_file(str(a.marks / f"B{s}" / "adapter.safetensors"))
        for arm in MODELS:
            name = f"{arm}{s}"
            m, h = model(a, arm, s)
            cfg = m.config
            if (
                arm in ("B", "P")
                and h != (BASE if arm == "B" else START)[SEEDS.index(s)]
            ):
                raise ValueError("changed baseline")
            if arm in ("Z", "V"):
                state = m.net.state_dict()
                if (
                    any(not torch.equal(state[k], v) for k, v in backbone.items())
                    or any(
                        not torch.equal(state["motion." + k], v)
                        for k, v in motion.items()
                    )
                    or not torch.equal(
                        state["adapter.active"], torch.tensor(cfg["active"])
                    )
                ):
                    raise ValueError("modified frozen weights or token alignment")
                if (
                    cfg["epochs"] != EPOCHS
                    or cfg["motion"] != digest(a.out / "motion.safetensors")
                    or any(
                        digest(a.out / name / file) != v
                        for file, v in cfg["hashes"].items()
                    )
                ):
                    raise ValueError("invalid training run")
            elif cfg["manifest"] != digest(a.seven / "training.json") or (
                arm == "T" and cfg["epochs"] != 8
            ):
                raise ValueError("invalid baseline")
            for p in PANELS8:
                file = path(a, p, arm, s)
                obj = load(file)
                if (
                    obj["name"] != name
                    or obj["model"] != h
                    or obj["audit"] != digest(a.out / p / "audit.json")
                ):
                    raise ValueError(f"identity mismatch {file}")
                z = obj["outputs"]
                valid = set(MODES)
                if arm == "V" and p in ("test", "unseen"):
                    valid.update(CUTS)
                if (
                    set(z) != valid
                    or any(len(v) != len(groups[p]) for v in z.values())
                    or z["swap"] != [z["real"][i ^ 1] for i in range(len(groups[p]))]
                ):
                    raise ValueError(f"invalid controls {file}")
                files[p + "/" + name] = digest(file)
                out[p][name] = z
    return files, out


def parse(texts):
    a, b = {}, {}
    for doc in _parser().pipe(dict.fromkeys(texts), batch_size=64):
        a[doc.text] = describe(doc)
        b[doc.text] = _describe(doc)
    return a, b


def mean_arms(runs):
    return {arm: average([runs[f"{arm}{seed}"] for seed in SEEDS]) for arm in MODELS}


def controls(ref, desc):
    true = evaluate(ref, ref, desc)
    swap = evaluate(ref, [ref[i ^ 1] for i in range(len(ref))], desc)
    blank = evaluate(ref, [""] * len(ref), desc)
    if (
        true["successes"] != true["eligible_pairs"]
        or swap["successes"]
        or blank["successes"]
    ):
        raise ValueError("semantic controls failed")
    return {"own": true, "opposite": swap, "blank": blank}


def score(rows, ids, outputs, old, desc):
    ref = [rows[i]["text"] for i in ids]
    runs = {}
    for name, out in outputs.items():
        z = {m: [v[i] for i in ids] for m, v in out.items()}
        runs[name] = {
            m: dict(
                metric(ref, v, old),
                semantic=evaluate(ref, [x["text"] for x in v], desc),
            )
            for m, v in z.items()
        }
        runs[name]["advantage"] = {
            m: aligned(ref, z["real"], v) for m, v in z.items() if m != "real"
        }
    return {
        "n": len(ids),
        "indices": ids,
        "n_neg": sum(labels(t)[0] for t in ref),
        "n_q": sum(labels(t)[1] for t in ref),
        "mixed": sum(labels(t) == [1, 1] for t in ref),
        "median_gap": median(abs(seconds(rows[i]) - seconds(rows[i ^ 1])) for i in ids),
        "runs": runs,
        "arms": mean_arms(runs),
        "checks": controls(ref, desc),
    }


def topic(split, groups, indices, outputs, desc):
    loc = [(p, i) for p in [split, "fresh_" + split] for i in indices[p + "_filtered"]]
    rows = [groups[p][i] for p, i in loc]
    matched = pairs(rows)
    if sha(json.dumps(matched, separators=(",", ":")).encode()) != TOPIC[split]:
        raise ValueError("topic contrasts drifted")
    ids = [k for i, j, _ in matched for k in (i, j)]
    ref = [rows[k]["text"] for k in ids]
    runs = {}
    for name in outputs[split]:
        z = [outputs[p][name]["real"][i]["text"] for p, i in (loc[k] for k in ids)]
        runs[name] = {
            "real": evaluate(ref, z, desc),
            "swap": evaluate(ref, [z[i ^ 1] for i in range(len(z))], desc),
        }
    return {
        "pairs": [list(x) for x in matched],
        "sources": [list(loc[k]) for k in ids],
        "checks": controls(ref, desc),
        "runs": runs,
        "arms": mean_arms(runs),
    }


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "prior", "original", "marks", "seven", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()

    def emit(file, obj):
        if a.check and not (a.out / file).exists():
            raise FileNotFoundError(file)
        save(a.out / file, obj)

    groups, indices = cohorts(a)
    files, outputs = sealed(a, groups)
    emit("seals.json", files)
    texts = [""] + [r["text"] for k in PANELS8 for r in groups[k]]
    texts.extend(
        r["text"]
        for z in outputs.values()
        for w in z.values()
        for v in w.values()
        for r in v
    )
    print("sealed", len(files), "unique", len(set(texts)), flush=True)
    old, desc = parse(texts)
    emit("topic.json", {k: topic(k, groups, indices, outputs, desc) for k in TOPIC})
    report = {}
    for name, ids in indices.items():
        panel = name.removesuffix("_filtered")
        result = score(groups[panel], ids, outputs[panel], old, desc)
        report[name] = result
        for arm, modes in result["arms"].items():
            real = modes["real"]
            print(
                name,
                len(ids),
                arm,
                *(
                    round(100 * x, 3)
                    for x in (
                        real["content"],
                        real["wer"],
                        real["neg"]["f1"],
                        real["complete_question"]["f1"],
                        real["neg_head"]["f1"],
                        real["q_topic"]["f1"],
                        modes["advantage"]["swap"]["gap"],
                    )
                ),
                real["strict_pairs"],
                real["semantic"]["successes"],
                flush=True,
            )
    emit("summary.json", report)


if __name__ == "__main__":
    main()
