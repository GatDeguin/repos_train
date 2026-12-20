"""Generate with opaque numeric inputs, save hypotheses first, score only afterward."""

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

from .corpus import catalog, cohort, focus, key, sha
from .encode import pack, read
from .heldout import panel
from .model import Predictor
from .train import tokens, write
from .transfer import Temporal, digest

MODES = ("real", "static", "reverse", "blank", "no_rgb", "no_geometry")


def edit(a, b):
    cost = list(range(len(b) + 1))
    for i, x in enumerate(a):
        prev = cost
        cost = [i + 1]
        for j, y in enumerate(b):
            cost.append(min(prev[j + 1] + 1, cost[-1] + 1, prev[j] + int(x != y)))
    return cost[-1]


def acts(t):
    return set(tokens(t)) & {"gracias", "chau"}


def effect(ref, hyp):
    a, b = tokens(ref), tokens(hyp)
    c = sum((collections.Counter(a) & collections.Counter(b)).values())
    neg = {"no", "nunca", "tampoco", "jamás", "ningún", "ninguna", "nadie", "sin"}
    nums = lambda x: re.findall(r"\d+", x)
    return dict(
        n=len(a),
        m=len(b),
        edit=edit(a, b),
        exact=bool(a and a == b),
        f1=2 * c / max(1, len(a) + len(b)),
        neg_ref=bool(set(a) & neg),
        neg_pred=bool(set(b) & neg),
        digits_ref=nums(ref),
        digits_pred=nums(hyp),
        ref_act=sorted(acts(ref)),
        pred_act=sorted(acts(hyp)),
    )


def aggregate(rows):
    e = [effect(r["reference"], r["hypothesis"]) for r in rows]
    c = collections.Counter(r["hypothesis"] for r in rows)
    contrast = [x for x in e if len(x["ref_act"]) == 1]
    return dict(
        n=len(e),
        exact=sum(x["exact"] for x in e),
        unique=len(c),
        wer=sum(x["edit"] for x in e) / max(1, sum(x["n"] for x in e)),
        word_f1=sum(x["f1"] for x in e) / max(1, len(e)),
        neg_ref=sum(x["neg_ref"] for x in e),
        neg_missing=sum(x["neg_ref"] and not x["neg_pred"] for x in e),
        neg_added=sum(x["neg_pred"] and not x["neg_ref"] for x in e),
        digits_ref=sum(bool(x["digits_ref"]) for x in e),
        digits_error=sum(
            bool(x["digits_ref"]) and x["digits_ref"] != x["digits_pred"] for x in e
        ),
        digits_added=sum(not x["digits_ref"] and bool(x["digits_pred"]) for x in e),
        act_correct=sum(x["ref_act"] == x["pred_act"] for x in contrast),
        act_n=len(contrast),
        act_false_positive=sum(bool(x["pred_act"]) and not x["ref_act"] for x in e),
        generation_limit=sum(not r["ending"] for r in rows),
        most_common_n=c.most_common(1)[0][1] if c else 0,
    )


def pairs(rows):
    out = []
    for ep in sorted(set(r["episode"] for r in rows)):
        group = [r for r in rows if r["episode"] == ep]
        for a in [r for r in group if acts(r["reference"]) == {"gracias"}]:
            for b in [r for r in group if acts(r["reference"]) == {"chau"}]:
                out.append(
                    dict(
                        episode=ep,
                        thanks=a["key"],
                        bye=b["key"],
                        correct=(
                            acts(a["hypothesis"]) == {"gracias"}
                            and acts(b["hypothesis"]) == {"chau"}
                        ),
                        exact=all(
                            tokens(z["reference"]) == tokens(z["hypothesis"])
                            for z in [a, b]
                        ),
                        seconds=[a["duration"], b["duration"]],
                    )
                )
    return out


def score(records, source):
    bymode = {}
    for rec in records:
        r = source[rec["key"]]
        row = {
            **rec,
            "reference": r["text"],
            "episode": r["video_ref"],
            "focus": focus(r),
            "duration": float(r["n_frames"]) / float(r["fps"]),
        }
        bymode.setdefault(rec["mode"], []).append(row)
    result = {}
    for mode, rows in bymode.items():
        ps = pairs(rows)
        result[mode] = dict(
            all=aggregate(rows),
            focus=aggregate([r for r in rows if r["focus"]]),
            other=aggregate([r for r in rows if not r["focus"]]),
            pairs=ps,
            pair_count=len(ps),
            pairs_correct=sum(p["correct"] for p in ps),
            pairs_exact=sum(p["exact"] for p in ps),
            pair_episodes=len(set(p["episode"] for p in ps)),
            episodes_with_correct_pair=len(
                set(p["episode"] for p in ps if p["correct"])
            ),
        )
    return result, bymode


def generate(model, items, batch=24):
    # Sorting by length only for padding. Outputs linked back after forward pass.
    items = sorted(items, key=lambda x: len(x[1]))
    ans = {}
    for j in range(0, len(items), batch):
        z = items[j : j + batch]
        for (k, _), p in zip(z, model.infer([x for _, x in z]), strict=True):
            p.pop("aux_logits")
            ans[k] = p
    return ans


def audit(rows, root, training, split):
    selected = {key(r): r for r in rows}
    if len(selected) != len(rows) or any(r["split"] != split for r in rows):
        raise ValueError("split error")
    hashes = {t[k] for t in training for k in ["pose", "video"] if t[k]}
    eps = {t["episode"] for t in training}
    report = []
    for k, r in selected.items():
        path = root / "features" / (k + ".npz")
        item = read(path)
        p = read(root / "packed" / path.name)
        vh = item["video_sha"].item()
        ph = item["pose_sha"].item()
        if split != "train":
            if sha(r["video_ref"].encode()) in eps or ph in hashes or vh in hashes:
                raise ValueError("leakage")
            if not vh:
                raise ValueError("missing video")
        if p["source"].item() != digest(path):
            raise ValueError("stale cache")
        report.append(
            dict(
                key=k,
                episode=sha(r["video_ref"].encode()),
                pose=ph,
                video=vh,
                frames=len(p["x"]),
                hand_support=float(item["mask"][:, 17:59].mean()),
            )
        )
    for field in ["pose", "video"]:
        values = [r[field] for r in report if r[field]]
        if len(values) != len(set(values)):
            raise ValueError("duplicate content within split")
    return report


def interventions(root, selection, weights, split):
    path = root / "interventions"
    path.mkdir(exist_ok=True)
    temp = Temporal(weights)
    for j, r in enumerate(selection):
        k = key(r)
        src = root / "features" / (k + ".npz")
        d = read(src)
        for mode in MODES[1:]:
            dest = path / (k + "." + mode + ".npz")
            if dest.is_file() and read(dest)["source"].item() == digest(src):
                continue
            x = pack(d, temp, mode)
            np.savez(dest, x=x.astype("f2"), source=digest(src))
        if j % 20 == 0:
            print(split, "controls", j, flush=True)


def run(model, out, source, real, other):
    out.mkdir(exist_ok=False, parents=True)
    records = []

    def record(m, preds):
        for k, pred in sorted(preds.items()):
            records.append(
                dict(
                    key=k,
                    mode=m,
                    hypothesis=pred["text"],
                    ending=pred["ending"],
                    mean_logp=pred["mean_logp"],
                )
            )

    pred = generate(model, list(real.items()))
    record("real", pred)
    if other is not None:
        # Swap whole inputs across adjacent duration ranks. A cyclic triple handles an odd count.
        order = sorted(real, key=lambda k: (len(real[k]), k))
        swap = {}
        for i in range(0, len(order) - 1, 2):
            x, y = order[i : i + 2]
            swap[x] = y
            swap[y] = x
        if len(order) % 2:
            x, y, z = order[-3:]
            swap[x] = y
            swap[y] = z
            swap[z] = x
        write(out / "swaps.json", swap)
        record("swap", {k: pred[v] for k, v in swap.items()})
        for mode in MODES[1:]:
            record(
                mode,
                generate(
                    model,
                    [(k, read(other / (k + "." + mode + ".npz"))["x"]) for k in real],
                ),
            )
    write(out / "sealed.json", records)
    h = digest(out / "sealed.json")
    write(out / "seal.json", dict(hypotheses_sha256=h, weights=model.info["hashes"]))
    metrics, bymode = score(json.loads((out / "sealed.json").read_text()), source)
    write(out / "metrics.json", metrics)
    write(out / "scored.json", bymode)
    print(out, metrics["real"]["all"], flush=True)


def evaluate(model_dir, folder, root, selected, split, controls):
    training = json.loads((model_dir / "training.json").read_text())
    check = audit(selected, root, training, split)
    source = {key(r): r for r in selected}
    real = {k: read(root / "packed" / (k + ".npz"))["x"] for k in source}
    if controls:
        for k in source:
            current = digest(root / "features" / (k + ".npz"))
            for mode in MODES[1:]:
                path = root / "interventions" / (k + "." + mode + ".npz")
                with np.load(path, allow_pickle=False) as f:
                    if current != f["source"].item():
                        raise ValueError("stale intervention")
    model = Predictor(model_dir)
    run(model, folder, source, real, root / "interventions" if controls else None)
    write(folder / "audit.json", check)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("root", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--split", choices=["train", "dev", "test"], required=True)
    p.add_argument("--prepare-controls", action="store_true")
    p.add_argument("--controls", action="store_true")
    a = p.parse_args()
    rows = catalog(a.csv)
    if a.split == "test":
        selected = panel(rows)
    elif a.split == "dev":
        selected = [r for r in cohort(rows) if r["split"] == "dev"]
    else:
        allowed = {
            t["key"] for t in json.loads((a.model / "training.json").read_text())
        }
        selected = [
            r for r in rows.values() if r["split"] == "train" and key(r) in allowed
        ]
    if a.prepare_controls:
        interventions(a.root, selected, a.weights, a.split)
    else:
        evaluate(a.model, a.out, a.root, selected, a.split, a.controls)


if __name__ == "__main__":
    main()
