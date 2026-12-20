"""Contrast test on disjoint, duration-matched pairs in the same source recording."""

import math
from collections import defaultdict

from .corpus import key, sha
from .heldout import panel
from .reserve import extension, seen_water


def matched(rows):
    skip = {key(r) for r in panel(rows) + extension(rows)[0]}
    by = defaultdict(list)
    for r in rows.values():
        if r["split"] == "test" and key(r) not in skip and not seen_water(r):
            by[r["video_ref"]].append(r)

    def duration(r):
        return int(r["n_frames"]) / float(r["fps"])

    result = []
    for ep in sorted(by):
        items = sorted(by[ep], key=lambda r: sha(("duration-v1/" + key(r)).encode()))
        used = set()
        found = []
        for r in items:
            if key(r) in used:
                continue
            candidates = [v for v in items if key(v) not in used and key(v) != key(r)]
            if not candidates:
                break
            alt = min(
                candidates, key=lambda v: abs(math.log(duration(r) / duration(v)))
            )
            if abs(math.log(duration(r) / duration(alt))) > math.log(1.10):
                continue
            found.append((r, alt))
            used.update([key(r), key(alt)])
            if len(found) == 6:
                break
        if len(found) != 6:
            raise ValueError("insufficient matched clips")
        result += found
    return result


def controls(root, rows, weights):
    import numpy as np

    from .contrast import fixed
    from .encode import pack, read
    from .transfer import Temporal, digest

    out = root / "normalized"
    out.mkdir(exist_ok=True)
    enc = Temporal(weights)
    for r in rows:
        k = key(r)
        src = root / "features" / (k + ".npz")
        d = fixed(read(src), 96)
        path = out / (k + ".npz")
        np.savez(
            path,
            **{
                m: pack(d, enc, m).astype("f2")
                for m in ["real", "static", "reverse", "blank"]
            },
            source=digest(src),
        )


def nll(model, visual, captions):
    """Teacher-forced diagnostic, never used to produce the translations."""
    import torch

    from .model import BOS, EOS, PAD, compact, pad
    from .train import tokens
    from .trajectory import summarize

    with torch.inference_mode():
        text = [
            " ".join(tokens(t)) if model.trajectory else t.lower().strip()
            for t in captions
        ]
        y = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor([BOS] + model.sp.encode(t) + [EOS]) for t in text],
            batch_first=True,
        )
        if model.trajectory:
            logits = model.net(
                torch.stack(
                    [summarize(x, model.info.get("steps", 20)) for x in visual]
                ),
                y[:, :-1],
            )[0]
        else:
            x, mask = pad([compact(x) for x in visual], "cpu")
            logits = model.net(x, mask, y[:, :-1])[0]
        ce = torch.nn.functional.cross_entropy(
            logits.transpose(1, 2), y[:, 1:], ignore_index=PAD, reduction="none"
        )
        return (ce.sum(1) / y[:, 1:].ne(PAD).sum(1)).tolist()


def summary(margins):
    return {
        "wins": sum(s > 1e-5 for s in margins),
        "ties": sum(abs(s) <= 1e-5 for s in margins),
        "losses": sum(s < -1e-5 for s in margins),
        "n": len(margins),
    }


def pairing(model, features, rows, pred):
    from .evaluate import effect

    captions = [r["text"] for r in rows]
    x = [features[key(r)] for r in rows]
    hyp = [pred[key(r)]["text"] for r in rows]
    costs = []
    for start in range(0, len(rows), 10):
        batch = x[start : start + 10]
        costs += nll(
            model,
            batch + [batch[i ^ 1] for i in range(len(batch))],
            captions[start : start + 10] * 2,
        )
    # Each block contains up to ten correct scores followed by crossed scores.
    margins = []
    free = []
    offset = 0
    for start in range(0, len(rows), 10):
        n = min(len(rows) - start, 10)
        for j in range(0, n, 2):
            margins.append(
                sum(costs[offset + j + n : offset + j + n + 2])
                - sum(costs[offset + j : offset + j + 2])
            )
            free.append(
                sum(
                    effect(captions[i], hyp[i])["f1"]
                    - effect(captions[i], hyp[i ^ 1])["f1"]
                    for i in [start + j, start + j + 1]
                )
            )
        offset += 2 * n
    return {
        "teacher_forced": summary(margins),
        "free_word_f1": summary(free),
        "nll_margin": margins,
        "f1_margin": free,
    }


def evaluate_pairs(model_dir, out, root, rows):
    import json

    from .encode import read
    from .evaluate import audit, generate, score
    from .model import Predictor
    from .train import write
    from .transfer import digest

    model = Predictor(model_dir)
    train = json.loads((model_dir / "training.json").read_text())
    check = audit(rows, root, train, "test")
    source = {key(r): r for r in rows}
    modes = {"real": {}, "equal": {}, "still": {}, "backwards": {}, "zero": {}}
    for k in source:
        modes["real"][k] = read(root / "packed" / (k + ".npz"))["x"]
        z = read(root / "normalized" / (k + ".npz"))
        if z["source"].item() != digest(root / "features" / (k + ".npz")):
            raise ValueError("stale normalized cache")
        for m, n in zip(
            ["equal", "still", "backwards", "zero"],
            ["real", "static", "reverse", "blank"],
        ):
            modes[m][k] = z[n]
    out.mkdir(parents=True, exist_ok=False)
    predictions = {mode: generate(model, list(x.items())) for mode, x in modes.items()}
    records = [
        {
            "key": k,
            "mode": m,
            "hypothesis": v["text"],
            "ending": v["ending"],
            "mean_logp": v["mean_logp"],
        }
        for m, d in predictions.items()
        for k, v in d.items()
    ]
    write(out / "sealed.json", records)
    write(
        out / "seal.json",
        {
            "hypotheses_sha256": digest(out / "sealed.json"),
            "weights": model.info["hashes"],
        },
    )
    metrics, scored = score(records, source)
    write(out / "audit.json", check)
    write(out / "metrics.json", metrics)
    write(out / "scored.json", scored)
    bymode = {m: pairing(model, x, rows, predictions[m]) for m, x in modes.items()}
    write(
        out / "assignment.json",
        {
            "ids": [[key(a), key(b)] for a, b in zip(rows[::2], rows[1::2])],
            "modes": bymode,
        },
    )
    print(
        model_dir, metrics["real"]["all"], bymode["equal"]["teacher_forced"], flush=True
    )


def main():
    import argparse
    from pathlib import Path

    from .corpus import catalog
    from .heldout import acquire

    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--prepare", type=Path)
    p.add_argument("--controls", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--models", type=Path, nargs="+")
    a = p.parse_args()
    rows = [r for pair in matched(catalog(a.csv)) for r in pair]
    if (
        sha("".join(key(r) for r in rows).encode())
        != "a2bbf598f30e048619367e1d50b722137bd24a2c875e3837fb7d89d0dd8ea26a"
    ):
        raise ValueError("matched cohort")
    if a.prepare:
        acquire(rows, a.root, a.prepare, "cpu", 6)
    if a.prepare or a.controls:
        controls(a.root, rows, a.controls or a.prepare)
    if a.models and a.out:
        for model in a.models:
            evaluate_pairs(model, a.out / model.name / "matched", a.root, rows)
    elif not (a.controls or a.prepare) or a.models or a.out:
        p.error("use --prepare WEIGHTS or --out OUT --models MODEL ...")


if __name__ == "__main__":
    main()
