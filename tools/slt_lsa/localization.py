"""Generate and seal without references, then test localized word evidence."""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .corpus import catalog, key, sha
from .encode import read
from .erase import MODES, intervals
from .evaluate import audit, generate, score
from .evidence import difference
from .grounded import STEPS
from .model import BOS, PAD, Predictor
from .temporal_panel import heldout, replication
from .train import tokens, write
from .trajectory import summarize
from .transfer import digest


def load(p):
    return json.loads(p.read_bytes())


def inputs(root, keys, mode):
    if mode not in MODES:
        raise ValueError("unknown intervention")
    result = {}
    for k in keys:
        path = (
            root / "packed" / (k + ".npz")
            if mode == "real"
            else root / "erased" / (k + "." + mode + ".npz")
        )
        record = read(path)
        if record["source"].item() != digest(root / "features" / (k + ".npz")):
            raise ValueError("feature cache changed")
        result[k] = record["x"]
    return result


def window_scores(margin, length):
    # Centers of the 32 adaptive pooling bins in original input-frame coordinates.
    centers = (np.arange(len(margin)) + 0.5) * length / len(margin)
    return np.stack(
        [
            margin[(centers >= lo) & (centers < hi)].max(0)
            for lo, hi in intervals(length)
        ]
    )


@torch.inference_mode()
def locate(model, data):
    x = torch.stack([summarize(v, STEPS) for v in data.values()])
    raw = model.net.locate(x)[1]
    local = (raw[:, :, 1:] - raw[:, :, :1]).cpu().numpy()
    return np.stack(
        [window_scores(z, len(v)) for z, v in zip(local, data.values(), strict=True)]
    )


def seal(root, rows, folder, out, split="test"):
    train = load(folder / "training.json")
    check = audit(rows, root, train, split)
    keys = [r["key"] for r in check]
    if (
        sha("".join(keys).encode())
        != {
            "test": "aeaf6068ecce6a9b4a402600d54a3428c261c342a8e977f6f689c17b825c8e78",
            "dev": "a26f83501883f39de8fc0865c2e909d767f51eaaf1887ab118ea29e7500a99c9",
        }[split]
    ):
        raise ValueError("different test panel")
    if len(keys) % 2 or any(
        r["episode"] != check[i ^ 1]["episode"] for i, r in enumerate(check)
    ):
        raise ValueError("mismatched episodes")
    model = Predictor(folder)
    out.mkdir(parents=True, exist_ok=False)
    write(out / "audit.json", check)
    records = []
    by = {}
    for mode in MODES:
        data = inputs(root, keys, mode)
        by[mode] = generate(model, list(data.items()))
        if model.info["version"] == 4 and mode == "real":
            np.savez_compressed(
                out / "proposals.npz",
                keys=keys,
                scores=locate(model, data),
                words=model.info["words"],
            )
    by["swap"] = {k: by["real"][keys[i ^ 1]] for i, k in enumerate(keys)}
    for mode, predictions in by.items():
        for k in keys:
            pred = predictions[k]
            records.append(
                {
                    "key": k,
                    "mode": mode,
                    "hypothesis": pred["text"],
                    "mean_logp": pred["mean_logp"],
                    "ending": pred["ending"],
                }
            )
    write(out / "sealed.json", records)
    files = ["audit.json", "sealed.json"] + (
        ["proposals.npz"] if model.info["version"] == 4 else []
    )
    write(
        out / "seal.json",
        {
            "files": {f: digest(out / f) for f in files},
            "weights": model.info["hashes"],
            "manifest": digest(folder / "model.json"),
        },
    )
    print("sealed", folder, len(records), flush=True)


def verify(out, folder):
    meta = load(out / "seal.json")
    model = load(folder / "model.json")
    names = {"audit.json", "sealed.json"}
    if model["version"] == 4:
        names.add("proposals.npz")
    if (
        set(meta["files"]) != names
        or meta["weights"] != model["hashes"]
        or any(digest(out / k) != h for k, h in meta["files"].items())
        or any(digest(folder / k) != h for k, h in meta["weights"].items())
        or meta["manifest"] != digest(folder / "model.json")
    ):
        raise ValueError("seal mismatch")
    keys = [r["key"] for r in load(out / "audit.json")]
    records = load(out / "sealed.json")
    if len(set(keys)) != len(keys) or len(records) != len(keys) * (len(MODES) + 1):
        raise ValueError("duplicate or missing records")
    for mode in [*MODES, "swap"]:
        if [r["key"] for r in records if r["mode"] == mode] != keys:
            raise ValueError("order mismatch")
    if (out / "proposals.npz").exists():
        z = read(out / "proposals.npz")
        if (
            z["keys"].tolist() != keys
            or z["words"].tolist() != model["words"]
            or z["scores"].shape != (len(keys), 4, len(model["words"]))
            or not np.isfinite(z["scores"]).all()
        ):
            raise ValueError("proposal mismatch")
    return keys


def piece_ranges(sp, text):
    terms = tokens(text)
    parts = [sp.encode(t) for t in terms]
    ids = [i for block in parts for i in block]
    if ids != sp.encode(" ".join(terms)) or any(not p for p in parts):
        raise ValueError("cannot assign subword boundaries")
    offset = np.cumsum([0] + [len(p) for p in parts])
    return ids, list(itertools.pairwise(offset))


@torch.inference_mode()
def word_costs(model, data, rows):
    # Teacher forced. Called only after all free predictions are fixed.
    result = []
    for j in range(0, len(rows), 16):
        batch = rows[j : j + 16]
        pieces = [piece_ranges(model.sp, r["text"]) for r in batch]
        y = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor([BOS] + p) for p, _ in pieces], batch_first=True
        )
        x = torch.stack([summarize(data[key(r)], STEPS) for r in batch])
        logits = model.net(x, y[:, :-1])[0]
        nll = F.cross_entropy(
            logits.transpose(1, 2), y[:, 1:], ignore_index=PAD, reduction="none"
        )
        for v, (_, slices) in zip(nll, pieces, strict=True):
            result.append([float(v[a:b].mean()) for a, b in slices])
    return result


def queries(text, words):
    ts = tokens(text)
    return [(j, w) for j, w in enumerate(ts) if w in words and ts.count(w) == 1]


def contrast(changes, selected):
    return float(changes[selected] - np.delete(changes, selected).mean())


def specific(deltas, q, j):
    # Subtract the same effect on other eligible words, not other clips.
    if len(deltas) < 2:
        return None
    return contrast(deltas[j], q) - contrast(np.delete(deltas, j, axis=0).mean(0), q)


def analyze(rows, proposal, costs, preds):
    ix = {w: i for i, w in enumerate(proposal["words"])}
    records = []
    for i, r in enumerate(rows):
        keys = queries(r["text"], ix)
        sc = proposal["scores"][i]
        ref = np.array(costs["real"][i])
        shifted = np.array([costs["erase" + str(seg)][i] for seg in range(4)]).T
        delta = (shifted - ref[:, None])[[j for j, _ in keys]]
        for j, (pos, w) in enumerate(keys):
            heat = sc[:, ix[w]]
            q = int(heat.argmax())
            present = w in tokens(preds["real"][i]["hypothesis"])
            removed = [
                a
                for a in range(4)
                if w not in tokens(preds["erase" + str(a)][i]["hypothesis"])
            ]
            records.append(
                {
                    "key": key(r),
                    "word": w,
                    "position": pos,
                    "segment": q,
                    "scores": heat.tolist(),
                    "base_cost": float(ref[pos]),
                    "changes": delta[j].tolist(),
                    "delta": contrast(delta[j], q),
                    "specific": specific(delta, q, j),
                    "present": present,
                    "removed": removed,
                    "strict": present and removed == [q],
                    "other_only": present and len(removed) == 1 and q != removed[0],
                }
            )
    return records


def aggregate_queries(records, rows):
    ep = {key(r): sha(r["video_ref"].encode()) for r in rows}
    report = {
        "words": len(records),
        "types": len({r["word"] for r in records}),
        "clips": len({r["key"] for r in records}),
        "present": sum(r["present"] for r in records),
        "strict": sum(r["strict"] for r in records),
        "other_only": sum(r["other_only"] for r in records),
    }
    for field in ["delta", "specific"]:
        per_clip = defaultdict(list)
        for row in records:
            if row[field] is not None:
                per_clip[row["key"]].append(row[field])
        grouped = defaultdict(list)
        for k, v in per_clip.items():
            grouped[ep[k]].append(float(np.mean(v)))
        means = {k: float(np.mean(v)) for k, v in grouped.items()}
        report[field] = {
            "clips": len(per_clip),
            "queries": sum(map(len, per_clip.values())),
            "positive_clips": sum(bool(np.mean(v) > 1.0e-6) for v in per_clip.values()),
            "episode_means": means,
            "cluster_check": difference(means, {k: 0.0 for k in means})
            if means
            else None,
        }
    return report


def debias(scores):
    # Scores come only from the pose and pixel features. Center across ALL
    # training words, not just queries from the reference.
    return scores - scores.mean(axis=-1, keepdims=True)


def positional_controls(rows, proposal, costs, preds):
    if proposal["keys"].tolist() != list(map(key, rows)) or len(rows) % 2:
        raise ValueError("panel mismatch")
    cross = np.arange(len(rows)) ^ 1
    if any(r["video_ref"] != rows[cross[i]]["video_ref"] for i, r in enumerate(rows)):
        raise ValueError("episode mismatch")
    scores = proposal["scores"]
    fixed = np.zeros_like(scores)
    fixed[:, 3, :] = 1
    report = {}
    for name, s in [("raw", scores), ("centered", debias(scores)), ("last", fixed)]:
        res = {}
        for test, x in [("original", s), ("exchanged", s[cross])]:
            q = analyze(rows, {**proposal, "scores": x}, costs, preds)
            stats = aggregate_queries(q, rows)
            stats["segments"] = np.bincount(
                [t["segment"] for t in q], minlength=4
            ).tolist()
            stats["distinct_clips"] = sum(
                len({t["segment"] for t in q if t["key"] == k}) > 1
                for k in {t["key"] for t in q}
            )
            res[test] = stats
        by_ep = [r["specific"]["episode_means"] for r in res.values()]
        res["paired_specificity"] = difference(*by_ep) if by_ep[0] else None
        report[name] = res
    return report


def evaluate(root, rows, folders, verifier, out):
    source = {key(r): r for r in rows}
    keys = list(source)
    predictions = {}
    for folder in [*folders, verifier]:
        name = folder.name
        path = out / name
        if verify(path, folder) != keys:
            raise ValueError("panel mismatch")
        metrics, preds = score(load(path / "sealed.json"), source)
        write(path / "metrics.json", metrics)
        write(path / "scored.json", preds)
        predictions[name] = preds
        print("generation", name, metrics["real"]["all"], flush=True)
    frozen = Predictor(verifier)
    costs = {
        mode: word_costs(frozen, inputs(root, keys, mode), rows)
        for mode in ("real", "erase0", "erase1", "erase2", "erase3")
    }
    write(out / "verifier_costs.json", costs)
    for folder in folders:
        path = out / folder.name
        rec = analyze(
            rows, read(path / "proposals.npz"), costs, predictions[verifier.name]
        )
        q = aggregate_queries(rec, rows)
        write(path / "queries.json", rec)
        write(path / "localization.json", q)
        positions = positional_controls(
            rows, read(path / "proposals.npz"), costs, predictions[verifier.name]
        )
        write(path / "position.json", positions)
        print("attribution", folder, q["words"], q["strict"], flush=True)


def main():
    p = argparse.ArgumentParser()
    for k in ["csv", "base", "root", "verifier", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--rescore", action="store_true")
    p.add_argument("--replication", action="store_true")
    a = p.parse_args()
    rows = (replication if a.replication else heldout)(catalog(a.csv), load(a.base))
    folders = [*a.models, a.verifier]
    if len({f.name for f in folders}) != len(folders):
        raise ValueError("ambiguous model folders")
    if not a.rescore:
        for folder in folders:
            seal(
                a.root / "rgb",
                rows,
                folder,
                a.out / folder.name,
                "dev" if a.replication else "test",
            )
    evaluate(a.root / "rgb", rows, a.models, a.verifier, a.out)


if __name__ == "__main__":
    main()
