"""Paired interventions using another clip from the same episode."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .corpus import catalog, key
from .encode import pack, read
from .erase import intervals
from .evaluate import audit, generate
from .localization import load, queries, verify
from .model import Predictor
from .temporal_panel import heldout
from .train import tokens, write
from .transfer import Temporal, digest


def replace_window(host, donor, i, j):
    if i not in range(4) or j not in range(4):
        raise ValueError("bad interval")
    z = {k: v.copy() for k, v in host.items()}
    lo, hi = intervals(len(host["pos"]))[i]
    dl, dh = intervals(len(donor["pos"]))[j]
    ix = dl + np.rint(np.linspace(0, dh - dl - 1, hi - lo)).astype(int)
    for k in ("pos", "mask", "body"):
        z[k][lo:hi] = donor[k][ix]
    z["rgb"][lo // 4 : hi // 4] = donor["rgb"][ix[::4] // 4]
    valid = z["mask"][1:] & z["mask"][:-1]
    z["motion"][1:] = np.where(valid[..., None], np.diff(z["pos"], axis=0), 0)
    z["motion"][lo] = 0
    if hi < len(z["motion"]):
        z["motion"][hi] = 0
    return z


def marker(a, b, words, df):
    exclude = set(tokens(b))
    return min(
        (w for _, w in queries(a, words) if len(w) >= 4 and w not in exclude),
        key=lambda w: (df[w], w),
        default=None,
    )


def plan(rows, proposal, training_texts):
    df = Counter(w for t in training_texts for w in set(tokens(t)))
    ix = {w: i for i, w in enumerate(proposal["words"])}
    if proposal["keys"].tolist() != list(map(key, rows)) or len(rows) % 2:
        raise ValueError("panel mismatch")
    pairs = []
    for i in range(0, len(rows), 2):
        if rows[i]["video_ref"] != rows[i + 1]["video_ref"]:
            raise ValueError("different recordings")
        sides = []
        for j in (i, i + 1):
            w = marker(rows[j]["text"], rows[j ^ 1]["text"], ix, df)
            if w is None:
                break
            q = int(proposal["scores"][j, :, ix[w]].argmax())
            sides.append(
                {"key": key(rows[j]), "word": w, "frequency": df[w], "segment": q}
            )
        if len(sides) == 2:
            pairs.append(sides)
    return pairs


def score_pairs(pairs, preds):
    result = []
    for pair in pairs:
        sides = []
        for i, host in enumerate(pair):
            own, other = host["word"], pair[1 - i]["word"]
            s = {**host}
            for mode in ["real", "target", "opposite"]:
                text = preds[host["key"]][mode]
                a, b = (own, other) if mode == "real" else (other, own)
                s[mode] = a in tokens(text) and b not in tokens(text)
            sides.append(s)
        result.append(sides)
    total = {"pairs": len(pairs)}
    for m in ["real", "target", "opposite"]:
        total[m + "_sides"] = sum(s[m] for pair in result for s in pair)
        total[m + "_both"] = sum(all(s[m] for s in pair) for pair in result)
        if m != "real":
            total[m + "_strict"] = sum(
                all(s["real"] and s[m] for s in pair) for pair in result
            )
    return {"summary": total, "details": result}


def main():
    p = argparse.ArgumentParser()
    for k in ["csv", "base", "root", "weights", "verifier", "out", "proposer"]:
        p.add_argument(k, type=Path)
    a = p.parse_args()
    catalog_rows = catalog(a.csv)
    rows = heldout(catalog_rows, load(a.base))
    base = a.root / "rgb"
    for folder in [a.verifier, a.proposer]:
        if verify(a.out / folder.name, folder) != list(map(key, rows)):
            raise ValueError("wrong keys")
        if audit(rows, base, load(folder / "training.json"), "test") != load(
            a.out / folder.name / "audit.json"
        ):
            raise ValueError("inputs changed")
    train = {key(r): r["text"] for r in catalog_rows.values() if r["split"] == "train"}
    texts = [train[r["key"]] for r in load(a.proposer / "training.json")]
    pairs = plan(rows, read(a.out / a.proposer.name / "proposals.npz"), texts)
    dest = a.out / ("substitution_" + a.proposer.name)
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "pairs.json", pairs)
    enc = Temporal(a.weights)
    inputs = []
    for pair in pairs:
        d = [read(base / "features" / (s["key"] + ".npz")) for s in pair]
        for i, s in enumerate(pair):
            q = pair[1 - i]["segment"]
            for mode, j in [("target", q), ("opposite", (q + 2) % 4)]:
                z = replace_window(d[i], d[1 - i], s["segment"], j)
                inputs.append(((s["key"], mode), pack(z, enc).astype("f2")))
    for folder in [a.verifier, a.proposer]:
        sealed = load(a.out / folder.name / "sealed.json")
        real = {r["key"]: r["hypothesis"] for r in sealed if r["mode"] == "real"}
        hypotheses = generate(Predictor(folder), inputs)
        preds = {
            s["key"]: {
                "real": real[s["key"]],
                **{m: hypotheses[s["key"], m]["text"] for m in ("target", "opposite")},
            }
            for pair in pairs
            for s in pair
        }
        file = dest / (folder.name + "_predictions.json")
        write(file, preds)
        score = score_pairs(pairs, load(file))
        score["predictions_sha256"] = digest(file)
        score["candidate_pairs"] = len(rows) // 2
        write(dest / (folder.name + "_results.json"), score)
        print(folder, score["summary"], flush=True)


if __name__ == "__main__":
    main()
