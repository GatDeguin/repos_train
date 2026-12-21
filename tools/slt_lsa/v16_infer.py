"""Score whole admitted sequences, with no reference text at inference time."""

import argparse
from pathlib import Path

import numpy as np

from .transfer import digest
from .v9_data import save
from .v13_data import verified_json
from .v13_train import configure
from .v14_data import read
from .v15_train import ARCHIVE, SOURCE
from .v16_model import MODES, SEEDS, TRAINED, TRANSFORMS, infer
from .v16_train import DEV, RULE, STAMP, part, quality_predict, read_cohort, trained


def get_card(folder, rows, j):
    card = read(folder / "card.json")
    if (
        digest(RULE) != STAMP
        or card["release"]
        or card["protocol"] != STAMP
        or card["source"] != SOURCE
        or card["references"] != ARCHIVE
    ):
        raise ValueError("invalid scope")
    for name, ix in zip(("fit", "cal", "eval"), part(rows, j), strict=True):
        if card[name] != ix.tolist():
            raise ValueError("fold drift")
    if not card["vocab"] or card["vocab"] != sorted(set(card["vocab"])):
        raise ValueError("bad vocabulary")
    expected = {f"{k}-{s}.safetensors" for k in TRAINED for s in SEEDS} | {
        "availability.npz"
    }
    if set(card["files"]) != expected or any(
        digest(folder / p) != card["files"][p] for p in expected
    ):
        raise ValueError("changed weights")
    return card


def margin(values, cut):
    z = values.copy()
    z[:, :2] -= np.asarray(cut)
    if not np.isfinite(z).all():
        raise ValueError("nonfinite")
    return z


def outputs(folder, card, inputs, quality):
    width = len(card["vocab"]) + 2
    scores = {}
    cuts = card["cuts"]
    with np.load(folder / "availability.npz", allow_pickle=False) as f:
        scores["availability"] = margin(
            quality_predict(quality, f), cuts["availability"]
        )
    for branch in TRAINED:
        conditions = (branch, *TRANSFORMS) if branch == "real" else (branch,)
        all_z = {m: [] for m in conditions}
        for seed in SEEDS:
            net = trained(folder / f"{branch}-{seed}.safetensors", branch, width)
            for name in conditions:
                mode = "real" if name == branch else name
                raw = infer(net, inputs, mode)
                if name == "real":
                    alt = infer(net, inputs[::-1], step=11)[::-1]
                    if not np.allclose(raw, alt, atol=1e-5, rtol=0):
                        raise ValueError("batch dependence")
                    tag = f"seed{seed}"
                    scores[tag] = margin(raw, cuts[tag])
                    if not np.array_equal(
                        scores[tag][:, :2] > 0, margin(alt, cuts[tag])[:, :2] > 0
                    ):
                        raise ValueError("changed decision")
                if name == "blank":
                    if np.ptp(raw, axis=0).max() > 1e-5:
                        raise ValueError("blank carries duration")
                    # A constant input has identical local activations regardless of length.
                    raw = np.broadcast_to(
                        infer(net, [inputs[0][:1]], "blank"), raw.shape
                    )
                all_z[name].append(raw)
        for name, values in all_z.items():
            scores[name] = margin(np.mean(values, axis=0), cuts[branch])
    if set(scores) != set(MODES):
        raise ValueError("missing intervention")
    return scores


def pack(arr, words):
    return {
        "marks": arr[:2].tolist(),
        "terms": dict(zip(words, arr[2:].tolist(), strict=True)),
    }


def run(root, out, dev):
    configure()
    rows = verified_json(root / "r14/data.json", SOURCE)["clips"]
    cards = [get_card(out / f"fold{j}", rows, j) for j in range(5)]
    now, data, quality = read_cohort(root, dev)
    if dev:
        for field in ("key", "episode", "video", "pose"):
            if {r[field] for r in rows} & {r[field] for r in now}:
                raise ValueError("training overlap")
    entry = {}
    average = {}
    words = sorted(set.intersection(*(set(c["vocab"]) for c in cards)))
    if not words:
        raise ValueError("no common terms")
    for j, card in enumerate(cards):
        ix = list(range(len(now))) if dev else card["eval"]
        scores = outputs(out / f"fold{j}", card, [data[i] for i in ix], quality[ix])
        if dev:
            cols = [0, 1] + [2 + card["vocab"].index(w) for w in words]
            for name, v in scores.items():
                average.setdefault(name, []).append(v[:, cols])
        else:
            for i, row in enumerate(ix):
                k = now[row]["key"]
                if k in entry:
                    raise ValueError("duplicate inference")
                entry[k] = {m: pack(scores[m][i], card["vocab"]) for m in MODES}
        print("scored", j, len(ix), flush=True)
    if dev:
        values = {m: np.mean(average[m], axis=0) for m in MODES}
        for i, c in enumerate(now):
            entry[c["key"]] = {m: pack(values[m][i], words) for m in MODES}
    if set(entry) != {r["key"] for r in now}:
        raise ValueError("coverage")
    tag = "dev" if dev else "train"
    pred = out / (tag + ".json")
    save(pred, entry)
    seal = {
        "cards": [digest(out / f"fold{j}/card.json") for j in range(5)],
        "data": DEV if dev else SOURCE,
        "pred": digest(pred),
        "protocol": STAMP,
        "release": False,
    }
    save(out / (tag + "_seal.json"), seal)
    print(tag, len(entry), len(words), "shared terms", seal["pred"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--dev", action="store_true")
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
