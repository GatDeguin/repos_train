"""Internal reader of question intent on cross-fitted single-signer tracks."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save as encode
from scipy.spatial.distance import cdist

from . import v23_motion as m
from .transfer import digest
from .v15_text_score import read
from .v21_data import change, pose, save, separated
from .v22_data import data, native

DOC = Path(__file__).resolve().parents[2] / "research"
PROTOCOL = "ac5bd3ee893e1d30e8bf09c1b396f4a24327f1a5b2a5f0bd4377308fbe923a1f"
REVIEW = "bf8b8022da0712aafd6e9d7a74e120d6c34de0cf43c84e88c215bac1a44706d4"
TASK = "eb14677241ec6afc87de13e3159abf8c7667370b18f810dc663434235f1a9a58"
NATIVE = "f59d7624ee0ca46445967f000d28e9dcede6890bfe8487cdab201cd29b3ec69c"
CLOCK = "1cc19e7b57a6d53bddb1e94ff34eb0f738af24bb7ab052a862e5721cd3e2c7a5"
ALERT = {191, 227}
ROUTES = ("archive", "native")


def inputs(root):
    if (
        digest(DOC / "SLT_V23_PROTOCOL.md") != PROTOCOL
        or digest(DOC / "SLT_V23_REVIEW.md") != REVIEW
    ):
        raise ValueError("contract changed")
    rows, _ = data(root)
    task = read(root / "lab23/task.json", TASK)
    alt = read(root / "lab23/native.json", NATIVE)
    clock = read(root / "audit23/interiors.json", CLOCK)
    labels = {i: c for c, items in enumerate(task["intents"]) for i in items}
    ids = sorted(labels.keys() | set(task["outside"]))
    if len(ids) != 24 or len(labels) != 20:
        raise ValueError("panel changed")
    tracks = {}
    for i in ids:
        row = rows[i]
        k = row["key"]
        if (
            task["keys"][str(i)] != k
            or alt[k]["i"] != i
            or alt[k]["video"] != row["video"]
        ):
            raise ValueError("changed clip")
        a, b = clock[str(i)]
        if not 0 <= a < b <= row["samples"]:
            raise ValueError("invalid crop")
        tracks[i] = (a, b, pose(root, row), native(root, k, alt[k]))
    return rows, labels, tracks


def control_fit(xs, ys):
    x = np.array(xs, dtype=float).reshape(len(xs), -1)
    mu = x.mean(0)
    sd = x.std(0).clip(1.0e-5)
    z = ((x - mu) / sd).clip(-4, 4)
    d = cdist(z, z, "sqeuclidean")
    scale = max(1.0e-5, np.median(d[np.triu_indices(len(d), 1)]))
    weight = np.bincount(ys)[ys] / np.mean(np.bincount(ys))
    coef = np.linalg.solve(np.exp(-d / scale) + np.diag(0.25 * weight), np.eye(3)[ys])
    return mu, sd, z, scale, coef


def control_predict(model, x):
    mu, sd, z, scale, coef = model
    a = ((x.reshape(1, -1) - mu) / sd).clip(-4, 4)
    return int((np.exp(-cdist(a, z, "sqeuclidean") / scale) @ coef)[0].argmax())


def score(nets, patches):
    scores, local = map(
        np.array, zip(*(m.predict(net, patches) for net in nets), strict=True)
    )
    return {"choice": int(scores.mean(0).argmax()), "logits": scores.tolist()}, local


def localize(x, nets):
    base, h = score(nets, m.cues(x, True)["v23"])
    win, ctrl, e = m.locate(x, h.mean(0), base["choice"])
    return base, win, ctrl, e


def altered(x, window, kind):
    return m.intervene(x, window, kind)


def trial(model, x, intervals):
    nets = model["v23"]
    cues = m.cues(x)
    out, h = score(nets, cues["v23"])
    win, ctrl, e = m.locate(x, h.mean(0), out["choice"])
    chosen, matched = (win, ctrl) if intervals is None else intervals
    record = {
        "real": out,
        "window": win,
        "control": ctrl,
        "energies": e,
        "v17": score(model["v17"], cues["v17"])[0],
        "locations": [
            m.locate(x, s, int(np.argmax(v)))[0]
            for s, v in zip(h, out["logits"], strict=True)
        ],
        "baselines": {k: control_predict(model[k], cues[k]) for k in m.TAGS[2:]},
    }
    variants = {k: change(x, k) for k in ["shuffle", "reverse", "static", "blank"]}
    for key, span in [("selected", chosen), ("matched", matched)]:
        for kind, suffix in [("turn", ""), ("bridge", "_bridge")]:
            variants[key + suffix] = altered(x, span, kind)
    for k, v in variants.items():
        record[k] = score(nets, m.cues(v, True)["v23"])[0]
    return record


def train(root, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, labels, tracks = inputs(root)
    train_ids = sorted(labels.keys() - ALERT)
    cues = {i: m.cues(x[a:b]) for i, (a, b, x, _) in tracks.items() if i in train_ids}
    predictions = {}
    receipts = {}
    for group in sorted({rows[i]["group"] for i in tracks}):
        fit = [i for i in train_ids if rows[i]["group"] != group]
        held = [i for i in tracks if rows[i]["group"] == group]
        separated([rows[i] for i in fit], [rows[i] for i in held])
        targets = [labels[i] for i in fit]
        if (
            min(
                len({rows[i]["group"] for i in fit if labels[i] == c}) for c in range(3)
            )
            < 3
        ):
            raise ValueError("insufficient groups")
        model = {}
        weights = {}
        receipt = {"train": fit, "held": held, "loss": {}}
        for tag in m.TAGS:
            features = [cues[i][tag] for i in fit]
            if tag in ("v23", "v17"):
                model[tag] = []
                for seed in m.SEEDS:
                    net, cost = m.fit(features, targets, seed)
                    model[tag].append(net)
                    receipt["loss"][f"{tag}/{seed}"] = cost
                    for k, v in net.state_dict().items():
                        weights[f"{tag}.{seed}.{k}"] = v
            else:
                model[tag] = control_fit(features, targets)
                for n, v in enumerate(model[tag]):
                    weights[f"{tag}.{n}"] = torch.as_tensor(v)
        path = out / "models" / f"g{group}.safetensors"
        path.parent.mkdir(exist_ok=True, parents=True)
        blob = encode(weights)
        if path.exists():
            if path.read_bytes() != blob:
                raise ValueError("weight mismatch")
        else:
            path.write_bytes(blob)
        receipt["model"] = digest(path)
        receipts[group] = receipt
        for i in held:
            a, b, x, y = tracks[i]
            primary = trial(model, x[a:b], None)
            secondary = trial(model, y[a:b], (primary["window"], primary["control"]))
            predictions[i] = {
                "archive": primary,
                "native": secondary,
                "start": a,
                "end": b,
                "alert": i in ALERT,
            }
        print("excluded group", group, "fit", len(fit), "held", len(held), flush=True)
    sha = save(out / "blind.json", predictions)
    fit = save(out / "fit.json", receipts)
    return save(
        out / "seal.json",
        {
            "blind": sha,
            "fit": fit,
            "protocol": PROTOCOL,
            "review": REVIEW,
            "task": TASK,
            "native": NATIVE,
            "clock": CLOCK,
            "release": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "assess", "replay", "guard"])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("r23"))
    a = parser.parse_args()
    if a.action == "guard":
        from .v23_guard import run

        print(run(a.root, a.out))
    elif a.action == "fit":
        print(train(a.root, a.out))
    else:
        from .v23_score import evaluate

        if a.action == "replay":
            print(train(a.root, a.out))
        print(evaluate(a.root, a.out))


if __name__ == "__main__":
    main()
