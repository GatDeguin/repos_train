"""Train the frozen V25 Spanish head and out-of-recording calibration."""

from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from safetensors.numpy import save as encode

from . import v23_text as text
from . import v24_motion as m
from .transfer import digest
from .v15_text_score import read
from .v21_data import labels, pose, save, separated
from .v22_data import data, native
from .v24 import decoder, inputs
from .v24_score import verify

DOC = Path(__file__).resolve().parents[2] / "research/SLT_V25_PROTOCOL.md"
CONTRACT = "cd7236bd1a999e9b5fc8c2f493990e761f4f2eb49aa75527090a82df63f0be69"
TASK = "37a74203a8acb30272fd16885933d5ccbf05fd8de00579f8d01df91fdb547a98"
PREVIOUS = "e9c8e2e55a2888b34cdd6154d543e26f95ecb4691ec691ec69c9405cd6059bd5"
KINDS = ("M", "C")


def intake(root):
    if digest(DOC) != CONTRACT:
        raise ValueError("contract")
    s = read(root / "r24/decision.json", PREVIOUS)
    if s["release"]:
        raise ValueError("parent")
    verify(root, root / "r24")
    t = read(root / "lab25/task.json", TASK)
    for p, h in t["files"].items():
        if digest(root / p) != h:
            raise ValueError("changed inventory")
    amount = read(root / "batch25/amounts.json", t["files"]["batch25/amounts.json"])
    fades = read(root / "batch25/fades.json", t["files"]["batch25/fades.json"])
    z = {}
    u = {}
    for i, r in t["rows"].items():
        if (
            r["split"] != "train"
            or amount[r["key"]] != 0
            or t["ledger"][i] != "pass"
            or fades[i]["frames"]
        ):
            raise ValueError("unsafe input")
        z[i] = pose(root, r)
        if "native" in r:
            if r["native"]["video"] != r["video"]:
                raise ValueError("mismatch")
            u[i] = native(root, r["key"], r["native"])
    rows, spans, train, test, x, y = inputs(root)
    separated(
        [t["rows"][str(i)] for i in list(t["units"]) + t["extra"]],
        [rows[i] for i in test],
    )
    if len(t["units"]) != 19 or len(t["extra"]) != 16 or len(t["skip"]) != 6:
        raise ValueError("panel")
    return t, z, u, rows, spans, train, test, x, y


def decision(pred, floor):
    a, b = (pred[k] for k in KINDS)
    if (
        a["word"]
        and a["word"] == b["word"]
        and min(max(a["scores"]), max(b["scores"])) > floor
    ):
        return a["word"]
    return ""


def calibrate(oof, truth):
    if set(oof) != set(truth):
        raise ValueError("incomplete")
    points = []
    for f in [0, 0.15, 0.30, 0.45]:
        a = {i: decision(v, f) for i, v in oof.items()}
        hits = sum(bool(w) and a[i] == w for i, w in truth.items())
        false = sum(not w and bool(a[i]) for i, w in truth.items())
        points.append({"hits": hits, "false": false, "floor": f, "net": hits - false})
    return points, max(points, key=lambda p: p["net"])["floor"]


def write_arrays(path, weights):
    buf = encode({k: np.ascontiguousarray(v) for k, v in weights.items()})
    if path.exists():
        if path.read_bytes() != buf:
            raise ValueError("modified weights")
    else:
        path.write_bytes(buf)
    return digest(path)


def nets(path):
    d = load_file(str(path))
    return {k: {p[2:]: v for p, v in d.items() if p.startswith(k + ".")} for k in KINDS}


def fit(root, out):
    t, z, _u, rows, spans, train, test, x, _y = intake(root)
    out.mkdir(exist_ok=True, parents=True)
    decoder(root, root / "r24", rows, test)
    old, _ = data(root)
    from .v24 import DECODER

    spec = read(root / "r24/spanish/fit.json", DECODER)
    corpus = [old[i] for i in spec["train"]]
    extra = [str(i) for i in t["extra"]]
    extended = corpus + [t["rows"][i] for i in extra]
    separated(extended, [rows[i] for i in test])
    if len({r["key"] for r in extended}) != 494:
        raise ValueError("duplicates")
    ys = labels(root, corpus) + [t["texts"][i] for i in extra]
    dest = out / "spanish"
    if not (dest / "config.json").is_file():
        text.fit([pose(root, r) for r in corpus] + [z[i] for i in extra], ys, dest)
    d = text.load(dest)
    if d.vocab != sorted({w for s in ys for w in text.tokens(s)}):
        raise ValueError("vocabulary mismatch")
    print("Spanish", len(extended), len(d.vocab), flush=True)
    dev_groups = {t["rows"][str(i)]["group"] for i in t["dev"]}
    groups = sorted({rows[i]["group"] for i in train} | dev_groups)
    oof = {}
    check = {}
    for group in groups:
        f = {i: x[i] for i in train if rows[i]["group"] != group}
        held = sorted(set(train) - set(f))
        net = {k: m.train(f, spans, k) for k in KINDS}
        if group in dev_groups:
            check[group] = write_arrays(
                out / f"g{group}.safetensors",
                {k + "." + name: w for k, v in net.items() for name, w in v.items()},
            )
        for i in held:
            oof[i] = {k: m.readout(m.raw(net[k], x[i], k)) for k in KINDS}
        print(group, len(held), flush=True)
    truth = {i: next(iter(spans.get(i, {})), "") for i in train}
    points, floor = calibrate(oof, truth)
    rec = {
        "release": False,
        "parent": PREVIOUS,
        "contract": CONTRACT,
        "task": TASK,
        "points": points,
        "floor": floor,
        "dev": check,
        "examples": len(extended),
        "weights": digest(dest / "state.npz"),
        "config": digest(dest / "config.json"),
        "oof": save(out / "oof.json", oof),
        "train": [r["key"] for r in extended],
    }
    print(points, save(out / "train.json", rec), flush=True)


if __name__ == "__main__":
    fit(Path("."), Path("r25"))
