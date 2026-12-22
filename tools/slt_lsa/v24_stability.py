"""Filter residual word associations by recording group. Exploratory only."""

import argparse
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from safetensors.numpy import save as encode

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v23_text import tokens
from .v24 import DOC, decoder, inputs
from .v24_motion import hide
from .v24_score import REF, TARGET
from .v24_transfer import EXTENT, TRAIN, adapt, evaluate, gate

RULE = "1ae7bf37210aa47fb05105c648d6c737d667ed9a89ffd895d7e3a9e82891650a"
PREVIOUS = "3ed9cb873eef0e11e20317517b24ca3b8e4ec34e30d6aa85ede9fe657e41363a"


def stable(w, active, groups, present):
    groups = np.asarray(groups)
    sources = np.unique(groups)
    mask = w > 0
    for c, a in enumerate(active.T):
        hit = present & a[:, None]
        count = sum(hit[groups == g].any(0).astype(int) for g in sources)
        mask[c] &= count >= 3
        for g in sources:
            pos = (groups != g) & a
            neg = (groups != g) & ~a
            if not pos.any() or not neg.any():
                mask[c] = False
                break
            mask[c] &= present[pos].mean(0) > present[neg].mean(0)
    return np.where(mask, w, 0)


def counts(text, j):
    t = tokens(text)
    bins = [{"4", "cuatro"}, {"6", "seis"}]
    nums = {
        "cero",
        "un",
        "una",
        "uno",
        "dos",
        "tres",
        "cuatro",
        "cinco",
        "seis",
        "siete",
        "ocho",
        "nueve",
        "diez",
    }
    # Articles un/una are too ambiguous for the stricter small-cardinal check.
    nums -= {"un", "una"}
    count = sum(w in bins[j] for w in t)
    other = sum(w not in bins[j] and (w in nums or w.isdecimal()) for w in t)
    return {"count": count, "other": other, "single": int(count == 1 and not other)}


def edit(a, b):
    row = list(range(len(b) + 1))
    for i, t in enumerate(a):
        old = row
        row = [i + 1]
        for j, u in enumerate(b):
            row.append(min(old[j] + (t != u), row[-1] + 1, old[j + 1] + 1))
    return row[-1]


def diagnostics(root, pred, original):
    refs = read(root / "lab24/refs.json", REF)

    def remove(t):
        return [w for w in tokens(t) if w not in {"4", "6", "cuatro", "seis"}]

    summary = {}
    for route in ["archive", "native"]:
        summary[route] = {}
        for name, source, column in [
            ("base", original, "base"),
            ("dense", original, "connected"),
            ("stable", pred, "connected"),
        ]:
            result = {}
            for i, j in TARGET.items():
                k = str(i)
                row = source[k][route]
                src = remove(row["real"]["base"])
                txt = row["real"][column]
                result[k] = {
                    "events": {t: counts(q[column], j) for t, q in row.items()},
                    "delta": edit(src, remove(txt)),
                    "edits": edit(remove(refs[k]), remove(txt)),
                    "position": [
                        p
                        for p, t in enumerate(tokens(txt))
                        if t in ("4", "6", "cuatro", "seis")
                    ],
                }
            summary[route][name] = result
            print(
                name,
                route,
                "single",
                sum(t["events"]["real"]["single"] for t in result.values()),
                "other edits vs base",
                sum(t["delta"] for t in result.values()),
                "vs ref",
                sum(t["edits"] for t in result.values()),
            )
    return summary


def run(root, out):
    if digest(DOC.with_name("SLT_V24_STABILITY.md")) != RULE:
        raise ValueError("contract")
    prior = read(out / "connection_score.json", PREVIOUS)
    s = read(out / "connection_seal.json", prior["seal"])
    if digest(out / "residual.safetensors") != s["weights"]:
        raise ValueError("residuals")
    report = read(out / "report.json", s["parent"])
    o = read(out / "transfer.json", report["transfer"])
    b = read(out / "seal.json", o["reader"])
    training = read(out / "training.json", b["seen"])
    labels = read(root / "lab24/fit_refs.json", TRAIN)
    ext = read(out / "extent.json", EXTENT)["cases"]["M"]
    rows, _, train, test, x, y = inputs(root)
    dec = decoder(root, out, rows, test)
    targets = [set(tokens(labels[str(i)])) for i in train]
    active = np.array([gate(training[str(i)]["M"]["scores"]) for i in train]) > 0
    present = np.array([[w in t for w in dec.vocab] for t in targets])
    w = stable(
        load_file(str(out / "residual.safetensors"))["weights"],
        active,
        [rows[i]["group"] for i in train],
        present,
    )
    dest = out / "stable"
    dest.mkdir(exist_ok=True)
    buf = encode({"weights": np.ascontiguousarray(w)})
    p = dest / "residual.safetensors"
    if p.exists():
        if p.read_bytes() != buf:
            raise ValueError("conflict")
    else:
        p.write_bytes(buf)
    kept = [[dec.vocab[i] for i in np.flatnonzero(v)] for v in w]
    print("retained", kept, flush=True)
    original = read(out / "connected.json", s["predictions"])
    pred = {}
    for i in test:
        k = str(i)
        pred[k] = {}
        for route, bank in [("archive", x), ("native", y)]:
            if i not in bank:
                continue
            u = bank[i]
            pred[k][route] = {}
            for tag, rec in original[k][route].items():
                z = gate(rec["local"]["scores"])
                if z.any():
                    a = (
                        u
                        if tag == "real"
                        else np.zeros_like(u)
                        if tag == "blank"
                        else hide(u, ext[k][tag])
                    )
                    v = dec.estimate(a)
                    if dec.generate(v) != rec["base"]:
                        raise ValueError("bad base")
                pred[k][route][tag] = {
                    **rec,
                    "connected": dec.generate(adapt(v, w, z))
                    if z.any()
                    else rec["base"],
                    "swapped": dec.generate(adapt(v, w, z[::-1]))
                    if z.any()
                    else rec["base"],
                }
    h = save(dest / "connected.json", pred)
    receipt = save(
        dest / "connection_seal.json",
        {
            "contract": RULE,
            "parent": PREVIOUS,
            "train": TRAIN,
            "weights": digest(p),
            "predictions": h,
            "release": False,
            "kept": kept,
        },
    )
    print(receipt, flush=True)
    evaluate(root, dest, receipt)
    print(
        save(
            dest / "strict.json",
            diagnostics(root, read(dest / "connected.json", h), original),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("r24"))
    args = parser.parse_args()
    run(args.root, args.out)
