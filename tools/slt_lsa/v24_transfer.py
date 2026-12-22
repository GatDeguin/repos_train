"""Frozen V24 probes into the lexical head. Post-hoc analysis, never release."""

import argparse
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from safetensors.numpy import save as encode

from . import v24_motion as m
from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v23_text import tokens
from .v24 import DOC, decoder, inputs
from .v24_extent import PARENT
from .v24_score import REF, TARGET, language

RULE = "91e9b6fd8063f38ce2060a3bbff080c4e47b62949babb5b58ba2d73d87979de1"
EXTENT = "cd1f4674a57d858fcbd097e42e44ee4b27560ba7236ee0c16c995275e3c7dd0a"
TRAIN = "dd16c3405b9f17ccfdfd071f59cfef8d5cb3a8cd7dfe9cd73ed2a51cbf80ebaf"


def gate(scores):
    z = np.asarray(scores, dtype=float)
    if z.shape != (2,) or not np.isfinite(z).all():
        raise ValueError("invalid activations")
    return z.clip(0, 1)


def fit(dec, seqs, signals, labels):
    if set(seqs) != set(signals) or set(seqs) != set(labels):
        raise ValueError("training mismatch")
    u = []
    residual = []
    for i, x in sorted(seqs.items()):
        target = set(tokens(labels[i]))
        y = np.array([float(w in target) for w in dec.vocab])
        u.append(gate(signals[i]))
        residual.append(y - dec.estimate(x)[1 : len(y) + 1])
    a = np.stack(u)
    return np.linalg.solve(a.T @ a + np.eye(2), a.T @ np.stack(residual))


def adapt(vec, w, scores):
    if w.ndim != 2 or w.shape[0] != 2 or vec.shape != (1 + 3 * w.shape[1],):
        raise ValueError("incompatible language head")
    z = vec.copy()
    z[1 : w.shape[1] + 1] += gate(scores) @ w
    return z


def run(root, out):
    if digest(DOC.with_name("SLT_V24_TRANSFER.md")) != RULE:
        raise ValueError("changed protocol")
    report = read(out / "report.json", PARENT)
    ext = read(out / "extent.json", EXTENT)["cases"]["M"]
    transfer = read(out / "transfer.json", report["transfer"])
    seal = read(out / "seal.json", transfer["reader"])
    fit_receipt = read(out / "fit.json", seal["fit"])
    path = out / "weights.safetensors"
    if digest(path) != fit_receipt["weights"]:
        raise ValueError("changed weights")
    state = load_file(str(path))
    model = {p[2:]: v for p, v in state.items() if p.startswith("M.")}
    rows, _, train, test, x, y = inputs(root)
    dec = decoder(root, out, rows, test)
    known = read(out / "training.json", seal["seen"])
    seen = read(root / "lab24/fit_refs.json", TRAIN)
    w = fit(
        dec,
        {i: x[i] for i in train},
        {int(i): v["M"]["scores"] for i, v in known.items()},
        {int(i): s for i, s in seen.items()},
    )
    buf = encode({"weights": np.ascontiguousarray(w)})
    p = out / "residual.safetensors"
    if p.exists():
        if p.read_bytes() != buf:
            raise ValueError("weights differ")
    else:
        p.write_bytes(buf)
    old = read(out / "spanish.json", transfer["hypotheses"])
    blind = read(out / "blind.json", seal["blind"])
    rows_out = {}
    for i in test:
        k = str(i)
        rows_out[k] = {}
        for route, bank in [("archive", x), ("native", y)]:
            if i not in bank:
                continue
            a = bank[i]
            variants = {"real": a, "blank": np.zeros_like(a)}
            if "control" in ext.get(k, {}):
                for tag in ("span", "control"):
                    variants[tag] = m.hide(a, ext[k][tag])
            entry = {}
            for tag, q in variants.items():
                local = m.readout(m.raw(model, q, "M"))
                vec = dec.estimate(q)
                z = gate(local["scores"])
                base = dec.generate(vec)
                if tag == "real":
                    assert base == old[k][route]["real"]
                    assert all(local[t] == blind[k][route]["M"][t] for t in local)
                entry[tag] = {
                    "base": base,
                    "local": local,
                    "connected": dec.generate(adapt(vec, w, z)) if z.any() else base,
                    "swapped": dec.generate(adapt(vec, w, z[::-1]))
                    if z.any()
                    else base,
                }
            rows_out[k][route] = entry
    h = save(out / "connected.json", rows_out)
    receipt = save(
        out / "connection_seal.json",
        {
            "contract": RULE,
            "parent": PARENT,
            "train": TRAIN,
            "extent": EXTENT,
            "weights": digest(p),
            "predictions": h,
            "release": False,
        },
    )
    print(receipt, flush=True)
    evaluate(root, out, receipt)


def quantity(text, j):
    t = tokens(text)

    def present(j):
        return [i for i, w in enumerate(t) if w in (str(4 + 2 * j), m.WORDS[j])]

    ok = bool(present(j)) and not present(1 - j)
    return {
        "clean": ok,
        "mentioned": bool(present(0) or present(1)),
        "hours": ok and any(t[i + 1 : i + 2] == ["horas"] for i in present(j)),
        "positions": present(j),
    }


def evaluate(root, out, receipt):
    seal = read(out / "connection_seal.json", receipt)
    data = read(out / "connected.json", seal["predictions"])
    refs = {int(k): v for k, v in read(root / "lab24/refs.json", REF).items()}
    negatives = sorted(set(map(int, data)) - set(TARGET) - {514})
    assert len(negatives) == 64
    detail = {}
    for route in ("archive", "native"):
        keys = sorted(int(k) for k, d in data.items() if route in d)
        detail[route] = {}
        for mode in ["base", "connected", "swapped", "blank"]:

            def get(i, mode=mode, route=route):
                d = data[str(i)][route]
                return d["blank"]["connected"] if mode == "blank" else d["real"][mode]

            g = {str(i): {route: {mode: get(i)}} for i in keys}
            metrics = {i: quantity(get(i), j) for i, j in TARGET.items()}
            bg = sorted(set(negatives) & set(keys))
            false = [i for i in bg if quantity(get(i), 0)["mentioned"]]
            detail[route][mode] = {
                "items": metrics,
                "correct": sum(t["clean"] for t in metrics.values()),
                "hours": sum(metrics[i]["hours"] for i in TARGET if i > 10000),
                "false": false,
                "n": len(bg),
                "primary": language(TARGET, route, mode, refs, g),
                "all": language(keys, route, mode, refs, g),
            }
            print(
                route,
                mode,
                detail[route][mode]["correct"],
                len(false),
                detail[route][mode]["hours"],
                detail[route][mode]["all"],
                flush=True,
            )
    print(
        save(
            out / "connection_score.json",
            {"seal": receipt, "detail": detail, "release": False, "independent": False},
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("r24"))
    args = parser.parse_args()
    run(args.root, args.out)
