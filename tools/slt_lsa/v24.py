"""V24. Cross-recording local quantity probe and independent free Spanish decoder."""

import argparse
from pathlib import Path

import numpy as np
from safetensors.numpy import save as encode

from . import v24_motion as m
from .transfer import digest
from .v15_text_score import read
from .v21_data import pose, save, separated
from .v22_data import data, native
from .v23 import control_fit, control_predict
from .v23_text import load

TASK = "d8e97f9fecce555a0b99e6e998549c3048cbf28eb7abe0899e6db9dffdaa4cdc"
NATIVE = "4eace1e46da42a036bdd306c47383fc5a878a82f79eafa58c6c630d801d18f95"
DOC = Path(__file__).resolve().parents[2] / "research/SLT_V24_PROTOCOL.md"
PROTOCOL = "de9afd61b5bebdc97aa95f6a29c7744556496606e44c4fbceef5e11531c389be"
DECODER = "d12a239158713a691e9eae3a0a5913b6f7b3595eacb94091e7797c7c405b62e5"
MODES = (
    "null",
    "static",
    "reverse",
    "shuffle",
    "early",
    "late",
    "face",
    "hands",
    "lag",
)


def metadata(root):
    old = read(
        root / "pending24/metadata.json",
        "a2724238c9599b121d3fbac08bd8d7ab49aab0812fe9dc80542887caa95ed421",
    )
    batch = read(
        root / "batch24/amounts.json",
        "d3cff50f839620d1f488c157ac6dd322b2404c8031e2f6b4697ad51226a260dd",
    )
    amounts = old["archive"] | old["supplement"] | batch
    if len(amounts) != 568 + 26 + 50 or any(v != 0 for v in amounts.values()):
        raise ValueError("ambiguous source")
    return amounts


def inputs(root):
    amounts = metadata(root)
    if digest(DOC) != PROTOCOL:
        raise ValueError("changed protocol")
    q = read(root / "lab24/task.json", TASK)
    alt = read(root / "lab24/native.json", NATIVE)
    rows = {int(i): r for i, r in q["rows"].items()}
    spans = {
        int(i): {word: ranges}
        for word, cases in q["labels"].items()
        for i, ranges in cases.items()
    }
    train = sorted(set(spans) | set(q["negative"]))
    test = sorted(i for i, r in rows.items() if r["group"] in q["excluded_groups"])
    if set(train + test) != set(rows) or len(train) != 41 or len(test) != 69:
        raise ValueError("panel mismatch")
    separated([rows[i] for i in train], [rows[i] for i in test])
    for w in m.WORDS:
        if len({rows[i]["group"] for i, v in spans.items() if w in v}) < 3:
            raise ValueError("support")
    x = {}
    y = {}
    for i, r in rows.items():
        k = r["key"]
        if r["split"] != "train" or q["metadata"][k] != 0 or amounts.get(k) != 0:
            raise ValueError("ineligible")
        x[i] = pose(root, r)
        if k in alt:
            b = alt[k]
            if (
                i not in test
                or b["video"] != r["video"]
                or r["samples"] != b["samples"]
            ):
                raise ValueError("tracking mismatch")
            y[i] = native(root, k, b)
    if len(y) != 13:
        raise ValueError("missing second view")
    return rows, spans, train, test, x, y


def decoder(root, out, rows, test):
    path = out / "spanish"
    t = read(path / "fit.json", DECODER)
    old, _ = data(root)
    amounts = metadata(root)
    if any(amounts.get(r["key"]) != 0 for r in old):
        raise ValueError("unchecked decoder inputs")
    excluded = read(
        root / "open23/excluded.json",
        "8103b947078414867b49541efd0cf2de10ed582c9b7e2566da1a793b333bb5b5",
    )
    if t["train"] != [
        i for i, r in enumerate(old) if i not in excluded and r["group"] not in (24, 35)
    ]:
        raise ValueError("wrong training rows")
    separated([old[i] for i in t["train"]], [rows[i] for i in test])
    if (
        digest(path / "config.json") != t["config"]
        or digest(path / "state.npz") != t["weights"]
    ):
        raise ValueError("decoder changed")
    return load(path)


def baselines(x):
    z = m.block(x).reshape(len(x), -1)
    return {
        "duration": np.array([np.log(len(x))]),
        "posture": np.r_[z.mean(0), z.std(0)],
        "edges": z[[0, -1]].flatten(),
        "masks": x[:, 404:505].astype(float).mean(0),
    }


def infer(seq, nets, controls, span=None, detail=True):
    out = {k: control_predict(t, baselines(seq)[k]) for k, t in controls.items()}

    def call(x, kind):
        return m.readout(m.raw(nets[kind], x, kind))

    for k in m.KINDS:
        out[k] = call(seq, k)
    if detail:
        for k in ("M", "C"):
            base = out[k]
            ctrl, energy = m.matched(seq, base["span"])
            base["control"] = ctrl
            base["energy"] = energy
            a, b = (
                (base["span"], ctrl)
                if span is None
                else (span[k]["span"], span[k]["control"])
            )
            for mode in MODES:
                base[mode] = call(m.alter(seq, mode), k)
            for tag, win in [("removed", a), ("matched", b)]:
                for suffix, inner in [("", False), ("_inner", True)]:
                    base[tag + suffix] = call(m.hide(seq, win, inner), k)
                base[tag + "_face"] = call(m.hide(seq, win, region="face"), k)
    return out


def run(root, out):
    rows, spans, train, test, x, y = inputs(root)
    t = {i: x[i] for i in train}
    nets = {kind: m.train(t, spans, kind) for kind in m.KINDS}
    labels = [m.WORDS.index(next(iter(spans[i]))) for i in spans]
    controls = {
        k: control_fit([baselines(t[i])[k] for i in spans], labels)
        for k in baselines(t[train[0]])
    }
    weights = {
        k + "." + field: np.ascontiguousarray(v)
        for k, b in nets.items()
        for field, v in b.items()
    }
    weights.update(
        {
            k + "." + str(i): np.ascontiguousarray(v)
            for k, b in controls.items()
            for i, v in enumerate(b)
        }
    )
    out.mkdir(exist_ok=True, parents=True)
    path = out / "weights.safetensors"
    buf = encode(weights)
    if path.exists():
        if path.read_bytes() != buf:
            raise ValueError("weights differ")
    else:
        path.write_bytes(buf)
    print("weights", digest(path), flush=True)
    fit = save(
        out / "fit.json",
        {
            "train": train,
            "held": test,
            "task": TASK,
            "native": NATIVE,
            "weights": digest(path),
            "contract": PROTOCOL,
            "release": False,
        },
    )
    seen = {i: infer(t[i], nets, controls, detail=False) for i in t}
    results = {}
    for i in test:
        a = infer(x[i], nets, controls, detail=i in y)
        results[i] = {"archive": a}
        if i in y:
            results[i]["native"] = infer(y[i], nets, controls, a)
    print(
        save(
            out / "seal.json",
            {
                "fit": fit,
                "seen": save(out / "training.json", seen),
                "blind": save(out / "blind.json", results),
                "release": False,
            },
        ),
        flush=True,
    )
    dec = decoder(root, out, rows, test)
    result = {}
    keys = []
    seqs = []
    for i in test:
        result[i] = {}
        for tag, s in [("archive", x), ("native", y)]:
            if i not in s:
                continue
            base = results[i]["archive"]["M"]
            v = {"real": s[i]}
            if i in y:
                v.update(
                    {
                        "removed": m.hide(s[i], base["span"]),
                        "matched": m.hide(s[i], base["control"]),
                        "shuffle": m.alter(s[i], "shuffle"),
                    }
                )
            result[i][tag] = {}
            for k, z in v.items():
                keys.append((i, tag, k))
                seqs.append(z)
    words = dec.predict(seqs)
    if words != dec.predict(seqs[::-1])[::-1]:
        raise ValueError("order dependence")
    for (i, tag, k), w in zip(keys, words, strict=True):
        result[i][tag][k] = w
    print(
        save(
            out / "transfer.json",
            {
                "reader": digest(out / "seal.json"),
                "model": DECODER,
                "hypotheses": save(out / "spanish.json", result),
                "release": False,
            },
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fit", "assess", "replay", "guard"])
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("r24"))
    args = p.parse_args()
    if args.action == "guard":
        from .v24_guard import guard

        return guard(args.root, args.out)
    if args.action != "assess":
        run(args.root, args.out)
    if args.action != "fit":
        from .v24_score import assess

        assess(args.root, args.out)


if __name__ == "__main__":
    main()
