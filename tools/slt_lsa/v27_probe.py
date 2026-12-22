"""Cross-route interventions fixed on the sparse view, without reading query captions."""

import argparse
from pathlib import Path

import numpy as np

from .v15_text_score import read
from .v21_data import save
from .v25_train import write_arrays
from .v26_data import ROUTES, verify
from .v26_model import energy, hide
from .v27_apn import Compose
from .v27_data import HELD, inputs, split
from .v27_model import Translator

SEALS = {
    "cn": "ac72c38d349157749f29a34fde2b31e8cc1ff0c4fa5876222b88a2ca3ed86ed2",
    "apn": "9309569aae1a272bdaf4f6fdd365552d8bc88838d5a55fc03e801670c16446b6",
}


def records(folder, bank):
    s = read(folder / "seal.json", SEALS[bank])
    return read(folder / "lock.json", s["lock"]), {
        k: read(folder / (k + ".json"), v) for k, v in s["records"].items()
    }


def rebuild(rows, views, sec, ids, bank, folder, meta):
    x = [views["fixed"][k] for k in ids]
    r = [rows[k] for k in ids]
    m = Translator(
        x,
        [sec[k] for k in ids],
        [a["text"] for a in r],
        [a["job"] for a in r],
        [a["group"] for a in r],
    )
    cfg, state = m.state()
    verify(
        meta["align"]["cfg"] == cfg
        and write_arrays(folder / "align.safetensors", state) == meta["align"]["sha"]
    )
    c = Compose(x, r) if bank == "apn" else None
    if c:
        verify(c.receipt() == meta["compose"])
    return m, c


def infer(x, m, c):
    p = m.predict(x)
    sent = p["words"]
    if c:
        sent, _details = c.utterance(x, p)
    return {
        "said": sent if p["open"] else "",
        "raw": sent,
        "gate": p["gate"],
        "margin": p["margin"],
        "cut": p["cut"],
    }


def locate(x, m):
    q = m.predict(x)
    sign = 1 if q["margin"] >= 0 else -1

    def impact(i):
        w = m.predict(hide(x, (i, i + 8)))
        return q["gate"] - w["gate"] + sign * (q["margin"] - w["margin"])

    effects = [impact(i) for i in range(25)]
    a = int(np.argmax(effects))
    e = [energy(x[i : i + 8]) for i in range(25)]
    b = min(
        [i for i in range(25) if abs(i - a) >= 8], key=lambda i: (abs(e[i] - e[a]), i)
    )
    return {
        "span": [a, a + 8],
        "control": [b, b + 8],
        "energy": [e[a], e[b]],
        "matched": bool(min(e[a], e[b]) >= 0.8 * max(e[a], e[b]) > 0),
        "effects": effects,
    }


def alterations(x, loc):
    for name in ["span", "control"]:
        a, b = loc[name]
        yield name, hide(x, (a, b))
        for op, y in [
            ("freeze", x[a + 4]),
            ("reverse", x[a:b][::-1]),
            ("mix", x[a:b][np.random.default_rng(2702).permutation(8)]),
        ]:
            z = x.copy()
            z[a:b] = y
            yield name + "_" + op, z


def run(root, out, bank):
    rows, views, d, raw = inputs(root, bank)
    folder = out if bank == "cn" else out / "apn"
    lock, rec = records(folder, bank)
    loc = {}
    tests = {}
    short = {}
    for held in HELD[bank]:
        name = "-".join(held)
        meta = lock["folds"][name]
        tr, q = split(rows, held)
        verify([tr, q] == [meta["train"], meta["query"]])
        m, c = rebuild(rows, views, d, tr, bank, folder / name, meta["models"])
        for k in q:
            # Apply to all clips. A 1.8 s center crop is shorter than any example.
            z = raw[k]
            n = round(rows[k]["fps"] * 1.8)
            a = (len(z) - n) // 2
            verify(a >= 0)
            crop = z[a + np.rint(np.linspace(0, n - 1, 32)).astype(int)]
            short[k] = infer(crop, m, c)
            if not rows[k]["job"]:
                continue
            u = loc[k] = locate(views["fixed"][k], m)
            tests[k] = {}
            for tag in ROUTES:
                t = views[tag][k]
                v = tests[k][tag] = {"real": infer(t, m, c)}
                verify(
                    v["real"]["said"]
                    == rec["pred"]["compose" if c else "align"][k][tag]
                )
                v.update({kind: infer(x, m, c) for kind, x in alterations(t, u)})
    print(
        bank,
        save(out / (bank + "_spans.json"), loc),
        save(out / (bank + "_probe.json"), {"short": short, "tests": tests}),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("r27"))
    a = p.parse_args()
    for name in HELD:
        run(a.root, a.out, name)
