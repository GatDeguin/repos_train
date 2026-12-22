"""Post-hoc alignment diagnostic on exposed V27-B data. No new test claims."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

from .v14_single import permits, statistics
from .v15_text_score import read
from .v21_data import save
from .v24_motion import block
from .v25_train import write_arrays
from .v26_data import ROUTES, validate, verify
from .v26_model import energy
from .v27 import transform
from .v27_probe import alterations
from .v27b import HELD, combine, fit, inputs, split

DATA = "a24161be70565b7407a539cf07b00c68daff5450f66f9a0f512d786573c22b38"
PREVIOUS = "a4e08affcc2b23cbb4eac4bde7b0553b6af3a63a3088f13600b35e9482cd57d4"


def context(root, rows, train):
    specs = read(root / "lab27/context.json", DATA)
    result = {}
    lengths = {}
    for alias, v in specs.items():
        k = alias[:-1]
        verify(k in train and rows[k]["lexical_support"] and not v["held"])
        r = rows[k]
        a, b = v["frames"]
        verify(r["group"] == v["source"] and r["frames"][0] == a and b - a == 280)
        scan = read(root / r["path"], r["scan"])
        verify(permits(statistics(scan["faces"][a:b], scan["delta"][a:b])))
        for j, row in rows.items():
            if j != k and row["file"] == r["file"]:
                s, t = row["frames"]
                verify(t <= a or b <= s)
        for tag in ROUTES:
            with np.load(root / f"tracks27/{tag}/{alias}.npz", allow_pickle=False) as f:
                x = f["x"]
            validate(x, v["views"][tag], 32 if tag == "fixed" else b - a)
            if tag == "native":
                result[train.index(k)] = x
        lengths[train.index(k)] = r["frames"][1] - a
    return result, lengths


def channels(x, side):
    hand = block(x)[:, side]
    idx = (17, 38)[side]
    p = x[:, :202].reshape(len(x), 101, 2).astype(float)
    ok = hand[:, -1] > 0
    wrists = p[:, idx]
    a = np.column_stack([wrists, wrists - p[:, 0]])
    f = hand[:, 0:-1].copy()

    def fill(z):
        if not ok.any():
            return np.zeros_like(z)
        t = np.arange(len(z))
        for col in z.T:
            col[~ok] = np.interp(t[~ok], t[ok], col[ok])
        return gaussian_filter1d(z, 0.6, axis=0)

    return fill(a), fill(f), ok


def windows(x, widths, side):
    a, f, ok = channels(x, side)
    spans = np.array([(i, i + n) for n in widths for i in range(len(x) - n + 1)])
    t = spans[:, :1] + (spans[:, 1:] - spans[:, :1] - 1) * np.linspace(0, 1, 7)
    i = t.astype(int)
    w = (t - i)[:, :, None]
    parts = []
    for r in (a, f):
        z = (1 - w) * r[i] + w * r[np.minimum(i + 1, len(x) - 1)]
        parts.extend([z.mean(1), (z - z.mean(1, keepdims=True)).reshape(len(z), -1)])
    return parts, spans, ok[np.rint(t).astype(int)].mean(1)


class Dictionary:
    def __init__(self, examples):
        self.side = int(
            np.argmax(
                np.stack([block(x)[:, :, -1].mean(0) for x in examples.values()]).mean(
                    0
                )
            )
        )
        self.ref = {
            j: windows(x, [12, 20, 30, 40], self.side) for j, x in examples.items()
        }
        scales = []
        for i in range(4):
            z = np.concatenate([v[0][i][::14] for v in self.ref.values()])
            scales.append(max(1.0e-6, float(np.median(cdist(z, z, "sqeuclidean")))))
        self.scales = scales

    def lookup(self, x, role):
        q, spans, ok = windows(x, [8, 12, 16], self.side)
        answer = {}
        prior = np.where(spans.mean(1) < 12, 0.50, 0.0) if role == "a" else 0.0
        for j, (table, addresses, valid) in self.ref.items():
            cost = sum(
                w * cdist(p, u, "sqeuclidean") / s
                for w, p, u, s in zip(
                    [0.14, 0.21, 0.34, 0.31], q, table, self.scales, strict=True
                )
            )
            cost += 0.85 * (2 - ok[:, None] - valid[None, :])
            cost += np.asarray(prior).reshape(-1, 1)
            a, b = np.unravel_index(cost.argmin(), cost.shape)
            answer[j] = {
                "similarity": float(np.exp(-cost[a, b])),
                "query": spans[a].tolist(),
                "reference": addresses[b].tolist(),
            }
        return answer


def sentence(p, m, bank, x, wide=False):
    a = bank.lookup(x, p["job"])
    opts = list(m.all) if wide else m.ids
    j = max(opts, key=lambda z: a[z]["similarity"])
    raw = combine(m.frame, m.all[j]) if p["job"] == "a" else p["raw"]
    return {
        "name": m.all[j],
        "raw": raw,
        "said": raw if p["open"] else "",
        "matches": {m.all[k]: q for k, q in a.items()},
        "gate": p["gate"],
        "cut": p["cut"],
        "margin": p["margin"],
        "job": p["job"],
    }


def locate(x, s):
    u, v = s["matches"][s["name"]]["query"]
    a = (u + v) // 2 - 4
    e = [energy(x[i : i + 8]) for i in range(25)]
    b = min(
        [i for i in range(25) if abs(i - a) >= 8], key=lambda i: (abs(e[i] - e[a]), i)
    )
    return {
        "span": [a, a + 8],
        "control": [b, b + 8],
        "energy": [e[a], e[b]],
        "matched": bool(min(e[a], e[b]) >= 0.8 * max(e[a], e[b]) > 0),
    }


def run(root, out):
    rows, x, d = inputs(root)
    train, query = split(rows, HELD)
    folder = out / "context"
    folder.mkdir(exist_ok=True)
    prior = out / "fresh"
    prev = read(prior / "seal.json", PREVIOUS)
    old = read(prior / "lock.json", prev["lock"])["folds"]["-".join(HELD)]
    m, cfg = fit(rows, train, x, d, prior / "-".join(HELD))
    verify(cfg == old["models"] and train == old["train"] and query == old["query"])
    tracks, n = context(root, rows, train)
    full = Dictionary(tracks)
    short = Dictionary({k: z[: n[k]] for k, z in tracks.items()})
    weights = write_arrays(
        folder / "dictionary.safetensors",
        {f"prototype{j}": v for j, v in tracks.items()},
    )
    lock = save(
        folder / "lock.json",
        {
            "parent": PREVIOUS,
            "train": train,
            "query": query,
            "weights": weights,
            "data": DATA,
            "full": [full.side, full.scales],
            "short": [short.side, short.scales],
            "release": False,
            "development": True,
        },
    )
    trace = {}
    pred = {}
    tests = {}
    spans = {}

    def infer(t, kind="context"):
        return sentence(
            m.call(t),
            m,
            short if kind == "context_short" else full,
            t,
            kind == "context_wide",
        )

    for k in query:
        trace[k] = {}
        for tag in ROUTES:
            t = x[tag][k]
            a = trace[k][tag] = {
                z: infer(t, z) for z in ["context", "context_wide", "context_short"]
            }
            a.update({kind: infer(u) for kind, u in transform(t).items()})
            for kind, pr in a.items():
                pred.setdefault(kind, {}).setdefault(k, {})[tag] = pr["said"]
    for k in query[::-1]:
        for tag in ROUTES[::-1]:
            verify(infer(x[tag][k]) == trace[k][tag]["context"])
    for k in query:
        if rows[k]["job"] != "a":
            continue
        u = spans[k] = locate(x["fixed"][k], trace[k]["fixed"]["context"])
        tests[k] = {}
        for tag in ROUTES:
            tests[k][tag] = {
                "real": trace[k][tag]["context"],
                **{op: infer(z) for op, z in alterations(x[tag][k], u)},
            }
    fields = {
        a: save(folder / (a + ".json"), data)
        for a, data in [
            ("pred", pred),
            ("trace", trace),
            ("spans", spans),
            ("probe", {"tests": tests}),
        ]
    }
    print(
        "seal",
        save(
            folder / "seal.json",
            {"records": fields, "lock": lock, "release": False, "development": True},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("r27"))
    a = p.parse_args()
    run(a.root, a.out)
