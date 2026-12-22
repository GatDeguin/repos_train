"""Restricted recombination of a learned greeting and a noun phrase from narration."""

import argparse
from os.path import commonprefix
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from .transfer import digest
from .v14_single import permits, statistics
from .v15_text_score import read
from .v21_data import save
from .v25_train import write_arrays
from .v26_data import RESEARCH, ROUTES, validate, verify
from .v26_model import energy
from .v27 import transform
from .v27_apn import local_features
from .v27_data import inputs as first
from .v27_data import split
from .v27_model import Translator, best
from .v27_probe import alterations

DATA = "3049c49fb033930bdeac1407227c4b1881e3438b2367779100237c4dcdad48d8"
PROTOCOL = "859ce85358755971f4d238990bdbcf4d28f5c9e47226d3de385a5a2efb59b7c3"
REVIEW = "f78a154119c33513cda9ce870b1a3a9f407da1efc3f06fe5bacc561fa6dc5df1"
HELD = ("na1", "na2")


def inputs(root):
    root = Path(root)
    verify(digest(RESEARCH / "SLT_V27B_PROTOCOL.md") == PROTOCOL)
    task = read(root / "lab27/fresh.json", DATA)
    verify(not read(root / "lab27/fresh_overlap.json", task["overlap"])["matches"])
    old, tracks, times, _ = first(root, "apn")
    rows = task["rows"]
    review = read(root / "apn27/fresh_review.json", REVIEW)
    views = {t: {} for t in ROUTES}
    d = {}
    taken = set()
    for k, r in rows.items():
        a, b = r["frames"]
        points = {(r["file"], j) for j in range(a, b)}
        verify(not points.intersection(taken))
        taken.update(points)
        if k in old:
            verify(r == old[k] and r["group"] not in ("ig0", "lo0", "na8"))
            d[k] = times[k]
            for tag in ROUTES:
                views[tag][k] = tracks[tag][k]
            continue
        s = read(root / r["path"], r["scan"])
        rec = review[r["group"]]
        verify(
            rec["sha"] == r["scan"]
            and s["video"] == r["file"]
            and 0 <= a < b <= s["n"] == rec["end"]
            and b - a >= 44
        )
        for j in rec["hands"]:
            v = s["faces"][j]
            verify(len(v) == 2 and v[1][1] > v[0][1] + 0.1)
            s["faces"][j] = v[:1]
        verify(
            permits(statistics(s["faces"], s["delta"]))
            and permits(statistics(s["faces"][a:b], s["delta"][a:b]))
        )
        for tag in ROUTES:
            with np.load(root / f"tracks27/{tag}/{k}.npz", allow_pickle=False) as data:
                views[tag][k] = validate(
                    data["x"], r["views"][tag], 32 if tag == "fixed" else b - a
                )
        d[k] = (b - a) / r["fps"]
    split(rows, HELD)
    return rows, views, d


def prefix(sentences):
    parts = [s.replace(" al ", " a el ").split() for s in sentences]
    frame = commonprefix(parts)
    verify(len(frame) >= 2)
    return " ".join(frame)


def combine(frame, name):
    return (frame + " " + name).replace(" a el ", " al ")


class Places:
    """Fit the name bank once. No access to query identity, speech, or companions."""

    def __init__(self, tracks, rows, models):
        self.models = models
        self.frame = prefix([q["text"] for q in rows if q["job"] == "a"])
        self.closes = {i: r["text"] for i, r in enumerate(rows) if r["job"] == "b"}
        self.all = {i: r["mention"] for i, r in enumerate(rows) if r.get("support")}
        self.ids = [
            j
            for j, name in self.all.items()
            if not any(
                name in r["text"].replace(" al ", " a el ")
                for r in rows
                if r["job"] == "a"
            )
        ]
        verify(
            len(self.ids) == 2
            and len(self.all) == 3
            and len(set(self.all.values())) == 3
        )
        wave = [local_features(x) for x in tracks]
        self.scales = []
        for i in range(6):
            z = np.concatenate([u[0][i][::9] for u in wave])
            self.scales.append(
                max(float(np.median(cdist(z, z, "sqeuclidean"))), 1.0e-6)
            )
        self.ref = {j: wave[j] for j in self.all}
        self.bias = {}
        for j, ref in self.ref.items():
            background = np.stack(
                [
                    self.sim(ref, w).max(1)
                    for i, w in enumerate(wave)
                    if i not in self.all
                ]
            )
            self.bias[j] = np.sort(background, axis=0)[-4:].mean(0)

    def state(self):
        return {
            "frame": self.frame,
            "ids": self.ids,
            "labels": {str(i): s for i, s in self.all.items()},
            "scale": self.scales,
            "baseline": {str(i): v.tolist() for i, v in self.bias.items()},
            "closing": {str(i): s for i, s in self.closes.items()},
        }

    def sim(self, a, b):
        d = sum(
            w * cdist(p, q, "sqeuclidean") / scale
            for p, q, w, scale in zip(
                a[0],
                b[0],
                [0.27, 0.11, 0.08, 0.34, 0.12, 0.08],
                self.scales,
                strict=True,
            )
        )
        return np.exp(-2.4 * d)

    def compare(self, x):
        a = local_features(x)
        curves = {}
        for j, ref in self.ref.items():
            table = self.sim(a, ref) - 0.45 * self.bias[j]
            v = table.max(1)
            curves[j] = np.array(
                [v[np.abs(a[1] - i) <= 0.5].max() for i in range(2, 30)]
            )
        return curves

    def call(self, x, kind="local", d=None):
        base = kind if kind in ("duration", "mask", "unordered") else "align"
        role = self.models[base].predict(x, d if base == "duration" else None)
        gate = role["open"] or kind == "ungated"
        ids = list(self.all) if kind == "wide" else self.ids
        if base == "align":
            curves = self.compare(x)
            offset = 8 if role["job"] == "a" else 0
            scores = {j: float(np.mean(np.sort(curves[j][offset:])[-4:])) for j in ids}
        else:
            scores = {j: role["similarities"][j] for j in ids}
        labels = [self.all[j] for j in ids]
        if kind == "swap":
            labels.reverse()
        nom = {word: scores[j] for j, word in zip(ids, labels, strict=True)}
        name = best(nom)
        close = max(self.closes, key=lambda i: role["similarities"][i])
        raw = combine(self.frame, name) if role["job"] == "a" else self.closes[close]
        if kind == "words":
            raw = role["words"]
        return {
            "raw": raw,
            "said": raw if gate else "",
            "name": name,
            "scores": nom,
            "open": bool(gate),
            "job": role["job"],
            "gate": role["gate"],
            "cut": role["cut"],
            "margin": role["margin"],
        }

    def locate(self, x):
        q = self.call(x)
        j, k = self.ids
        if q["name"] == self.all[k]:
            j, k = k, j
        z = self.compare(x)
        delta = z[j] - z[k]
        mid = int(np.argmax(delta[8:])) + 10
        a = min(mid - 4, 24)
        e = [energy(x[i : i + 8]) for i in range(25)]
        b = min(
            [i for i in range(25) if abs(i - a) >= 8],
            key=lambda i: (abs(e[a] - e[i]), i),
        )
        return {
            "span": [a, a + 8],
            "control": [b, b + 8],
            "energy": [e[a], e[b]],
            "matched": bool(min(e[a], e[b]) >= 0.8 * max(e[a], e[b]) > 0),
            "profile": delta.tolist(),
        }


def fit(rows, train, views, d, path):
    tracks = [views["fixed"][k] for k in train]
    r = [dict(rows[k]) for k in train]
    # The private supervision marks narrative spans with an annotated noun phrase.
    # Only the additional training guide has this annotation scheme.
    for t in r:
        t["support"] = bool(t.get("lexical_support", False))
    models = {}
    meta = {}
    for kind in ["align", "duration", "mask", "unordered"]:
        m = Translator(
            tracks,
            [d[k] for k in train],
            [p["text"] for p in r],
            [p["job"] for p in r],
            [p["group"] for p in r],
            kind,
        )
        cfg, params = m.state()
        meta[kind] = {
            "cfg": cfg,
            "sha": write_arrays(path / (kind + ".safetensors"), params),
        }
        models[kind] = m
    model = Places(tracks, r, models)
    meta["place"] = model.state()
    return model, meta


def run(root, out):
    rows, x, d = inputs(root)
    train, query = split(rows, HELD)
    folder = out / "fresh"
    name = "-".join(HELD)
    (folder / name).mkdir(parents=True, exist_ok=True)
    m, meta = fit(rows, train, x, d, folder / name)
    rec = {"train": train, "query": query, "models": meta}
    lock = save(
        folder / "lock.json",
        {"data": DATA, "protocol": PROTOCOL, "folds": {name: rec}, "release": False},
    )
    print("lock", lock, flush=True)
    trace = {}
    pred = {}
    for k in query:
        trace[k] = {}
        for tag in ROUTES:
            t = x[tag][k]
            z = {
                a: m.call(t, a, d[k])
                for a in [
                    "local",
                    "words",
                    "wide",
                    "ungated",
                    "swap",
                    "duration",
                    "mask",
                    "unordered",
                ]
            }
            for label, u in transform(t).items():
                z["shuffle" if label == "mix" else label] = m.call(u)
            trace[k][tag] = z
            for label, o in z.items():
                pred.setdefault(label, {}).setdefault(k, {})[tag] = o["said"]
    for k in query[::-1]:
        for tag in ROUTES[::-1]:
            verify(trace[k][tag]["local"] == m.call(x[tag][k]))
    fields = {
        a: save(folder / (a + ".json"), data)
        for a, data in [("pred", pred), ("trace", trace)]
    }
    print(
        "seal",
        save(folder / "seal.json", {"lock": lock, "records": fields, "release": False}),
        flush=True,
    )
    spans = {}
    tests = {}
    short = {}
    for k in query:
        with np.load(root / f"tracks27/native/{k}.npz", allow_pickle=False) as f:
            raw = f["x"]
        ix = np.rint(np.linspace(0, 43, 32)).astype(int)
        short[k] = {
            label: m.call(z[ix])
            for label, z in [("head", raw[:44]), ("tail", raw[-44:])]
        }
        if rows[k]["job"] != "a":
            continue
        loc = spans[k] = m.locate(x["fixed"][k])
        tests[k] = {}
        for tag in ROUTES:
            tests[k][tag] = {
                "real": trace[k][tag]["local"],
                **{op: m.call(u) for op, u in alterations(x[tag][k], loc)},
            }
    print(
        save(out / "fresh_spans.json", spans),
        save(out / "fresh_probe.json", {"tests": tests, "short": short}),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("r27"))
    a = p.parse_args()
    run(a.root, a.out)
