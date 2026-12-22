"""Post-hoc discrimination against nearby gestures. Fixed supports and explicit abstention."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial.distance import cdist
from sklearn.svm import SVC

from . import v24_motion as m
from . import v25_local as loc
from . import v25_sequence as seq
from . import v25_train as train
from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v25 import evidence, probes

B = "ea65980818af599b51261faa0fe77cb689134aa820e87cad3fa68fb022a65d6d"
CONTRACT = "54b747134a9abba3c0ed55b9d136bb2eb0b67295bfe6e477bef01854eb3697e5"


def describe(x):
    return m.aggregate(np.column_stack([loc.tracks(x), m.block(x).reshape(len(x), -1)]))


class Detector:
    def __init__(self, z, marks):
        self.names = sorted({v[0] for group in marks.values() for v in group})
        xs = []
        ys = []
        for i, ws in sorted(marks.items()):
            x = z[i]
            y = np.full(len(x), -1)
            for word, a, b in ws:
                if not 0 <= a < b <= len(x):
                    raise ValueError("bad bounds")
                y[max(0, a - 5) : b + 5] = -2
            for word, a, b in ws:
                y[a:b] = self.names.index(word)
            keep = (y >= 0) | ((y == -1) & (np.arange(len(y)) % 3 == 0))
            for v in (x, m.mirror(x)):
                xs.append(describe(v)[keep])
                ys.append(y[keep])
        self.x = np.vstack(xs)
        y = np.concatenate(ys)
        self.scale = max(np.median(cdist(self.x, self.x, "sqeuclidean")), 1.0e-6)
        gram = loc.kernel(self.x, self.x, self.scale)
        self.coef = np.zeros((len(y), len(self.names)))
        self.bias = np.zeros(len(self.names))
        for j in range(len(self.names)):
            model = SVC(
                kernel="precomputed", C=4.0, class_weight="balanced", tol=1.0e-5
            )
            model.fit(gram, y == j)
            self.coef[model.support_, j] = model.dual_coef_[0]
            self.bias[j] = model.intercept_[0]

    def detect(self, x):
        f = describe(x)
        raw = loc.kernel(f, self.x, self.scale) @ self.coef + self.bias
        r = uniform_filter1d(raw, 5, axis=0, mode="nearest")
        center, j = np.unravel_index(r.argmax(), r.shape)
        peak = float(r[center, j])
        return {
            "scores": dict(zip(self.names, r.max(0).tolist(), strict=True)),
            "forced": self.names[j],
            "selected": self.names[j] if peak > 0 else "",
            "window": [max(0, int(center) - 6), min(len(x), int(center) + 7)],
        }


def leave_out(z, marks):
    oof = {}
    for i, ws in marks.items():
        d = Detector(z, {j: a for j, a in marks.items() if i != j})
        oof[i] = []
        for word, a, b in ws:
            x = z[i][a:b]
            w = np.pad(x, ((4, 4), (0, 0)), mode="edge")
            oof[i].append(
                {
                    "gold": word,
                    "available": word in d.names,
                    "real": d.detect(w),
                    "static": d.detect(m.alter(w, "static")),
                    "reverse": d.detect(w[::-1]),
                    "shuffled": d.detect(m.alter(w, "shuffle")),
                }
            )
    return oof


class Contrast(seq.Align):
    def __init__(self, t, z, lab):
        super().__init__(t, z, lab)
        self.detector = Detector(z, lab["objects"])

    def estimate(self, x, c, by_length=False):
        est = super().estimate(x, c, by_length)
        if est["unit"] in self.ratio and c >= 25:
            r = self.detector.detect(x[: c - 6])
            est.update(ref=r["forced"], ref_span=r["window"], detection=r)
        return est

    def read(self, x, c, n, by_length=False):
        e = super().read(x, c, n, by_length)
        e["thresholded"] = (
            e["adapted"] if "detection" not in e or e["detection"]["selected"] else ""
        )
        return e


def run(root, out):
    if digest(train.DOC.with_name("SLT_V25_OBJECTS.md")) != CONTRACT:
        raise ValueError("wrong contract")
    t, z, _u, _rows, _spans, _tr, test, x, y = train.intake(root)
    b = read(out / "b/seal.json", B)
    meta = read(out / "b/fit.json", b["fit"])
    seal = read(out / "seal.json", seq.PARENT)
    lock = read(out / "lock.json", seal["lock"])
    floor = read(out / "train.json", lock["trained"])["floor"]
    trace = read(out / "trace.json", seal["records"]["trace"])
    lab = read(root / "lab25/align.json", seq.LABELS)
    a = Contrast(t, z, lab)
    a.cut = meta["cut"]
    d = a.detector
    dest = out / "c"
    dest.mkdir(parents=True, exist_ok=True)
    net = train.nets(root / "r24/weights.safetensors")
    h = train.write_arrays(
        dest / "detector.safetensors",
        {"x": d.x, "coef": d.coef, "bias": d.bias, "scale": np.array([d.scale])},
    )
    receipt = save(
        dest / "fit.json",
        {
            "weights": h,
            "names": d.names,
            "contract": CONTRACT,
            "parent": B,
            "release": False,
        },
    )
    outputs = {}
    checks = {}
    swaps = {}
    for i in map(str, test):
        if int(i) in t["skip"]:
            continue
        outputs[i] = {}
        for route, bank in [("archive", x), ("native", y)]:
            if int(i) not in bank:
                continue
            v = bank[int(i)]
            orig = trace[i][route]
            p, raw = evidence(net, v)
            modes, interval = probes(v, p, raw)
            events = {}
            for tag, xi in modes.items():
                if xi is None:
                    continue
                r = orig[tag]
                c = r["span"][0] + 4
                if r["number"] or tag == "real":
                    events[tag] = a.read(xi, c, r["number"])
                else:
                    events[tag] = {"adapted": "", "thresholded": "", "number": ""}
            r = orig["real"]
            events["duration"] = a.read(v, r["span"][0] + 4, r["number"], True)
            outputs[i][route] = events
            if r["number"] and events["real"]["ref_span"]:
                checks.setdefault(i, {})[route] = seq.audit(
                    a,
                    v,
                    net,
                    floor,
                    r,
                    {
                        "amount": interval["mask_span"],
                        "entity": events["real"]["ref_span"],
                    },
                )
    for i, source in checks.items():
        for j, target in checks.items():
            if i == j:
                continue
            for route in sorted(set(source) & set(target)):
                p = outputs[i][route]["real"]
                q = outputs[j][route]["real"]
                swaps[f"{i}-{j}-{route}"] = {
                    "quantity": a.editor.render(q["number"], p),
                    "referent": a.editor.render(p["number"], {**p, "ref": q["ref"]}),
                }
    files = {
        k: save(dest / (k + ".json"), v)
        for k, v in [
            ("oof", leave_out(z, lab["objects"])),
            ("events", outputs),
            ("checks", checks),
            ("swaps", swaps),
        ]
    }
    print(save(dest / "seal.json", {"fit": receipt, "files": files, "release": False}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("r25"))
    a = p.parse_args()
    run(a.root, a.out)
