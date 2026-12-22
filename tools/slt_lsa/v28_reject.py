"""Open-set checks for the V27-D two-place welcome model, private research only."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load
from sklearn.svm import SVC

from .transfer import digest
from .v14_single import permits, statistics
from .v15_text_score import read
from .v21_data import save
from .v25_train import write_arrays
from .v26_data import RESEARCH, ROUTES, validate, verify
from .v27 import transform
from .v27_welcome import CALIBRATION, Welcome, video, weights
from .v27b import first, inputs

PROTOCOL = "ae61454bc918c66270361b9d114149e446a2ffefe292f499083518bd6e2271b3"
META = "491d538f3150667efb487379e4b36a39f2759b539bd59cb8f0d9eac98e59125f"
TEST = "de2171de8679ff8b85c4fba6edeebfb7608c17b2824d8b40c27b5894466e8463"
REVIEW = "e84d5a7311df2c2be07de45a002de0360e41ca3f6531d95815f5968d00e66bdd"
POS = ("na1a", "na2a")


def checked(root, rec, key):
    p = Path("apn27/scan") / (key + ".json")
    s = read(root / p, rec["sha"])
    verify(s["video"] == rec["source"] and len(s["faces"]) == s["n"] >= rec["end"])
    for j in rec["hands"]:
        f = s["faces"][j]
        swap = int((key, j) == ("lo4", 2745))
        verify(len(f) == 2)
        face, hand = f[swap], f[1 - swap]
        verify(
            hand[0] > face[0] + 0.1
            if key == "lo3" and j in (3014, 3015)
            else hand[0] > face[0] + 0.05 and hand[1] > face[1]
            if swap
            else hand[1] > face[1] + 0.1
        )
        s["faces"][j] = [face]
    m = statistics(s["faces"][: rec["end"]], s["delta"][: rec["end"]])
    verify(permits(m))
    return s, m


def clips(root, new):
    if new:
        rows = read(root / "reject28/manifest.json", META)
        views = read(root / "reject28/views.json", TEST)
        review = read(root / "reject28/review.json", REVIEW)
    else:
        rows = read(
            root / "lab27/other.json",
            "481911dee19a0e15776a04f0c6eddcc92eb3bf51c4cf39f6838693efdde7bf25",
        )
        views = {k: r["views"] for k, r in rows.items()}
        review = read(
            root / "outside27/review.json",
            "4519f626c92b7ed26fee13388bf9dc132927ee69d4676ec6bc30fd47aaf973db",
        )
    ret = {}
    for k, r in rows.items():
        a, b = r["frames"]
        rec = review[r["source"]]
        s, m = checked(root, rec, r["source"])
        verify(
            r["held"]
            and s["video"] == r["file"]
            and rec["sha"] == r["scan"]
            and m == r["stats"]["source"]
            and b - a >= 32
        )
        z = statistics(s["faces"][a:b], s["delta"][a:b])
        verify(permits(z) and r["stats"]["first"] == z)
        ret[k] = []
        for t in ROUTES:
            with np.load(
                root / ("tracks28" if new else "tracks27") / t / (k + ".npz"),
                allow_pickle=False,
            ) as f:
                ret[k].append(
                    validate(f["x"], views[k][t], 32 if t == "fixed" else b - a)
                )
    return rows, ret


def history(root):
    rows, x, _ = inputs(root)
    old, y, *_ = first(root, "apn")
    extra, q = clips(root, False)
    for k in rows | old:
        if k.endswith("a"):
            q[k] = [(x[t] | y[t])[k] for t in ROUTES]
    meta = rows | old | extra
    verify(len(q) == len({meta[k]["file"] for k in q}) == 17)
    return meta, q


def features(m, x):
    a = m.read(x)
    z = m.bank.lookup(x, "a")
    return a, np.hstack(
        [
            a["gate"],
            a["gap"],
            *[np.r_[z[j]["similarity"], z[j]["components"]] for j in m.labels],
        ]
    )


def fit(root, out):
    verify(digest(RESEARCH / "SLT_V28_PROTOCOL.md") == PROTOCOL)
    meta, x = history(root)
    m = Welcome(root / "r27")
    base = read(root / "r27/welcome.json", CALIBRATION)["cut"]
    cuts = {m.read(x[k][0])["text"]: base for k in POS}
    a = []
    b = []
    calib = {}
    for k in sorted(x):
        r, s = [features(m, v) for v in x[k]]
        for p, f in (r, s):
            a.append(f)
            b.append(int(k in POS and p["text"] == meta[k]["text"]))
        if k in POS:
            continue
        verify(
            not any(
                z in meta[k].get("text", meta[k].get("subtitle", "")).lower()
                for z in m.labels.values()
            )
        )
        if r[0]["text"] == s[0]["text"]:
            name = r[0]["text"]
            g = min(r[0]["gap"], s[0]["gap"])
            cuts[name] = max(cuts[name], g)
            calib[k] = [name, g]
    a = np.array(a)
    mean = a.mean(0)
    scale = a.std(0).clip(0.01)
    clf = SVC(kernel="linear", C=1).fit((a - mean) / scale, b)
    out.mkdir(exist_ok=True, parents=True)
    sha = write_arrays(
        out / "reject.safetensors",
        {"mean": mean, "scale": scale, "w": clf.coef_[0], "bias": clf.intercept_},
    )
    lock = {
        "protocol": PROTOCOL,
        "weights": sha,
        "base": base,
        "by_name": cuts,
        "global": max(cuts.values()),
        "calibration": calib,
        "train": sorted(x),
        "files": sorted(meta[k]["file"] for k in x),
        "positives": list(POS),
        "release": False,
    }
    return save(out / "reject.json", lock)


class Filter:
    def __init__(self, root, out, stamp):
        self.info = read(out / "reject.json", stamp)
        self.model = Welcome(root / "r27")
        self.weights = load(weights(out / "reject.safetensors", self.info["weights"]))

    def call(self, views):
        v = self.info
        w = self.weights
        p = self.model.infer(views, v["base"])
        gap = p["gap"]
        raw = p["consensus"]
        z = p["hypothesis"]
        score = min(
            float(
                ((features(self.model, x)[1] - w["mean"]) / w["scale"]) @ w["w"]
                + w["bias"][0]
            )
            for x in views
        )
        return {
            "D": z,
            "R": raw if raw and gap > v["by_name"][raw] else "",
            "global_cut": raw if gap > v["global"] else "",
            "G": z if score > 0 else "",
            "gap": gap,
            "score": score,
            "release": False,
            "subtitle": None,
        }


def evaluate(root, out, stamp, new):
    f = Filter(root, out, stamp)
    if new:
        rows, q = clips(root, True)
        verify(
            len(q) == len({r["file"] for r in rows.values()}) == 8
            and all(r["file"] not in f.info["files"] for r in rows.values())
        )
    else:
        rows, q = history(root)
    res = {}
    for k, v in sorted(q.items()):
        z = res[k] = {"original": f.call(v)}
        for op in transform(v[0]):
            z[op] = f.call([transform(u)[op] for u in v])
    for k in sorted(q, reverse=True):
        verify(f.call(q[k]) == res[k]["original"])
    h = save(
        out / ("open.json" if new else "history.json"), {"lock": stamp, "pred": res}
    )
    print(h)
    for algo in ["D", "R", "global_cut", "G"]:
        for op in ["original", "static", "mix", "reverse", "blank"]:
            y = {k: r[op][algo] for k, r in res.items() if r[op][algo]}
            print(
                algo,
                op,
                sum(k in POS and rows[k]["text"] == p for k, p in y.items()),
                list(y),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fit", "history", "open", "infer"])
    p.add_argument("--stamp")
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--reviewed-single", action="store_true")
    p.add_argument("--clip", type=Path)
    a = p.parse_args()
    out = a.root / "r28"
    if a.action == "fit":
        print(fit(a.root, out))
        return
    if a.action == "infer":
        if not (a.clip and a.reviewed_single):
            p.error(
                "Se requiere una apertura presegmentada y revisada de una sola persona."
            )
        print(
            json.dumps(
                Filter(a.root, out, a.stamp).call(video(a.clip, None, True, 0.21)),
                ensure_ascii=False,
            )
        )
        return
    evaluate(a.root, out, a.stamp, a.action == "open")


if __name__ == "__main__":
    main()
