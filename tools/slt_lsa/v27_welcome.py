"""Research CLI for two learned place names. Single presegmented signer, no captions."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load

from .v15_text_score import read
from .v21_data import save
from .v26_data import ROUTES, verify
from .v27_context import PREVIOUS
from .v27_factor import PARENT, Separate
from .v27_model import best, score
from .v27_predict import Reader, sha, video
from .v27b import combine, inputs

FACTOR = "9400a164ee5483358b73d10b3266781b798b6b57beedecfe045e7483fab87186"


def weights(path, stamp):
    raw = path.read_bytes()
    verify(sha(raw) == stamp, "invalid weights")
    return raw


class Welcome(Reader):
    def __init__(self, out):
        prev = read(out / "fresh/seal.json", PREVIOUS)
        folder = out / "fresh"
        state = read(folder / "lock.json", prev["lock"])
        name, fold = next(iter(state["folds"].items()))
        self.train = fold["train"]
        m = fold["models"]
        meta = m["align"]["cfg"]
        self.restore(
            weights(folder / name / "align.safetensors", m["align"]["sha"]), meta
        )
        self.prefix = m["place"]["frame"]
        self.labels = {i: m["place"]["labels"][str(i)] for i in m["place"]["ids"]}
        old = read(out / "context/seal.json", PARENT)
        cfg = read(out / "context/lock.json", old["lock"])
        refs = load(weights(out / "context/dictionary.safetensors", cfg["weights"]))
        self.bank = Separate(
            {int(k.removeprefix("prototype")): refs[k] for k in sorted(refs)}, "factor"
        )
        verify(
            self.train == cfg["train"]
            and self.bank.scales == cfg["full"][1]
            and self.bank.side == cfg["full"][0]
        )

    def read(self, x):
        g = self.metric.row(x)
        gate = float((np.r_[g, 1.0] @ self.gate)[0])
        job = best(score(np.r_[g[self.pos], 1.0] @ self.weights, self.vocab)[0])
        q = self.bank.lookup(x, "a")
        ranked = sorted(self.labels, key=lambda k: -q[k]["similarity"])
        first, second = ranked
        return {
            "text": combine(self.prefix, self.labels[first]),
            "accepted": bool(gate >= self.cut and job == "a"),
            "gap": q[first]["similarity"] - q[second]["similarity"],
            "gate": gate,
            "job": job,
        }

    def infer(self, views, cut):
        a, b = [self.read(t) for t in views]
        raw = (
            a["text"]
            if a["accepted"] and b["accepted"] and a["text"] == b["text"]
            else ""
        )
        gap = min(a["gap"], b["gap"])
        return {
            "consensus": raw,
            "gap": gap,
            "hypothesis": raw if gap > cut else "",
            "cut": cut,
            "release": False,
            "subtitle": None,
        }


def calibrate(root, out):
    rows, x, _ = inputs(root)
    model = Welcome(out)
    ref = {}
    for k in model.train:
        if rows[k]["job"] != "a":
            continue
        a, b = [model.read(x[tag][k]) for tag in ROUTES]
        verify(
            not any(
                n in rows[k]["text"].replace(" al ", " a el ")
                for n in model.labels.values()
            )
        )
        if a["text"] == b["text"]:
            ref[k] = min(a["gap"], b["gap"])
    header = {
        "calibration": ref,
        "cut": max(ref.values()),
        "release": False,
        "factor": FACTOR,
    }
    stamp = save(out / "welcome.json", header)
    print(stamp, header["cut"])
    f = read(out / "factor/seal.json", FACTOR)
    predictions = read(out / "factor/pred.json", f["records"]["pred"])["factor"]
    dev = {}
    for k, p in predictions.items():
        q = model.infer([x[tag][k] for tag in ROUTES], header["cut"])
        if rows[k]["job"] == "a":
            verify(q["consensus"] == (p["fixed"] if p["fixed"] == p["native"] else ""))
        dev[k] = q
    print(save(out / "welcome_dev.json", dev))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("r27"))
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--calibrate", action="store_true")
    p.add_argument(
        "--single-signer",
        action="store_true",
        help="La toma ya se revisó. Se vuelve a aplicar el filtro automático.",
    )
    p.add_argument("clips", type=Path, nargs="*")
    a = p.parse_args()
    if a.calibrate and not a.clips:
        return calibrate(a.root, a.out)
    if not a.single_signer or not a.clips or a.calibrate:
        p.error(
            "Se requiere un clip completo presegmentado y revisado de una sola persona."
        )
    model = Welcome(a.out)
    cut = read(a.out / "welcome.json", CALIBRATION)["cut"]
    for path in a.clips:
        try:
            result = model.infer(video(path, None, True, 0.21), cut)
            print(
                json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False)
            )
        except (ValueError, OSError, RuntimeError) as e:
            p.exit(2, f"Sin hipótesis. {e}\n")


CALIBRATION = "927cf3ee7930f36bce75d75453d17defdbf7029da8b73e0477e075858f637536"
if __name__ == "__main__":
    main()
