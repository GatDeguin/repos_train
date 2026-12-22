"""Post-opening audit. Preserve shoulders for normalization. Never replace V31 results."""

from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file
from scipy.ndimage import gaussian_filter1d

from .v15_text_score import read
from .v21_data import save
from .v26_data import verify
from .v30_data import tokens
from .v30_score import sentence
from .v31_blind import KEYS, get_pair
from .v31_fit import D, frame, normalize
from .v31_reader import Reader, robust
from .v31_score import aggregate, catalog, evaluate

LOCK = "d1a42b3b6faec0c0e1bfbc9ac230d09aa521abebc525173cc964fa353dbd2ab3"
BLIND = "5ca63ef21035ff8c524f0a813c3e11107bf24e62d36479e0a47404db27014c12"
REPORT = "10693b283457fda2fc4ad065bf9a62d765746925a7ed72a76d770954fdd7fff2"
# 16 torso and arm coordinates, 14 head and face, 58 hand features, 88 shapes.
COLS = {
    "body": np.arange(16),
    "head_face": np.arange(16, 30),
    "manual": np.arange(30, D),
}


def isolate(z, region):
    verify(z.shape[-1] == 2 * D)
    out = np.zeros_like(z)
    c = COLS[region]
    both = np.r_[c, c + D]
    out[..., both] = z[..., both]
    return out


@torch.inference_mode()
def classify(model, z):
    nets, _, _, base, _ = model
    a = torch.from_numpy(z)
    d = np.stack([m(a).numpy() - base for m in nets])
    return gaussian_filter1d(d, 0.85, axis=2, radius=2)


def review(root):
    lock = read(root / "r31/lock.json", LOCK)
    blind = read(root / "r31/blind.json", BLIND)
    report = read(root / "r31/report.json", REPORT)
    m = Reader(root, lock["train"])
    out = {}
    for k in KEYS:
        pair = get_pair(root, k, lock["records"][k])
        n = min(map(len, pair))
        meta = read(root / f"tracks31/{k}.json", lock["records"][k])
        folder = "alt31" if k != "n17_10" else "fresh31"
        rows = read(root / folder / f"refs/{k}.json", lock["refs"][k])
        gold = catalog(rows, meta["fps"], meta["span"][0])
        reference = tokens(sentence(rows))
        x = np.stack([normalize(frame(v[:n]), m.real[2]) for v in pair])
        frozen = load_file(root / f"r31/{k}.safetensors")
        verify(np.array_equal(frozen["face_only"], frozen["zero"]))
        t = np.arange(n) / 12.5
        full = classify(m.real, x)
        verify(np.array_equal(robust(full, lock["kind"]), frozen["video"]))
        variants = {}
        for reg in COLS:
            masked = isolate(x, reg)
            retained = robust(classify(m.real, masked), lock["kind"])
            removed = robust(classify(m.real, x - masked), lock["kind"])
            verify(not np.array_equal(retained, frozen["zero"]))
            variants[reg] = evaluate(gold, t, retained, m.words)
            variants["minus_" + reg] = evaluate(gold, t, removed, m.words)
        check = report["by"][k]["local"]
        same = {
            mode: sum(
                all(
                    p["detail"][j][mode]
                    for p in (
                        check[v] for v in ["video", "3101", "3107", "even", "odd"]
                    )
                )
                for j in check["video"]["detail"]
            )
            for mode in ["hit", "first"]
        }
        original = tokens(sentence(blind["by"][k]["pred"]["video"]))
        probes = []
        for q in blind["by"][k]["probes"]:
            w = q["word"]
            i = m.words.index(w)
            loc = round(q["time"] * 12.5)
            effects = {}
            for key in ("frames", "control_frames"):
                a, b = [v // 2 for v in q[key]]
                impacts = {}
                for reg in COLS:
                    # Remove this region after normalization, without modifying other modalities.
                    y = x.copy()
                    y[:, a:b] -= isolate(x[:, a:b], reg)
                    delta = full[1, :, loc].mean(0) - classify(m.real, y)[
                        1, :, loc
                    ].mean(0)
                    if key == "control_frames":
                        verify(abs(delta[i]) < 2e-4)
                    impacts[reg] = {
                        "drop": float(delta[i]),
                        "abs_rank": int(1 + sum(abs(delta) > abs(delta[i]))),
                    }
                effects[key] = impacts
            probes.append(
                {
                    "effects": effects,
                    "word": w,
                    "time": q["time"],
                    "ref": reference.count(w),
                    "raw": original.count(w),
                    "after": tokens(q["after_frames"]).count(w),
                    "distant": tokens(q["after_control_frames"]).count(w),
                }
            )
        out[k] = {"variants": variants, "replication": same, "probes": probes}
    return save(
        root / "r31/regions.json",
        {
            "blind": BLIND,
            "report": REPORT,
            "exploratory": True,
            "by": out,
            "summary": {
                reg: aggregate([v["variants"][reg] for v in out.values()])
                for reg in variants
            },
        },
    )


if __name__ == "__main__":
    print(review(Path(".")))
