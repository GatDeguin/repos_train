"""Freeze and predict without access to the external transcripts. Run from the private root."""

import hashlib
import sys
from pathlib import Path

import numpy as np

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v25_train import write_arrays
from .v26_data import verify
from .v29_discriminative import infer, restore_e
from .v29_stress import FIT_E
from .v30_decode import MODES, Translator
from .v30_dev import FIT
from .v30_probe import trace
from .v30_score import select

KEYS = ("cab1", "cab4", "cab6")
ADMIT = "f331daf7c9e8d7c1224a5b6403e0a25064abdffcb187e81778f8d6d5f96855e1"
REFS = "d5e3a1bbed53d91401ce0950a4e188dc89d3a37e48a4a2caf78557fa81e8e5f2"
DEV = "084233d0ed9b54f7f60223a91b4c4d3278ff71330edc1800b26883a0a0d7b2b3"
PROBE = ("video", "mask", "shuffle", "reverse")
TRIALS = [(u, u, None) for u in MODES] + [
    (str(v) + "_" + u, u, i) for i, v in enumerate((3001, 3007)) for u in MODES
]


def freeze(root):
    dev = read(root / "r30/dev.json", DEV)
    variant, values = select(dev["scores"])
    verify(variant == dev["chosen"] and dev["values"] == values)
    fit = read(root / "r30/fit.json", FIT)
    train = read(root / "r30/train.json", fit["train"])
    records = read(root / "nuevo30/admission.json", ADMIT)["clips"]
    verify(
        set(KEYS)
        == {k for k, r in records.items() if r["admitted_after_visual_review"]}
    )
    expected = read(root / "nuevo30/ref_hashes.json", REFS)
    verify(set(KEYS) == set(expected))
    tracks = {k: digest(root / f"tracks30/{k}.json") for k in KEYS}
    videos = set()
    for k, h in tracks.items():
        rec = records[k]
        d = read(root / f"tracks30/{k}.json", h)
        verify(
            d["video"] == rec["video_sha256"]
            and d["frames"] == rec["frames"]
            and rec["prior_equal_hashes"] == 0
        )
        verify(
            d["mask"] < rec["yellow_y_inclusive"][0]
            and 0 <= rec["dark_terminal_frames"] <= 4
        )
        videos.add(d["video"])
    verify(len(videos) == len(KEYS) and videos.isdisjoint(train["sources"].values()))
    code = {p.name: digest(p) for p in Path(__file__).parent.glob("v30_*.py")}
    return save(
        root / "r30/lock.json",
        {
            "code": code,
            "admission": ADMIT,
            "tracks": tracks,
            "refs": REFS,
            "fit": FIT,
            "dev": DEV,
            "variant": variant,
            "trials": TRIALS,
        },
    )


def inputs(root, k, h):
    d = read(root / f"tracks30/{k}.json", h)
    with np.load(root / f"tracks30/{k}.npz", allow_pickle=False) as z:
        pair = [z[j] for j in ("even", "odd")]
    for x, t in zip(pair, d["streams"], strict=True):
        verify(
            x.shape == (t["length"], 505)
            and hashlib.sha256(x.tobytes()).hexdigest() == t["sha"]
        )
    return pair


def predict(root, stamp):
    verify(stamp == freeze(root))
    lock = read(root / "r30/lock.json", stamp)
    m = Translator(root, FIT)
    old = restore_e(root, FIT_E)
    y = {}
    prior = {}
    curves = {}
    for turn in range(2):
        for k in KEYS[:: 1 - 2 * turn]:
            pair = inputs(root, k, lock["tracks"][k])
            row = {
                name: m.predict(pair, lock["variant"], mode, seed)
                for name, mode, seed in TRIALS[:: 1 - 2 * turn]
            }
            opening = infer(old, pair)
            if turn:
                verify(y[k] == row and opening == prior[k])
            else:
                y[k] = row
                prior[k] = opening
            for mode in PROBE:
                t, z = trace(m, pair, mode)
                key = k + "_" + mode
                if turn:
                    verify(
                        np.array_equal(curves[key], z) and np.array_equal(curves[k], t)
                    )
                else:
                    curves[key] = z
                    curves[k] = t
            print("pass", turn + 1, k, flush=True)
    seal = write_arrays(root / "r30/probe.safetensors", curves)
    return save(
        root / "r30/blind.json",
        {"pred": y, "lock": stamp, "probe": seal, "v29": prior, "passes": 2},
    )


if __name__ == "__main__":
    root = Path(".")
    print(
        freeze(root) if sys.argv[1:] == ["freeze"] else predict(root, sys.argv[1]),
        flush=True,
    )
