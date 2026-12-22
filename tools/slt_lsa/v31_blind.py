"""Freeze the experimental unit and infer on each previously unseen take in isolation."""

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
from .v30_probe import trace
from .v30_score import sentence
from .v31_effect import flip, intervene
from .v31_fit import TRAIN
from .v31_reader import Reader, local_scale, robust
from .v31_select import DEVSTAMP

KEYS = ("p117", "p150", "p93", "p43", "n17_10")
MODES = (
    "video",
    "reverse",
    "shuffle",
    "mask",
    "zero",
    "static",
    "permuted",
    "prior",
    "hands_only",
    "face_only",
)
CHOICE = "969336cba5ce8be0a9f0413568b8a7de10931b2eb343219eddc1a73e39c13ed5"
ADMIT = "55337b420d249a37484cce5a5a7023f4cbca29db37d168cb56a07b2c26a98e8a"
OTHER = "db27fa0ccf888608c1b488bbe0c5b4e8c70ccb5b96c1629a64720e82a1c548c9"
FINALREF = "adc15e8010ea7a9db8bd4ea724a0a3a9e5b71c7409008a0b70247ab3627097dc"


def freeze(root):
    dev = read(root / "r31/dev.json", DEVSTAMP)
    best = read(root / "r31/choice.json", CHOICE)
    old = read(root / "r30/train.json", TRAIN)
    audit = read(root / "alt31/portable/audit.json", ADMIT)["admitted"]
    last = read(root / "fresh31/admission.json", OTHER)["clips"]
    verify(
        set(audit) == set(KEYS[:-1])
        and [k for k, t in last.items() if t["admitted"]] == [KEYS[-1]]
    )
    known = set()
    for pat in ("tracks28/*.sha", "nuevo30/frames/*.sha"):
        for p in root.glob(pat):
            known.update(p.read_text().splitlines())
    verify(len(known) > 79519)
    videos = set()
    regs = {}
    refs = {}
    for k in KEYS:
        p = root / f"tracks31/{k}.json"
        meta = read(p, digest(p))
        case = audit[k] if k in audit else last[k]
        verify(
            meta["video"] == case.get("video", case.get("source_sha256"))
            and meta["span"] == case["active"]
        )
        verify(meta["mask"] == case.get("mask_xyxy", [0, 0, 320, 112]))
        videos.add(meta["video"])
        refs[k] = case.get("ref_sha256", FINALREF)
        regs[k] = digest(p)
        h = root / f"tracks31/{k}.sha"
        verify(digest(h) == meta["active"])
        frames = h.read_text().splitlines()
        a, b = meta["span"]
        verify(len(frames) == b - a and not known.intersection(frames))
        known.update(frames)
    verify(len(videos) == len(KEYS) and videos.isdisjoint(old["sources"].values()))
    code = {p.name: digest(p) for p in Path(__file__).parent.glob("v31_*.py")}
    verify(best["dev"] == DEVSTAMP)
    return save(
        root / "r31/lock.json",
        {
            "dev": DEVSTAMP,
            "choice": CHOICE,
            "train": dev["train"],
            "kind": dev["chosen"],
            "gain": best["gain"],
            "code": code,
            "records": regs,
            "refs": refs,
            "modes": MODES,
        },
    )


def get_pair(root, k, h):
    d = read(root / f"tracks31/{k}.json", h)
    with np.load(root / f"tracks31/{k}.npz", allow_pickle=False) as z:
        pair = [z[j] for j in ("even", "odd")]
    for x, r in zip(pair, d["streams"], strict=True):
        verify(
            len(x) == r["length"]
            and x.shape[1] == 505
            and hashlib.sha256(x.tobytes()).hexdigest() == r["sha"]
        )
    return pair


def one(m, old, pair, kind, gain, direction):
    pred = {}
    curves = {}
    for mode in MODES[::direction]:
        fake = mode == "permuted"
        p, v = m.encode(pair, "video" if fake else mode, fake)
        if mode != "prior":
            curves[mode] = robust(v, kind)
        if mode not in ("hands_only", "face_only"):
            pred[mode] = m.decode(p, v, kind, prior=mode == "prior", gain=gain)
        if mode == "video":
            original = v
            pred["accepted"] = [
                {"text": x["said"], "frames": x["frames"]} for x in pred["video"]
            ]
            for i, seed in enumerate((3101, 3107)):
                pred[str(seed)] = m.decode(p, v, kind, seed=i, gain=gain)
                curves[str(seed)] = robust(v[i : i + 1], kind)
            for i, key in enumerate(("even", "odd")):
                curves[key] = local_scale(v[:, i].mean(0), kind)
    t, z = trace(m.writer, pair, "video")
    curves["v30"] = z[:, m.cols]
    curves["v30_time"] = t
    pred["v30"] = m.writer.predict(pair, "long")
    probes = intervene(m, pair, original)
    for event in probes:
        for loc in ("frames", "control_frames"):
            a, b = event[loc]
            q = flip(pair, a // 2, b // 2, "reverse")
            h, y = m.encode(q)
            candidate = m.decode(h, y, kind, gain=gain)
            event["after_" + loc] = sentence(candidate)
            event["changed_" + loc] = sentence(candidate) != sentence(pred["video"])
    verify(all(np.isfinite(v).all() for v in curves.values()))
    return {"pred": pred, "probes": probes, "specialist": infer(old, pair)}, curves


def predict(root, stamp):
    verify(freeze(root) == stamp)
    lock = read(root / "r31/lock.json", stamp)
    m = Reader(root, lock["train"])
    old = restore_e(root, FIT_E)
    by = {}
    hashes = {}
    for direction in (1, -1):
        for k in KEYS[::direction]:
            pair = get_pair(root, k, lock["records"][k])
            result, data = one(m, old, pair, lock["kind"], lock["gain"], direction)
            check = write_arrays(root / f"r31/{k}.safetensors", data)
            if direction == 1:
                by[k] = result
                hashes[k] = check
            else:
                verify(result == by[k] and check == hashes[k])
            print("pass", direction, k, flush=True)
    return save(
        root / "r31/blind.json",
        {"lock": stamp, "curves": hashes, "by": by, "passes": 2},
    )


if __name__ == "__main__":
    print(
        freeze(Path("."))
        if sys.argv[1:] == ["freeze"]
        else predict(Path("."), sys.argv[1])
    )
