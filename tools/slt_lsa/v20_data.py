"""Private single-person recordings, deterministic clock and support checks."""

import hashlib
from pathlib import Path

import numpy as np

from .transfer import digest
from .v13_data import verified_json
from .v14_data import load_pose, read
from .v14_single import certified
from .v19_model import body, coverage
from .visual import indices

RULE = Path(__file__).resolve().parents[2] / "research/SLT_V20_PROTOCOL.md"
STAMP = "3538af3394f05182ec4d5edc3095019f34c0ada8d0c3bd831303245767e41603"
DATA = "690f678929e1acbd94122de51f5d4d7a443af4542d08b63688745ab954218830"
PLAN = "9326dbb2ccf008b689ab31ca72832d4e4817db3aaea8c2a4e1c2fe87986b6d3c"
NATIVE = "8ad5059c78ce33fe1db816f85870c78a40561d2937297db29d9a5a3a79587d24"
ROUTES = ("archive", "native")


def inventory(root):
    if digest(RULE) != STAMP:
        raise ValueError("protocol modified")
    clips = verified_json(root / "r20/data.json", DATA)["clips"]
    plan = verified_json(root / "r20/plan.json", PLAN)
    rows = {r["idx"]: r for r in clips}
    if (
        not len(rows)
        == len({r["video"] for r in clips})
        == len({r["pose"] for r in clips})
        == 75
    ):
        raise ValueError("duplicate recording")
    for r in clips:
        folder = root / r["area"]
        key = r["key"]
        scan = read(folder / "scans" / (key + ".json"))
        if (
            r["split"] not in ("train", "dev")
            or scan["video"] != r["video"]
            or scan["key"] != key
            or not certified(scan, r["review"], 0, r["frames"], r["fps"])
        ):
            raise ValueError("single-person screen not satisfied")
        if (folder / "video" / (key + ".sha")).read_text() != r["video"]:
            raise ValueError("wrong source")
        times = indices(r["frames"], r["fps"]) / r["fps"]
        lo, hi = np.searchsorted(
            times, np.array([r["pad"], r["pad"] + r["duration"]]) - 1e-8
        )
        if (lo, hi, len(times)) != (r["start"], r["end"], r["samples"]) or hi - lo < 24:
            raise ValueError("bad timing")
    return rows, plan


def features(x):
    # The classifier sees ordered pose only. Nothing here depends on text or video id.
    z = body(x)
    return {
        "z": z,
        "coverage": coverage(x),
        "duration": np.array([np.log(len(x))]),
        "posture": z.mean(0),
    }


def load(root, rows, native, subset=None):
    if native:
        manifest = verified_json(root / "replay20/manifest.json", NATIVE)
    bank = {}
    for i, r in rows.items():
        if subset is not None and i not in subset:
            continue
        k = r["key"]
        if native:
            m = manifest[k]
            with np.load(root / "replay20" / (k + ".npz"), allow_pickle=False) as f:
                x = f["x"]
            if (
                m["video"] != r["video"]
                or m["idx"] != i
                or x.shape != (r["samples"], 505)
                or x.dtype != np.float16
                or not np.isfinite(x).all()
                or hashlib.sha256(x.tobytes()).hexdigest() != m["pose"]
            ):
                raise ValueError("native replay mismatch")
        else:
            x = load_pose(root / r["area"] / "x" / (k + ".npz"), k, r["pose"])
        if len(x) != r["samples"]:
            raise ValueError("length mismatch")
        try:
            bank[i] = features(x[r["start"] : r["end"]])
        except ValueError:
            if not native or m["ok"]:
                raise
            bank[i] = None
        if native and m["ok"] != (bank[i] is not None):
            raise ValueError("quality mismatch")
    return bank


def train_only(rows, ids, excluded):
    forbidden = {rows[i]["episode"] for i in excluded}
    return sorted(
        i
        for i in ids
        if rows[i]["episode"] not in forbidden and rows[i]["split"] == "train"
    )
