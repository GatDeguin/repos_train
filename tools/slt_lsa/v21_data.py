"""Pinned input partitions. The fitting code never loads DEV references."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .transfer import digest
from .v14_data import load_pose
from .v14_single import certified
from .v15_text_score import read

PLAN = "a03cccb93f879f0342bb4bf1244ad2b3098b91900f15a346ee904ffeb66ea0e6"
FIT = "2d670c04d022373fdd9ad5057233d06323a8625bb4f71c6cf9e02b235ff24b8d"
EXTRA = "36a9a6c19abdb9d60790c1856f2dbdd72476931913dbb582c3de22d77817f6d4"
NATIVE_EXTRA = "86f725ed9b7135c6a9c8f948c4de1eda324be8d5e347f818a7e2d1518cc1e299"
PROTOCOL = "f800d6b0db4fddca4853ab38b56d54267162eae14a0248ede8ef107650fdca21"
RULE = Path(__file__).resolve().parents[2] / "research/SLT_V21_PROTOCOL.md"
ROUTES = ("dev", "mp4", "extra", "native_extra")


def save(path, data):
    raw = (
        json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=1)
        + "\n"
    ).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("existing record differs: " + path.name)
    else:
        with path.open("xb") as f:
            f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def separated(train, other):
    for field in ("key", "episode", "group", "pose", "video"):
        if {r[field] for r in train} & {r[field] for r in other}:
            raise ValueError("overlap: " + field)


def plan(root):
    if digest(RULE) != PROTOCOL:
        raise ValueError("contract")
    data = read(root / "bank21/model.json", PLAN)
    train = data["fit"]
    rest = data["dev"] + data["extra"]
    if (
        [len(train), len(data["dev"]), len(data["extra"])] != [568, 134, 6]
        or not all(r["split"] == "train" and r["fold"] in range(5) for r in train)
        or not all(r["split"] == "dev" and r["fold"] is None for r in rest)
    ):
        raise ValueError("partition")
    for k in ("key", "pose", "video"):
        if len({r[k] for r in train + rest}) != 708:
            raise ValueError("duplicate " + k)
    separated(train, rest)
    for fold in range(5):
        separated(
            [r for r in train if r["fold"] != fold],
            [r for r in train if r["fold"] == fold],
        )
    return data


def labels(root, rows):
    gold = read(root / "bank21/fit.json", FIT)
    if any(r["split"] != "train" or r["key"] not in gold for r in rows):
        raise ValueError("TRAIN only")
    return [gold[r["key"]] for r in rows]


def pose(root, r, native=False):
    k = r["key"]
    area = root / r["area"]
    scan = read(area / "scans" / (k + ".json"), r["scan"])
    if (
        scan["key"] != k
        or scan["video"] != r["video"]
        or not certified(scan, r["review"], 0, r["frames"], r["fps"])
    ):
        raise ValueError("single signer screen")
    if native:
        if r["split"] != "dev":
            raise ValueError("unexpected second view")
        folder = root / ("replay16/x" if r["area"] == "held15" else "bank21/native")
        with np.load(folder / (k + ".npz"), allow_pickle=False) as f:
            x = f["x"]
        if (
            x.shape != (r["samples"], 505)
            or x.dtype != np.float16
            or not np.isfinite(x).all()
            or hashlib.sha256(x.tobytes()).hexdigest() != r.get("native", NATIVE_EXTRA)
        ):
            raise ValueError("replay integrity")
    else:
        x = load_pose(area / "x" / (k + ".npz"), k, r["pose"])
    if (
        len(x) != r["samples"]
        or len(x) < 24
        or not np.isin(x[:, 404:505], [0, 1]).all()
    ):
        raise ValueError("clock or mask")
    # Never reuse derivatives (including those in archived tensors).
    x = x[:, :505].copy()
    x[:, 202:404] = 0
    return x


def change(x, mode):
    if mode == "real":
        return x
    if mode == "shuffle":
        return np.random.default_rng(21100 + len(x)).permutation(x)
    if mode == "reverse":
        return x[::-1].copy()
    if mode == "static":
        return np.repeat(x[[len(x) // 2]], len(x), axis=0)
    if mode == "blank":
        return np.zeros_like(x)
    areas = {"no_face": (59, 101), "no_hands": (17, 59), "no_head": (0, 5)}
    if mode not in areas:
        raise ValueError("unknown control")
    lo, hi = areas[mode]
    y = x.copy()
    y[:, lo * 2 : hi * 2] = 0
    y[:, 404 + lo : 404 + hi] = 0
    return y
