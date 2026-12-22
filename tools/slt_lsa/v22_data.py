"""TRAIN-only views for V22. Never read the DEV manifest or its poses."""

import hashlib
from pathlib import Path

import numpy as np

from .transfer import digest
from .v15_text_score import read
from .v21_data import separated

PLAN = "5c0ea816c4a55426975f330f64d54eb387d97f70af40c78fd30dc7a2837e4b69"
BANK = "93bb9c30ad26e08185d237bc881cbf4e10d547b8ff672a9065cb9bd47de2cd69"
PROTOCOL = "a6a616cd36ff6fe3e42b9bc264afce472da85a1ef076ca10465b861856cd9ff6"
RULE = Path(__file__).resolve().parents[2] / "research/SLT_V22_PROTOCOL.md"


def data(root):
    if digest(RULE) != PROTOCOL:
        raise ValueError("contract")
    plan = read(root / "extra22/plan.json", PLAN)
    rows = plan["rows"]
    bank = read(root / "extra22/bank.json", BANK)
    if (
        len(rows) != 568
        or len(bank) != 122
        or not all(t["split"] == "train" and t["fold"] in range(5) for t in rows)
    ):
        raise ValueError("TRAIN required")
    for f in range(5):
        separated(
            [r for r in rows if r["fold"] != f], [r for r in rows if r["fold"] == f]
        )
    for k, t in bank.items():
        row = rows[t["i"]]
        if (
            k != row["key"]
            or t["video"] != row["video"]
            or t["samples"] != row["samples"]
            or t["origin"]
            != ("extra22" if t["i"] in plan["additional"] else "paired22")
        ):
            raise ValueError("view mismatch")
    return rows, bank


def native(root, k, t):
    with np.load(root / t["origin"] / "x" / (k + ".npz"), allow_pickle=False) as f:
        x = f["x"]
    if (
        x.shape != (t["samples"], 505)
        or x.dtype != np.float16
        or not np.isfinite(x).all()
        or not np.isin(x[:, 404:], [0, 1]).all()
        or hashlib.sha256(x.tobytes()).hexdigest() != t["pose"]
    ):
        raise ValueError("invalid tracking")
    x[:, 202:404] = 0
    return x
