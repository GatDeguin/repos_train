"""Research only. Inspect one verified track, without issuing a translation."""

import argparse
import json
from pathlib import Path

import numpy as np

from .transfer import digest
from .v14 import abstain, screened
from .v14_data import load_pose
from .v14_local import windows
from .v15 import quality
from .v16 import lookup
from .v17 import aligned_video
from .v17_features import WIDTH, track
from .v18_infer import Detector, probe, propose
from .v18_transfer import NAMES, amounts
from .visual import RATE


def inspect(model, x, folds, attribution=False):
    result = quality(x)
    if result["status"] == "abstencion":
        return result
    a = track(x)
    grid = windows(len(a))
    proposals = propose(model, a, folds, ("v18",))
    if attribution:
        probe(model, a, folds, proposals)
    record = proposals["v18"]
    s = grid[int(np.argmax(record["ensemble"]))]
    result.update(
        status="experimental",
        hz=RATE,
        samples=len(a),
        meaning_verified=False,
        selective_movement_verified=False,
    )
    result["operators"]["neg"] = {
        "margin": record["margin"],
        "marked": record["margin"] > 0,
        "candidate_seconds": [s / RATE, (s + WIDTH) / RATE],
        "constant": bool(np.ptp(record["ensemble"]) < 1e-6),
    }
    result["operators"]["question"] = {
        "margin": record["question"],
        "marked": record["question"] > 0,
    }
    result["movement_q90"] = {
        k: dict(
            zip(("reversal", "speed", "shuffled_reversal"), row.tolist(), strict=True)
        )
        for k, row in zip(NAMES, amounts(a), strict=True)
    }
    if attribution:
        result["replicas"] = [
            {
                k: v[k]
                for k in ("start", "control", "activity", "base", "effect", "soft")
            }
            for v in (record, record["reverse_seeds"])
        ]
    return result


def run(root, pose=None, video=None, native=False, attribution=False):
    if (pose is None) == (video is None) or native and video is None:
        raise ValueError("provide one source, native tracking needs video")
    field, value = ("key", pose.stem) if pose else ("video", digest(video))
    picked = lookup(root, field, value)
    if picked is None:
        return abstain("fuera_de_la_lista_revisada")
    tag, row = picked
    if video:
        s, _ = screened(video)
        if not s["ok"] or s["video"] != value or s["n"] != row["frames"]:
            return abstain("toma_individual_no_confirmada")
        x = aligned_video(video, row, native)
    else:
        x = load_pose(pose, row["key"], row["pose"])
    if len(x) != row["samples"]:
        return abstain("reloj_inconsistente")
    folds = range(5) if tag == "dev" else [row["fold"]]
    return inspect(Detector(root, root / "r18", compare=False), x, folds, attribution)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pose", type=Path)
    g.add_argument("--video", type=Path)
    p.add_argument("--native", action="store_true")
    p.add_argument("--attribution", action="store_true")
    print(json.dumps(run(**vars(p.parse_args())), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
