"""Offline research probe. Frozen allowlist, aligned frame clock, no language output."""

import argparse
import json
from pathlib import Path

import numpy as np

from .transfer import digest
from .v13_data import AXES
from .v14 import abstain, screened
from .v14_data import load_pose
from .v14_local import windows
from .v15 import quality
from .v16 import lookup
from .v17_attribute import explain
from .v17_features import WIDTH, features
from .v17_infer import Localizer
from .visual import RATE, indices


def clock(frames, fps, samples):
    if not np.isfinite(fps) or fps < RATE or frames < 1:
        raise ValueError("unsupported video rate")
    ix = indices(frames, fps)
    if len(ix) != samples or len(set(ix)) != samples or ix[0] != 0 or ix[-1] >= frames:
        raise ValueError("mismatched sample clock")
    return ix


def aligned_video(path, row, native=False):
    import cv2
    import mediapipe as mp

    from .camera import pack, sequence, tracked

    if digest(path) != row["video"]:
        raise ValueError("unapproved file")
    cap = cv2.VideoCapture(str(path))
    record = []
    count = 0
    try:
        if not cap.isOpened():
            raise ValueError("unreadable video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        keep = set(clock(row["frames"], fps, row["samples"]).tolist())
        with mp.solutions.holistic.Holistic(
            model_complexity=1,
            refine_face_landmarks=False,
            smooth_landmarks=True,
            enable_segmentation=False,
        ) as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if native or count in keep:
                    signal = tracked(frame, tracker)
                    if count in keep:
                        record.append((count / fps, signal, frame.shape[1::-1], None))
                count += 1
    finally:
        cap.release()
    if (
        count != row["frames"]
        or len(record) != row["samples"]
        or digest(path) != row["video"]
    ):
        raise ValueError("changed video or incomplete stream")
    x = pack(sequence(record, None), None).astype("f2")[:, :505]
    if not np.isfinite(x).all():
        raise ValueError("bad video representation")
    return x


def probe(model, x, folds, attribution=False):
    result = quality(x)
    if result["status"] == "abstencion":
        return result
    z, h = model.score([features(x)], folds)
    grid = windows(len(x))
    result.update(
        status="experimental", samples=len(x), hz=RATE, meaning_verified=False
    )
    for j, name in enumerate(AXES):
        v = z[0][:, j]
        s = grid[int(np.argmax(v))]
        result["operators"][name] = {
            "margin": float(h[0, j]),
            "marked": bool(h[0, j] > 0),
            "candidate_seconds": [s / RATE, (s + WIDTH) / RATE],
            "constant": bool(np.ptp(v) < 1e-6),
        }
    if attribution:
        result["replica_experiment"] = dict(
            zip(AXES, explain(model, x, folds), strict=True)
        )
    return result


def run(root, pose=None, video=None, native=False, attribution=False):
    if (pose is None) == (video is None) or native and video is None:
        raise ValueError("provide exactly one source, native tracking needs video")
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
    return probe(Localizer(root, root / "r17"), x, folds, attribution)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pose", type=Path)
    g.add_argument("--video", type=Path)
    p.add_argument(
        "--native",
        action="store_true",
        help="track every decoded frame before selecting the 16 Hz clock",
    )
    p.add_argument(
        "--attribution",
        action="store_true",
        help="compare region interventions using a second replica",
    )
    print(json.dumps(run(**vars(p.parse_args())), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
