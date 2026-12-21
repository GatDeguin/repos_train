"""Fail-closed screen for one visible signer per clip. No identity inference."""

import itertools
import math
from pathlib import Path

import numpy as np


def statistics(faces, changes):
    if (
        not faces
        or len(faces) != len(changes)
        or not np.isfinite(changes).all()
        or min(changes) < 0
        or max(changes) > 1
    ):
        raise ValueError("invalid video trace")
    counts = [len(x) for x in faces]
    sg = np.array([v[0] for v in faces if len(v) == 1])
    if len(sg) and (
        sg.shape != (len(sg), 5)
        or not np.isfinite(sg).all()
        or (sg[:, 2:4] <= 0).any()
        or (sg[:, 4] < 0.47999).any()
    ):
        raise ValueError("invalid face trace")
    gap = max([len(list(g)) for key, g in itertools.groupby(counts) if key != 1] + [0])
    jump = (
        float(np.linalg.norm(np.diff(sg[:, :2], axis=0), axis=1).max())
        if len(sg) > 1
        else 1.0
    )
    span = float(np.ptp(sg[:, :2], axis=0).max()) if len(sg) > 1 else 1.0
    return {
        "n": len(faces),
        "one": counts.count(1),
        "multi": sum(i > 1 for i in counts),
        "gap": gap,
        "jump": jump,
        "span": span,
        "peak": max(changes),
    }


def permits(s):
    if not all(
        math.isfinite(s[k]) and s[k] >= 0
        for k in ("n", "one", "multi", "gap", "jump", "span", "peak")
    ):
        return False
    return (
        s["n"] >= 2
        and s["multi"] == 0
        and 0.9 * s["n"] <= s["one"] <= s["n"]
        and s["gap"] <= 10
        and s["jump"] <= 0.085
        and s["span"] < 0.29
        and s["peak"] < 0.12
    )


def certified(scan, review, amount, frames, fps):
    """Require the metadata screen, all frame observations and a separate visual veto."""
    if (
        amount != 0
        or not review
        or review.get("ok") is not True
        or not review.get("reason", "").strip()
    ):
        return False
    summary = statistics(scan["faces"], scan["delta"])
    return (
        summary["n"] == frames
        and abs(scan["fps"] - fps) < 0.01
        and permits(summary)
        and scan["ok"] is True
        and all(
            summary[k] == scan[k] for k in ("n", "one", "multi", "gap", "jump", "span")
        )
        and abs(summary["peak"] - scan["peak"]) < 0.000006
    )


def scan_video(path: Path, detector):
    """Decode every frame in order. A positive result still requires visual review."""
    import cv2

    from .transfer import digest

    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    views = []
    faces = []
    changes = []
    prev = None
    peak = 0.0
    try:
        n = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps < 16 or n < 7:
            raise ValueError("invalid clip")
        ix = set(np.linspace(0, n - 1, 7).round().astype(int))
        while cap.grab():
            ret, bgr = cap.retrieve()
            if not ret:
                raise ValueError("frame decoding failed")
            img = cv2.resize(bgr, (448, 252))
            small = cv2.resize(img, (160, 90), interpolation=cv2.INTER_AREA)
            diff = (
                0.0 if prev is None else float(cv2.absdiff(prev, small).mean() / 255.0)
            )
            if diff >= peak:
                top = small
                peak = diff
            changes.append(round(diff, 5))
            prev = small
            if len(faces) in ix:
                views.append(small)
            seen = []
            for f in (
                detector.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).detections or []
            ):
                b = f.location_data.relative_bounding_box
                seen.append(
                    [
                        round(x, 5)
                        for x in (
                            b.xmin + b.width / 2,
                            b.ymin + b.height / 2,
                            b.width,
                            b.height,
                            f.score[0],
                        )
                    ]
                )
            faces.append(seen)
    finally:
        cap.release()
    if len(faces) != n:
        raise ValueError("incomplete capture")
    s = statistics(faces, changes)
    s["peak"] = peak
    return {
        **s,
        "key": path.stem,
        "video": digest(path),
        "fps": fps,
        "ok": permits(s),
        "faces": faces,
        "delta": changes,
    }, np.hstack(views + [top])
