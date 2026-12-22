"""Private MP4-to-place inference. Full reviewed 25 fps take, without captions in the crop."""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path

from .transfer import digest
from .v14_single import scan_video
from .v26_data import verify
from .v27_predict import certify
from .v28_data import catalog
from .v28_integrated import Integrated
from .v28_reject import checked


def inspect(file, root, archived):
    verify(
        file.is_file() and file.suffix.lower() == ".mp4", "Se necesita un MP4 local."
    )
    stamp = digest(file)
    if archived:
        # The archive is used only for single-person review. No cut or class enters the reader.
        records = catalog(root)
        hits = [k for k, r in records.items() if r["source"] == stamp]
        verify(len(hits) == 1, "Video sin revisión archivada.")
        key = hits[0]
        record = records[key]
        scan, _ = checked(root, record, key)
        verify(record["end"] == scan["n"], "La revisión no cubre el archivo entero.")
    else:
        import mediapipe as mp

        with mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.48
        ) as detector:
            scan, _ = scan_video(file, detector)
        certify(scan, None)
    verify(stamp == scan["video"] and scan["n"] >= 76)
    return stamp, scan["n"]


def trace(file, n):
    import cv2 as c
    import mediapipe as mp

    from .camera import sequence, tracked
    from .encode import pack

    c.setNumThreads(1)
    v = c.VideoCapture(str(file), c.CAP_FFMPEG, [c.CAP_PROP_N_THREADS, 1])
    frames = [[], []]
    try:
        verify(
            v.isOpened() and v.get(5) == 25 and round(v.get(7)) == n,
            "La toma debe tener 25 cuadros por segundo.",
        )
        with ExitStack() as stack:
            trackers = [
                stack.enter_context(
                    mp.solutions.holistic.Holistic(
                        model_complexity=1,
                        smooth_landmarks=True,
                        refine_face_landmarks=False,
                        enable_segmentation=False,
                    )
                )
                for _ in frames
            ]
            for j in range(n):
                ok, im = v.read()
                verify(ok, "Lectura incompleta.")
                h, w = im.shape[:2]
                im = im[: round(0.775 * h), round(0.21 * w) : round(0.79 * w)].copy()
                im[round(0.7 * h) :] = 127
                im = c.resize(
                    im,
                    (512, round(im.shape[0] * 512 / im.shape[1])),
                    interpolation=c.INTER_AREA,
                )
                frames[j % 2].append(
                    (j / 25, tracked(im, trackers[j % 2]), im.shape[1::-1], None)
                )
    finally:
        v.release()
    for t in frames:
        x = pack(sequence(t, None), None).astype("f2")[:, :505].copy()
        x[:, 202:404] = 0
        yield x


def video(file, root, archived=False, reviewed=False):
    verify(
        archived or reviewed,
        "Se requiere una sola persona visible, toma continua y recorte superior sin texto.",
    )
    os.environ.setdefault("GLOG_minloglevel", "3")
    stamp, n = inspect(file, root, archived)
    pair = list(trace(file, n))
    verify(digest(file) == stamp, "La toma cambió durante la lectura.")
    found = Integrated(root).inspect(pair)
    return {
        "events": [
            {"name": e["label"], "seconds": [i / 25 for i in e["span"]]}
            for e in found["events"]
        ],
        "frames": n,
        "fps": 25,
        "release": False,
        "subtitle": None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    approval = p.add_mutually_exclusive_group(required=True)
    approval.add_argument("--archive-review", action="store_true")
    approval.add_argument("--reviewed-single-clean", action="store_true")
    a = p.parse_args()
    try:
        print(
            json.dumps(
                video(a.file, Path("."), a.archive_review, a.reviewed_single_clean),
                ensure_ascii=False,
            )
        )
    except (ValueError, OSError, RuntimeError) as e:
        p.exit(2, f"Sin resultado. {e}\n")
