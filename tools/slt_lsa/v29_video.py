"""Private MP4 diagnostics only. Requires single-person review over the complete take."""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path

from .transfer import digest
from .v26_data import verify
from .v28_video import inspect
from .v29_check import FIT_D
from .v29_model import agree
from .v29_tail import decide, restore_d


def start(file, n, dx=0, reverse=None):
    import cv2 as cv
    import mediapipe as mp

    from .camera import sequence, tracked
    from .encode import pack

    cv.setNumThreads(1)
    v = cv.VideoCapture(str(file), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 1])
    parts = [[], []]
    try:
        verify(v.isOpened() and v.get(5) == 25 and round(v.get(7)) == n and n >= 150)
        with ExitStack() as ctx:
            trackers = [
                ctx.enter_context(
                    mp.solutions.holistic.Holistic(
                        model_complexity=1,
                        smooth_landmarks=True,
                        refine_face_landmarks=False,
                        enable_segmentation=False,
                    )
                )
                for _ in parts
            ]
            images = []
            for _ in range(150):
                ok, im = v.read()
                verify(ok)
                h, w = im.shape[:2]
                verify(abs(dx) <= w * 0.02)
                im = im[
                    : round(0.775 * h), round(0.21 * w) + dx : round(0.79 * w) + dx
                ].copy()
                im[round(0.7 * h) :] = 127
                im = cv.resize(
                    im,
                    (512, round(im.shape[0] * 512 / im.shape[1])),
                    interpolation=cv.INTER_AREA,
                )
                images.append(im)
            if reverse is not None:
                a, b = reverse
                verify(0 <= a < b <= len(images))
                images[a:b] = images[a:b][::-1]
            for j, im in enumerate(images):
                parts[j % 2].append(
                    (j / 25, tracked(im, trackers[j % 2]), im.shape[1::-1], None)
                )
    finally:
        v.release()
    for t in parts:
        x = pack(sequence(t, None), None).astype("f2")[:, :505].copy()
        x[:, 202:404] = 0
        yield x


def run(file, root, archived=False, reviewed=False, dx=0, version="E", reverse=None):
    verify(
        archived or reviewed,
        "Se exige revisión completa de una sola persona, sin relevos ni texto en el recorte.",
    )
    os.environ.setdefault("GLOG_minloglevel", "3")
    sha, n = inspect(file, root, archived)
    if version == "E":
        from .v29_discriminative import decide as reader
        from .v29_discriminative import restore_e
        from .v29_stress import FIT_E

        m = restore_e(root, FIT_E)
    else:
        verify(version == "D")
        m = restore_d(root, FIT_D)
        reader = decide
    pair = list(start(file, n, dx, reverse))
    verify(digest(file) == sha)
    r = [reader(*m, x) for x in pair]
    return {
        "sha": sha,
        "n": n,
        "shift": dx,
        "routes": r,
        "said": agree(r),
        "research_only": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--archived", action="store_true")
    group.add_argument("--reviewed-single", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            run(a.file, Path("."), a.archived, a.reviewed_single), ensure_ascii=False
        )
    )
