"""Front end for reviewed full takes. No audio or strings in the visual interface."""

import hashlib
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .transfer import digest
from .v21_data import save
from .v26_data import verify


def trace(path, box, mask=0):
    import cv2 as cv
    import mediapipe as mp

    from .camera import sequence, tracked
    from .encode import pack

    cv.setNumThreads(1)
    v = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 1])
    fps = v.get(5)
    n = int(v.get(7))
    verify(v.isOpened() and 24 <= fps <= 61 and n > 180)
    x0, y0, x1, y1 = box
    verify(0 <= x0 < x1 <= v.get(3) and 0 <= y0 < y1 <= v.get(4))
    ix = np.floor(np.arange(int(n * 25 / fps)) * fps / 25).astype(int)
    verify(ix[-1] < n and np.diff(ix).min() >= 1)
    records = [[], []]
    try:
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
                for _ in records
            ]
            j = 0
            for i in range(n):
                verify(v.grab())
                if j >= len(ix) or i != ix[j]:
                    continue
                ok, bgr = v.retrieve()
                verify(ok)
                im = bgr[y0:y1, x0:x1].copy()
                if mask:
                    im[mask - y0 :] = 127
                im = cv.resize(
                    im,
                    (512, round(512 * (y1 - y0) / (x1 - x0))),
                    interpolation=cv.INTER_AREA,
                )
                records[j % 2].append(
                    (j / 25, tracked(im, trackers[j % 2]), im.shape[1::-1], None)
                )
                j += 1
            verify(j == len(ix))
    finally:
        v.release()
    result = []
    for r in records:
        x = pack(sequence(r, None), None).astype("f2")[:, :505].copy()
        x[:, 202:404] = 0
        verify(x.shape == (len(r), 505) and np.isfinite(x).all())
        result.append(x)
    return result, n, fps


def export(path, key, out, box, mask):
    os.environ.setdefault("GLOG_minloglevel", "3")
    h = digest(path)
    tracks, n, fps = trace(path, box, mask)
    verify(digest(path) == h)
    rec = {
        "video": h,
        "frames": n,
        "fps": fps,
        "crop": box,
        "mask": mask,
        "streams": [],
    }
    for j, x in enumerate(tracks):
        rec["streams"].append(
            {
                "sha": hashlib.sha256(x.tobytes()).hexdigest(),
                "length": len(x),
                "hands": float(x[:, 421:463].any(1).mean()),
                "face": float(x[:, 463:].any(1).mean()),
            }
        )
    out.mkdir(exist_ok=True, parents=True)
    p = out / (key + ".npz")
    if p.exists():
        with np.load(p, allow_pickle=False) as f:
            verify(
                all(
                    np.array_equal(f[k], x)
                    for k, x in zip(("even", "odd"), tracks, strict=True)
                )
            )
    else:
        np.savez_compressed(p, even=tracks[0], odd=tracks[1])
    print(save(out / (key + ".json"), rec), flush=True)


if __name__ == "__main__":
    import sys

    k = sys.argv[1]
    if k in ("cab1", "cab4", "cab6"):
        export(
            Path("nuevo30/src") / (k + ".mp4"),
            k,
            Path("tracks30"),
            [403, 0, 1517, 837],
            756,
        )
    else:
        raise ValueError("unreviewed video")
