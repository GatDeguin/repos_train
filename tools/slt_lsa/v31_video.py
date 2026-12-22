"""Read the reviewed interval of a single take. No transcript, audio or paired input."""

import hashlib
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .transfer import digest
from .v21_data import save
from .v26_data import verify


def trace(path, interval, mask):
    os.environ.setdefault("GLOG_minloglevel", "3")
    import cv2 as cv
    import mediapipe as mp

    from .camera import sequence, tracked
    from .encode import pack

    cv.setNumThreads(1)
    v = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 1])
    n, w, h = int(v.get(7)), int(v.get(3)), int(v.get(4))
    fps = v.get(5)
    a, b = interval
    x0, y0, x1, y1 = mask
    verify(
        v.isOpened()
        and 24 <= fps <= 60.1
        and 0 <= a < b <= n
        and 0 <= x0 <= x1 <= w
        and 0 <= y0 <= y1 <= h
    )
    sel = a + np.floor(np.arange(int((b - a) * 25 / fps)) * fps / 25).astype(int)
    verify(len(sel) >= 150 and sel[-1] < b and np.diff(sel).min() >= 1)
    frames = [[], []]
    hashes = []
    try:
        with ExitStack() as ctx:
            runners = [
                ctx.enter_context(
                    mp.solutions.holistic.Holistic(
                        model_complexity=1,
                        smooth_landmarks=True,
                        refine_face_landmarks=False,
                        enable_segmentation=False,
                    )
                )
                for _ in frames
            ]
            j = 0
            for i in range(b):
                verify(v.grab())
                if i < a:
                    continue
                ok, img = v.retrieve()
                verify(ok)
                hashes.append(
                    hashlib.sha256(
                        cv.resize(
                            img[: int(h * 0.75), int(w * 0.31) : int(w * 0.69)],
                            (72, 72),
                            interpolation=cv.INTER_AREA,
                        ).tobytes()
                    ).hexdigest()
                )
                if j == len(sel) or i != sel[j]:
                    continue
                img[y0:y1, x0:x1] = 127
                side = min(512, w)
                small = cv.resize(
                    img, (side, round(h * side / w)), interpolation=cv.INTER_AREA
                )
                frames[j % 2].append(
                    (j / 25, tracked(small, runners[j % 2]), small.shape[1::-1], None)
                )
                j += 1
                if j % 500 == 0:
                    print(j, len(sel), flush=True)
            verify(j == len(sel))
    finally:
        v.release()
    results = []
    for record in frames:
        x = pack(sequence(record, None), None).astype("f2")[:, :505].copy()
        x[:, 202:404] = 0
        verify(x.shape == (len(record), 505) and np.isfinite(x).all())
        results.append(x)
    return (
        results,
        {
            "fps": fps,
            "frames": n,
            "shape": [w, h],
            "span": list(interval),
            "mask": list(mask),
        },
        hashes,
    )


def export(path, key, span, mask, out):
    out.mkdir(exist_ok=True, parents=True)
    h = digest(path)
    pair, meta, hashes = trace(path, span, mask)
    verify(digest(path) == h)
    meta["video"] = h
    meta["streams"] = [
        {
            "sha": hashlib.sha256(x.tobytes()).hexdigest(),
            "length": len(x),
            "hands": float(x[:, 421:463].any(1).mean()),
            "face": float(x[:, 463:].any(1).mean()),
        }
        for x in pair
    ]
    p = out / f"{key}.npz"
    if p.exists():
        with np.load(p, allow_pickle=False) as z:
            verify(
                all(
                    np.array_equal(z[k], x)
                    for k, x in zip(("even", "odd"), pair, strict=True)
                )
            )
    else:
        np.savez_compressed(p, even=pair[0], odd=pair[1])
    p = out / f"{key}.sha"
    text = "".join(x + "\n" for x in hashes)
    if p.exists():
        verify(p.read_text() == text)
    else:
        p.write_text(text)
    meta["active"] = digest(p)
    return save(out / f"{key}.json", meta)


if __name__ == "__main__":
    path, key, *nums = sys.argv[1:]
    verify(len(nums) == 6 and key.replace("_", "").isalnum())
    print(
        export(
            Path(path),
            key,
            list(map(int, nums[:2])),
            list(map(int, nums[2:])),
            Path("tracks31"),
        )
    )
