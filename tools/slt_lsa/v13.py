"""Local V13 diagnostic from camera or MP4. No translation output."""

import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .corpus import sha
from .transfer import digest
from .v6_score import load
from .v13_data import AXES, RULE
from .v13_extract import TRAIN_HASH
from .v13_infer import pack
from .v13_model import predict
from .v13_train import configure, restore


class Predictor:
    def __init__(self, root):
        self.models = []
        cuts = []
        for j in range(5):
            folder = Path(root) / f"fold-{j}"
            plan = load(folder / "plan.json")
            card = load(folder / "model.json")
            if (
                plan["fold"] != j
                or plan["train"] != TRAIN_HASH
                or card["protocol"] != digest(RULE)
                or card["plan"] != digest(folder / "plan.json")
                or card["release"] is not False
            ):
                raise ValueError("invalid V13 diagnostic")
            for k in ("seed1301", "seed1302"):
                self.models.append(
                    restore(folder / (k + ".safetensors"), card["weights"][k]["hash"])
                )
            cuts.append(card["cut"])
        self.cut = np.mean(cuts, axis=0)
        if np.shape(cuts) != (5, 2) or not np.isfinite(cuts).all():
            raise ValueError("invalid cut")

    def raw(self, xs):
        x, n = pack(xs)
        results = [predict(m, x, n, np.arange(len(n)), keep=True) for m in self.models]
        logit = np.mean([z for z, _ in results], axis=0)
        local = [np.mean(v, axis=0) for v in zip(*(q for _, q in results), strict=True)]
        return logit, local

    def infer(self, x, times):
        x = np.ascontiguousarray(x[:, :505], dtype=np.float16)
        t = np.asarray(times, dtype=float)
        if (
            t.ndim != 1
            or not len(t)
            or len(t) != len(x)
            or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0)
        ):
            raise ValueError("bad clock")
        mask = x[:, 404:505].astype(float)
        if mask.shape != (len(x), 101) or not ((mask == 0) | (mask == 1)).all():
            raise ValueError("bad mask")
        hands, face = float(mask[:, 17:59].mean()), float(mask[:, 59:].mean())
        enough = (
            len(x) >= 12
            and hands >= 0.125
            and face >= 0.5
            and np.quantile(np.diff(t), 0.9) < 0.2
        )
        d = {
            "release": False,
            "text": None,
            "samples": len(t),
            "sha256": sha(x.tobytes()),
            "start": float(t[0]),
            "end": float(t[-1]),
            "hands": hands,
            "face": face,
            "status": "experimental" if enough else "abstencion",
            "operators": {},
        }
        if enough:
            z, local = self.raw([x])
            for i, k in enumerate(AXES):
                score = round(float(z[0, i]), 5)
                d["operators"][k] = {
                    "logit": score,
                    "threshold": float(self.cut[i]),
                    "marked": bool(score > self.cut[i]),
                    "local": np.round(local[0][:, i], 5).tolist(),
                }
            d["block_starts"] = t[::8].tolist()
        return d


def halves(frame):
    h, w = frame.shape[:2]
    if h < 2 or w < 2:
        raise ValueError("empty side")
    return frame[:, : w // 2], frame[:, w // 2 :]


def tracks(path):
    """Two fixed non-overlapping regions for offline recordings. No identity inference."""
    import cv2
    import mediapipe as mp

    from .camera import sequence, tracked

    cap = cv2.VideoCapture(str(path))
    with ExitStack() as stack:
        stack.callback(cap.release)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or fps < 16:
            raise ValueError("se requiere un video de al menos 16 Hz")
        trackers = [
            stack.enter_context(
                mp.solutions.holistic.Holistic(
                    model_complexity=1,
                    refine_face_landmarks=False,
                    smooth_landmarks=True,
                    enable_segmentation=False,
                )
            )
            for _ in range(2)
        ]
        buffers = [[], []]
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            stamp = index / fps
            index += 1
            if stamp + 1e-6 < len(buffers[0]) / 16:
                continue
            for part, buf, tracker in zip(
                halves(frame), buffers, trackers, strict=True
            ):
                buf.append((stamp, tracked(part, tracker), part.shape[1::-1]))
        if not buffers[0]:
            raise ValueError("sin cuadros")
        return [sequence(b, None) for b in buffers]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path)
    src.add_argument("--camera", type=int)
    p.add_argument("--experimental", action="store_true", required=True)
    p.add_argument("--whole", action="store_true")
    p.add_argument(
        "--two-tracks", action="store_true", help="Mitades fijas de archivo completo"
    )
    p.add_argument("--seconds", type=float, default=12)
    p.add_argument("--hop", type=float, default=2)
    a = p.parse_args()
    if a.two_tracks and (not a.whole or a.video is None):
        p.error("Dos pistas requiere --video y --whole")
    if a.camera is not None and (a.whole or a.camera < 0):
        p.error("Cámara requiere ventanas finitas e índice no negativo")
    if not (
        0 < a.hop <= a.seconds
        and math.isfinite(a.seconds)
        and round(16 * a.seconds) > 0
    ):
        p.error("Duración o paso inválidos")
    from .camera import capture, sequence
    from .camera import pack as packed

    configure()
    predictor = Predictor(a.root)

    def emit(side, d):
        result = predictor.infer(packed(d, None), d["times"])
        print(
            json.dumps({"track": side, **result}, ensure_ascii=False, allow_nan=False),
            flush=True,
        )

    if a.two_tracks:
        for side, d in zip(("left", "right"), tracks(a.video), strict=True):
            emit(side, d)
    else:
        source = a.video if a.video is not None else a.camera
        empty = True
        for window in capture(source, None if a.whole else a.seconds, a.hop):
            emit("whole", sequence(window, None))
            empty = False
        if empty:
            p.error("No se recibieron cuadros")


if __name__ == "__main__":
    main()
