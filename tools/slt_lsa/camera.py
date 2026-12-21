"""Raw-camera route. Reads pixels locally, does not record footage or request a transcript."""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .corpus import sha
from .encode import pack
from .model import Predictor
from .transfer import Temporal
from .visual import RATE, Vision, encode_chunks, geometry, patches


def tracked(frame, tracker):
    h, w = frame.shape[:2]
    long = min(w, 768)
    img = cv2.resize(frame, (long, round(h * long / w)), interpolation=cv2.INTER_AREA)
    q = tracker.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    def part(points, n):
        xy = np.zeros((n, 2), "f")
        m = np.zeros(n, bool)
        if points is not None:
            for j, p in enumerate(points.landmark[:n]):
                if np.isfinite(p.x + p.y) and (n != 33 or p.visibility > 0.25):
                    xy[j] = p.x, p.y
                    m[j] = True
        return xy, m

    face, fm = part(q.face_landmarks, 468)
    xy, m = zip(
        part(q.pose_landmarks, 33),
        part(q.left_hand_landmarks, 21),
        part(q.right_hand_landmarks, 21),
    )
    return {
        "xy": np.concatenate(xy),
        "mask": np.concatenate(m),
        "face_xy": face,
        "face_mask": fm,
    }


def sequence(frames, vision):
    pose = {k: np.stack([f[1][k] for f in frames]) for k in frames[0][1]}
    pose["fps"] = RATE
    pose["source_dimensions"] = np.array(frames[0][2], "f")
    d = geometry(pose, np.arange(len(frames)))
    d["times"] = np.array([f[0] for f in frames], "f")
    d["rgb"] = (
        encode_chunks(vision, [f[3] for f in frames[::4]]).astype("f2")
        if vision is not None
        else np.zeros(((len(frames) + 3) // 4, 3, 384), "f2")
    )
    return d


def split_screen(frame, side):
    """Central 60 percent of a side-by-side broadcast, for offline diagnostics."""
    if side not in ("left", "right"):
        raise ValueError("unknown screen side")
    height, width = frame.shape[:2]
    x = width // 2
    y = height // 5
    return frame[y : height - y, :x] if side == "left" else frame[y : height - y, x:]


def capture(src, seconds=12, hop=2, glr=None, *, side=None):
    import mediapipe as mp

    camera = isinstance(src, int)
    cap = cv2.VideoCapture(src if camera else str(src))
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la cámara o el video")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not camera and fps < RATE:
        cap.release()
        raise ValueError("Se requiere un video de al menos 16 fps")
    start = time.monotonic()
    n = 0
    target = 0
    last = 0
    kept = 0
    buffer = deque(maxlen=round(seconds * RATE) if seconds else None)
    try:
        with mp.solutions.holistic.Holistic(
            model_complexity=1,
            refine_face_landmarks=False,
            smooth_landmarks=True,
            enable_segmentation=False,
        ) as model:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                stamp = time.monotonic() - start if camera else n / fps
                n += 1
                if stamp + 1e-6 < target:
                    continue
                target = stamp + 1 / RATE if camera else target + 1 / RATE
                if side is not None:
                    frame = split_screen(frame, side)
                pose = tracked(frame, model)
                patch = patches(frame, {k: v[None] for k, v in pose.items()}, 0)
                item = (stamp, pose, frame.shape[1::-1], patch)
                if glr is not None:
                    sample = None
                    if kept % 2 == 0:
                        sample = glr.sample(frame, pose["face_xy"], pose["face_mask"])
                        if sample is None:
                            sample = (np.zeros((729, 3), "f"), np.zeros(3, "f"))
                    item += (sample,)
                kept += 1
                buffer.append(item)
                if seconds:
                    while len(buffer) > 1 and buffer[0][0] < stamp - seconds:
                        buffer.popleft()
                    if stamp - last >= hop:
                        yield list(buffer)
                        last = stamp
        if len(buffer) and (not seconds or buffer[-1][0] - last > 0.2):
            yield list(buffer)
    finally:
        cap.release()


def glr_sequence(window):
    if not window or any(
        (item[4] is None) != (i % 2 == 1) for i, item in enumerate(window)
    ):
        raise ValueError("invalid GLR clock")
    xy, box = zip(*(item[4] for item in window[::2]), strict=True)
    return np.stack(xy).astype("f2"), np.stack(box)


def prepare_folder(src, root, weights):
    vision = Vision(weights)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(src).glob("*.mp4")):
        dest = root / (sha(path.stem.encode())[:24] + ".npz")
        if dest.exists():
            continue
        frame_sets = list(capture(path, seconds=None))
        if len(frame_sets) != 1:
            raise ValueError("No frames")
        d = sequence(frame_sets[0], vision)
        np.savez_compressed(dest, **d, video_sha=sha(path.read_bytes()))
        print(dest.stem, len(d["pos"]), float(d["mask"][:, 17:59].mean()), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("weights")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--video", type=Path)
    g.add_argument("--camera", type=int)
    p.add_argument("--whole", action="store_true", help="one bounded video clip")
    p.add_argument("--seconds", type=float, default=12)
    p.add_argument("--hop", type=float, default=2)
    p.add_argument(
        "--experimental",
        action="store_true",
        help="permit display of unverified hypothesis",
    )
    p.add_argument(
        "--unit-peaks",
        action="store_true",
        help="inspect pose windows of emitted terms, requires experimental unit model",
    )
    p.add_argument(
        "--unit-cuts",
        action="store_true",
        help="add four erasures and rerun the visual encoder per clip",
    )
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--glr", type=Path, help="Local directory with GLR EDGE_XXS for V6 C"
    )
    a = p.parse_args()
    if a.camera is not None and a.whole:
        p.error("camera needs a finite buffer")
    if not 0 < a.hop <= a.seconds:
        p.error("invalid hop or window")
    version = json.loads((Path(a.model) / "model.json").read_bytes()).get("version")
    v6 = version == 6
    v7 = version == 7
    v8 = version == 8
    v9 = version == 9
    v10 = version == 10
    v11 = version == 11
    glr = None
    if v11:
        from .v11 import Translator as V11

        model = V11(a.model, a.device)
    elif v10:
        from .v10 import Translator as V10

        model = V10(a.model, a.device)
    elif v9:
        from .v9 import Translator as V9

        model = V9(a.model, a.device)
    elif v8:
        from .v8 import Translator as V8

        model = V8(a.model, a.device)
    elif v7:
        from .v7 import Translator as V7

        model = V7(a.model, a.device)
    elif v6:
        from .v6 import Translator
        from .v6_gnm import GLR

        model = Translator(a.model, a.device)
        if model.net.arm == "C":
            if not a.glr:
                p.error("V6 C requires --glr")
            glr = GLR(a.glr)
    else:
        model = Predictor(a.model, a.device)
    explain = a.unit_peaks or a.unit_cuts
    if explain and (
        v6
        or v7
        or v8
        or v9
        or v10
        or v11
        or not a.experimental
        or not model.units
        or not model.net.enabled
    ):
        p.error("unit diagnostics require --experimental and a trained local model")
    # V10 and V11 use geometry without external RGB weights.
    vision = None if v10 or v11 else Vision(a.weights, a.device)
    temp = None if v10 or v11 else Temporal(a.weights, a.device)
    if not a.experimental:
        print("Modo de diagnóstico. Subtítulos deshabilitados por falta de validación.")
    for window in capture(
        a.video if a.video else a.camera, None if a.whole else a.seconds, a.hop, glr=glr
    ):
        start = time.monotonic()
        if glr is not None and window[0][4] is None:
            window = window[1:]
            if not window:
                continue
        d = sequence(window, vision)
        support = float(d["mask"][:, 17:59].mean())
        dt = np.diff(d["times"])
        good = len(window) >= 12 and support >= 0.125 and np.quantile(dt, 0.9) < 0.2
        packed = pack(d, temp) if good else None
        extras = {}
        if v7 or v8 or v9 or v10 or v11:
            pred = model.infer(packed.astype("f2")) if good else None
        elif v6:
            raw = box = None
            if glr is not None:
                raw, box = glr_sequence(window)
                extras["glr_coverage"] = float((box[:, 2] > 0).mean())
                good = good and extras["glr_coverage"] > 0
            pred = model.infer(packed.astype("f2"), raw, box) if good else None
            if pred and a.experimental:
                extras["prob_neg_question"] = pred["prob"]
        else:
            pred = model.infer([packed])[0] if good else None
        if explain and pred is not None:
            from .unit_probe import probe

            extras["unit_diagnostics"] = probe(
                model, packed, d, temp, pred["text"], a.unit_cuts
            )
        print(
            json.dumps(
                dict(
                    start=window[0][0],
                    end=window[-1][0],
                    hands=support,
                    status="experimental" if good and a.experimental else "abstencion",
                    hypothesis=pred["text"] if a.experimental and pred else None,
                    compute_ms=round(1000 * (time.monotonic() - start)),
                    **extras,
                ),
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
