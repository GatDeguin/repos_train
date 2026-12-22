"""Offline CN research inference. One presegmented MP4, two readings, no lookup by clip ID."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
from safetensors.numpy import load

from .transfer import digest
from .v14_single import certified, permits, scan_video, statistics
from .v26_model import Kernel
from .v27_model import Metric, best, curves, score

CONFIG = "82d26e154ab0763e6d79b957b8f3f4531b1f3a4e8bd4957c24ba0ac3368b932d"
RECORDS = "6e9f4384aa74de356f308445708d009d7f54535507a2d2fe723ef2a31d425e7b"
DOMAIN = "CN · fórmulas de bienvenida y presentación personal. Sólo investigación."


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned(path, pin):
    raw = path.read_bytes()
    require(sha(raw) == pin, "Huella de metadatos inválida.")
    return json.loads(raw)


class Reader:
    """Rehydrate trained matrices without fitting or accessing the training/evaluation sets."""

    def __init__(self, weights, config):
        meta = pinned(config, CONFIG)
        raw = weights.read_bytes()
        require(sha(raw) == meta["sha256"], "Pesos incompatibles con el modelo CN.")
        self.restore(raw, meta)

    def restore(self, raw, meta):
        a = load(raw)
        kernel = Kernel.__new__(Kernel)
        kernel.ref = [a["block" + str(j)] for j in range(len(a["width"]))]
        kernel.width = a["width"]
        kernel.weights = a["weights"]
        metric = Metric.__new__(Metric)
        metric.kind = "align"
        metric.base = kernel
        metric.ref = [curves(x) for x in a["centers"]]
        metric.scale = a["scale"]
        metric.weight = a["weight"]
        self.metric = metric
        self.gate = a["gate"]
        self.pos = a["positive"]
        self.weights = a["words"]
        self.vocab = meta["vocabulary"]
        self.cut = meta["cut"]

    def read(self, x):
        similarities = self.metric.row(x)
        gate = float((np.r_[similarities, 1.0] @ self.gate)[0])
        require(np.isfinite(gate), "Puntaje de pertinencia inválido.")
        line = ""
        if gate >= self.cut:
            logits = np.r_[similarities[self.pos], 1.0] @ self.weights
            columns = score(logits, self.vocab)
            words = []
            for col in columns[1:]:
                item = best(col)
                if not item:
                    break
                words.append(item)
            line = " ".join(words)
        return line, gate


def compact(x, expected):
    require(
        expected >= 32
        and x.dtype == np.float16
        and x.shape == (expected, 505)
        and np.isfinite(x).all()
        and not x[:, 202:404].any()
        and np.isin(x[:, 404:], [0, 1]).all(),
        "Matriz de seguimiento inválida.",
    )
    require(
        x[:, 463:].any(1).mean() >= 0.8
        and x[:, 411:413].all(1).mean() >= 0.8
        and x[:, 421:463].any(1).mean() >= 0.25,
        "Cobertura insuficiente de cara, hombros o manos.",
    )
    return x[np.rint(np.linspace(0, expected - 1, 32)).astype(int)].copy()


def decision(reader, fixed, native):
    a, x = reader.read(fixed)
    b, y = reader.read(native)
    ok = bool(a and a == b)
    return {
        "domain": DOMAIN,
        "release": False,
        "subtitle": None,
        "status": "coincidencia" if ok else ("desacuerdo" if a != b else "abstención"),
        "hypothesis": a if ok else None,
        "fixed_gate": x,
        "native_gate": y,
        "cut": reader.cut,
    }


def certify(scan, record):
    require(
        scan["n"] >= 32
        and scan["ok"] is True
        and permits(statistics(scan["faces"], scan["delta"])),
        "El video no pasa el control V14 de una persona visible y continuidad.",
    )
    if record is not None:
        require(
            scan["video"] == record["scan"]["video"]
            and certified(
                scan, record["review"], record["amount"], record["n"], record["fps"]
            ),
            "La ficha de revisión y la toma no coinciden.",
        )


def match(records, field, value):
    hits = [
        r
        for r in records
        if (r["tracks"]["fixed"] if field == "fixed" else r["scan"]["video"]) == value
    ]
    require(len(hits) == 1, "El archivo no corresponde a una ficha verificada.")
    return hits[0]


def archived(fixed, native, records):
    a = fixed.read_bytes()
    b = native.read_bytes()
    record = match(records, "fixed", sha(a))
    require(
        sha(b) == record["tracks"]["native"],
        "Las dos extracciones deben ser de la misma toma.",
    )
    certify(record["scan"], record)

    def array(raw, n):
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            return compact(z["x"], n)

    return array(a, 32), array(b, record["n"])


def track(file, scan, mode, left=0.17):
    import cv2
    import mediapipe as mp

    from .camera import sequence, tracked
    from .encode import pack

    n = scan["n"]
    keep = (
        set(np.rint(np.linspace(0, n - 1, 32)).astype(int))
        if mode == "fixed"
        else set(range(n))
    )
    cap = cv2.VideoCapture(str(file), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    try:
        require(
            cap.isOpened()
            and abs(fps - scan["fps"]) < 0.01
            and round(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == n,
            "Video inconsistente.",
        )
        with mp.solutions.holistic.Holistic(
            model_complexity=1,
            smooth_landmarks=True,
            refine_face_landmarks=False,
            enable_segmentation=False,
        ) as det:
            for j in range(n):
                ok, im = cap.read()
                require(ok, "Lectura incompleta.")
                if j not in keep:
                    continue
                h, w = im.shape[:2]
                im = im[: round(0.775 * h), round(left * w) : round((1 - left) * w)]
                im = cv2.resize(
                    im,
                    (512, round(im.shape[0] * 512 / im.shape[1])),
                    interpolation=cv2.INTER_AREA,
                )
                frames.append((j / fps, tracked(im, det), im.shape[1::-1], None))
    finally:
        cap.release()
    x = pack(sequence(frames, None), None).astype("f2")[:, :505].copy()
    x[:, 202:404] = 0
    return compact(x, len(keep))


def video(file, records, single, left=0.17):
    require(
        file.is_file() and file.suffix.lower() == ".mp4",
        "Se requiere un archivo MP4 local.",
    )
    require(
        records is not None or single,
        "Se requiere una toma revisada de un solo señante.",
    )
    os.environ.setdefault("GLOG_minloglevel", "3")
    import cv2
    import mediapipe as mp

    cv2.setNumThreads(1)
    stamp = digest(file)
    record = match(records, "video", stamp) if records is not None else None
    with mp.solutions.face_detection.FaceDetection(
        model_selection=1, min_detection_confidence=0.48
    ) as detector:
        scan, _ = scan_video(file, detector)
    require(scan["video"] == stamp, "El archivo cambió durante la lectura.")
    certify(scan, record)
    fixed, native = (track(file, scan, name, left) for name in ("fixed", "native"))
    require(digest(file) == stamp, "El archivo cambió durante la extracción.")
    return fixed, native


def main():
    p = argparse.ArgumentParser(description=DOMAIN)
    p.add_argument(
        "clips",
        type=Path,
        nargs="+",
        help="Clips MP4 presegmentados. Una sola persona visible en cada toma.",
    )
    p.add_argument("--weights", type=Path, default=Path("r27/42/align.safetensors"))
    p.add_argument("--config", type=Path, default=Path("study27/demo_model.json"))
    claim = p.add_mutually_exclusive_group(required=True)
    claim.add_argument(
        "--review", type=Path, help="Ficha privada del proyecto para clips verificados."
    )
    claim.add_argument(
        "--single-signer",
        action="store_true",
        help="La fuente ya fue revisada y contiene sólo una persona señando durante toda la toma. Se vuelve a aplicar V14.",
    )
    p.add_argument(
        "--native",
        type=Path,
        help="Sólo para una pareja de archivos NPZ verificada, en vez de un MP4.",
    )
    a = p.parse_args()
    if a.native and (len(a.clips) != 1 or not a.review):
        p.error("Una pareja NPZ requiere --review y un solo archivo directo.")
    try:
        reader = Reader(a.weights, a.config)
        records = pinned(a.review, RECORDS) if a.review else None
        for file in a.clips:
            x = (
                archived(file, a.native, records)
                if a.native
                else video(file, records, a.single_signer)
            )
            out = decision(reader, *x)
            print(
                json.dumps(out, ensure_ascii=False, allow_nan=False, sort_keys=True),
                flush=True,
            )
    except (OSError, ValueError, RuntimeError, ImportError) as e:
        p.exit(2, f"Sin hipótesis. {e}\n")


if __name__ == "__main__":
    main()
