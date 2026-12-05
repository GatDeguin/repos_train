"""Audit visibility on a real local video. Public output contains aggregates only.

Timestamps use a 4 Hz grid relative to the first decoded video timestamp.
The optional callback receives ephemeral OCR observations from the lower band.
The OCR engine only observes pixels. It does not transcribe speech.
"""
import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

VISUAL_HZ = 4
OCR_EVERY = 4
BOTTOM_FRACTION = 0.32
WORD_CONFIDENCE = 60.0
MAX_WIDTH = 1280
COUNT_KEYS = ("pose", "face", "left_hand", "right_hand", "any_hand", "both_hands",
              "face_pose_any_hand")


def probe(video):
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,duration,start_time,avg_frame_rate:format=duration,start_time",
        "-of", "json", str(video),
    ], check=True, capture_output=True)
    metadata = json.loads(result.stdout)
    if not metadata.get("streams"):
        raise ValueError("No hay pista de video")
    return metadata


def program_version(program):
    answer = subprocess.run([program, "--version" if program == "tesseract" else "-version"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return answer.stdout.decode(errors="replace").splitlines()[0]


def spanish_ocr_available():
    if not shutil.which("tesseract"):
        return False
    result = subprocess.run(["tesseract", "--list-langs"], check=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return "spa" in result.stdout.decode(errors="replace").splitlines()


def read_ocr(rgb):
    """Read only the lower band. Discard tokens below threshold or without text."""
    import cv2
    crop = rgb[round(rgb.shape[0] * (1 - BOTTOM_FRACTION)):]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    rows, cols = gray.shape
    payload = f"P5\n{cols} {rows}\n255\n".encode() + gray.tobytes()
    result = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", "spa", "--psm", "11", "tsv"],
        input=payload, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"}, check=True, timeout=30,
    )
    valid = []
    for row in csv.DictReader(io.StringIO(result.stdout.decode("utf-8", errors="replace")),
                              delimiter="\t", quoting=csv.QUOTE_NONE):
        if row.get("level") != "5" or not row.get("conf") or not row.get("text"):
            continue
        token = row["text"].strip()
        confidence = float(row["conf"])
        if confidence >= WORD_CONFIDENCE and any(char.isalnum() for char in token):
            valid.append((token, confidence))
    text = " ".join(token for token, _ in valid)
    confidence = statistics.fmean(c for _, c in valid) if valid else None
    return text, confidence, len(valid)


def new_counts():
    return Counter({key: 0 for key in ("samples", *COUNT_KEYS, "ocr_attempted",
                                      "ocr_with_text", "ocr_errors", "ocr_words")})


def percentile(values, fraction):
    data = sorted(values)
    if not data:
        return None
    rank = (len(data) - 1) * fraction
    left = math.floor(rank)
    right = math.ceil(rank)
    return data[left] + (rank - left) * (data[right] - data[left])


def latency(values):
    return {"n": len(values), "p50_ms": percentile(values, 0.50),
            "p95_ms": percentile(values, 0.95), "max_ms": max(values, default=None)}


def media_sha256(video):
    digest = hashlib.sha256()
    with video.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def rgb_pipe(video, width, height):
    # ffmpeg applies display rotation, then fits the actual display into the target
    # box without distortion. The probe dimensions define the box aspect ratio.
    filters = (f"setpts=PTS-STARTPTS,fps={VISUAL_HZ}:start_time=0:round=near,"
               f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
               f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2")
    process = subprocess.Popen([
        "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(video),
        "-map", "0:v:0", "-an", "-sn", "-vf", filters, "-threads", "1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ], stdout=subprocess.PIPE)
    try:
        yield process.stdout
        if process.wait() != 0:
            raise RuntimeError("Falló la decodificación de video")
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.kill()
            process.wait()


def analyze(video, on_ocr=None):
    """Return aggregates. on_ocr(dict) is optional and receives per-sample text."""
    import cv2
    import mediapipe as mp
    import numpy as np
    video = Path(video).resolve(strict=True)
    info = probe(video)
    stream = info["streams"][0]
    source_width, source_height = stream["width"], stream["height"]
    scale = min(1, MAX_WIDTH / max(source_width, source_height))
    width, height = max(2, round(source_width * scale)), max(2, round(source_height * scale))
    ocr_available = spanish_ocr_available()
    if on_ocr is not None and not ocr_available:
        raise RuntimeError("El paquete spa de Tesseract es necesario para el registro OCR privado")
    holistic_options = dict(static_image_mode=False, model_complexity=1,
                            smooth_landmarks=True, enable_segmentation=False,
                            refine_face_landmarks=False, min_detection_confidence=0.5,
                            min_tracking_confidence=0.5)
    counts = new_counts()
    windows = {}
    visual_times, ocr_times = [], []
    start = time.perf_counter()
    with mp.solutions.holistic.Holistic(**holistic_options) as holistic, rgb_pipe(video, width, height) as pipe:
        while True:
            frame = pipe.read(width * height * 3)
            if not frame:
                break
            if len(frame) != width * height * 3:
                raise RuntimeError("El decodificador entregó un cuadro incompleto")
            index = counts["samples"]
            t_seconds = index / VISUAL_HZ
            window_id = int(t_seconds // 30)
            if window_id not in windows:
                windows[window_id] = new_counts()
            rgb = np.frombuffer(frame, np.uint8).reshape(height, width, 3)
            tic = time.perf_counter()
            geom = holistic.process(rgb)
            visual_times.append(1000 * (time.perf_counter() - tic))
            pose, face = geom.pose_landmarks is not None, geom.face_landmarks is not None
            left, right = geom.left_hand_landmarks is not None, geom.right_hand_landmarks is not None
            sample = dict(samples=1, pose=pose, face=face, left_hand=left, right_hand=right,
                          any_hand=left or right, both_hands=left and right,
                          face_pose_any_hand=face and pose and (left or right))
            if ocr_available and index % OCR_EVERY == 0:
                tic = time.perf_counter()
                sample["ocr_attempted"] = 1
                try:
                    text, confidence, words = read_ocr(rgb)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    sample["ocr_errors"] = 1
                else:
                    sample.update(ocr_words=words, ocr_with_text=bool(words))
                    if on_ocr is not None:
                        on_ocr({"t_seconds": t_seconds, "text": text, "mean_confidence": confidence})
                ocr_times.append(1000 * (time.perf_counter() - tic))
            counts.update(sample)
            windows[window_id].update(sample)
    elapsed = time.perf_counter() - start
    if not counts["samples"]:
        raise RuntimeError("No se decodificó ningún cuadro en la grilla")
    return {
        "sha256_video": media_sha256(video), "stream_metadata": info,
        "versions": {"mediapipe": mp.__version__, "numpy": np.__version__, "opencv": cv2.__version__,
                     "ffmpeg": program_version("ffmpeg"),
                     "tesseract": program_version("tesseract") if ocr_available else None},
        "config": {"grid_hz": VISUAL_HZ, "grid_origin": "first video presentation timestamp",
                   "grid_sampling": "ffmpeg fps, nearest rounding; may repeat frames at gaps",
                   "width": width, "height": height, "holistic": holistic_options,
                   "lower_band_fraction": BOTTOM_FRACTION, "ocr_hz_if_available": VISUAL_HZ / OCR_EVERY,
                   "ocr_language_available": "spa" if ocr_available else None, "ocr_psm": 11,
                   "min_word_confidence": WORD_CONFIDENCE, "aggregate_window_seconds": 30},
        "totals": dict(counts),
        "windows": [{"start_seconds": 30 * i, **dict(value)} for i, value in windows.items()],
        "wall_seconds_including_decode_landmarks_ocr": elapsed,
        "landmark_inference_latency": latency(visual_times), "ocr_latency": latency(ocr_times),
    }


@contextmanager
def private_sink(path):
    base = os.getenv("RUNNER_TEMP")
    path = Path(path).resolve()
    if not base or not path.is_relative_to(Path(base).resolve()):
        raise ValueError("El OCR privado sólo puede guardarse dentro de RUNNER_TEMP")
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            yield lambda sample: handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Video local auténtico")
    parser.add_argument("--output", type=Path, required=True, help="Informe público agregado")
    parser.add_argument("--ocr-temp-jsonl", type=Path, help="Archivo privado temporal exclusivo de RUNNER_TEMP")
    args = parser.parse_args()
    if args.ocr_temp_jsonl is not None and args.output.resolve() == args.ocr_temp_jsonl.resolve():
        parser.error("Los dos destinos deben ser distintos")
    if args.video.resolve() == args.output.resolve():
        parser.error("El informe debe tener un destino distinto del video")
    with private_sink(args.ocr_temp_jsonl) if args.ocr_temp_jsonl else nullcontext(None) as callback:
        result = analyze(args.video, on_ocr=callback)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
