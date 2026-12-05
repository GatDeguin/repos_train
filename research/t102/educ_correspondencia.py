"""OCR y narración española del MP4 de desarrollo Educ.ar 154655. Sin métricas de traducción LSA.

faster-whisper==1.2.1; los dos subcomandos permiten compartir una sola pasada de OCR/ASR.
El resultado público contiene únicamente agregados de la comparación entre modalidades.
"""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import time

try:
    from pipeline import compare
except ImportError:
    from t102_pipeline import compare

VIDEO_SHA256 = "ca32d4d374b581e2c6d86ef74d8be965bf89375d707e39c84890b8978b4dc171"
REPOSITORY = "Systran/faster-whisper-tiny"
REVISION = "d90ca5fe260221311c53c58e660288d3deb8d356"
WEIGHTS = "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1"
GIT_BLOBS = {"config.json": "3baa18e2b321a2f489614607852a729fcd516480",
             "vocabulary.txt": "c9074644d9d1205686f16d411564729461324b75",
             "tokenizer.json": "7818adb6de9fa3064d3ff81226fdd675be1f6344"}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def transcribe(video, model_folder, private_words):
    from faster_whisper import WhisperModel
    import numpy as np
    assert digest(video) == VIDEO_SHA256
    assert digest(model_folder / "model.bin") == WEIGHTS
    for name, expected in GIT_BLOBS.items():
        raw = (model_folder / name).read_bytes()
        assert hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == expected
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                            "stream=codec_type,codec_name,start_time,duration", "-of", "json", str(video)],
                           check=True, capture_output=True)
    streams = json.loads(probe.stdout)["streams"]
    assert sum(s["codec_type"] == "audio" for s in streams) == 1
    assert sum(s["codec_type"] == "video" for s in streams) == 1
    source = {s["codec_type"]: s for s in streams}
    assert source["audio"]["start_time"] == source["video"]["start_time"] == "0.000000"
    assert source["audio"]["duration"] == source["video"]["duration"]
    t0 = time.perf_counter()
    model = WhisperModel(str(model_folder), device="cpu", compute_type="int8", cpu_threads=2,
                         local_files_only=True)
    decoded = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(video), "-map", "0:a:0",
                              "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], check=True, capture_output=True)
    waveform = np.frombuffer(decoded.stdout, dtype="<f4")
    segments, info = model.transcribe(waveform, language="es", beam_size=1, word_timestamps=True,
                                      condition_on_previous_text=False, vad_filter=False)
    n_segments = 0
    words = []
    for seg in segments:
        n_segments += 1
        for w in seg.words or []:
            words.append({"start": w.start, "end": w.end, "text": w.word})
    duration = float(source["video"]["duration"])
    assert all(0 <= w["start"] <= w["end"] and (w["start"]+w["end"])/2 < duration for w in words)
    assert all(x["start"] <= y["start"] for x,y in zip(words,words[1:]))
    fd = os.open(private_words, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as dst:
        json.dump(words, dst, ensure_ascii=False)
    return {"resource": "Educ.ar 154655, Juanito y la luna en LSA", "media_sha256": VIDEO_SHA256,
            "streams": source, "applied_stretch": 1, "offset_seconds": 0, "asr_info_duration": info.duration,
            "model": REPOSITORY, "revision": REVISION, "weights_sha256": WEIGHTS, "word_time": "midpoints",
            "language": "es", "beam_size": 1, "word_timestamps": True, "condition_on_previous_text": False,
            "vad_filter": False, "device": "cpu", "threads": 2, "compute_type": "int8",
            "timed_words": len(words), "segments": n_segments,
            "seconds_model_load_and_speech_recognition": time.perf_counter()-t0,
            "asr_process_peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "versions": {name:metadata.version(name) for name in ("faster-whisper", "ctranslate2", "av")}}


def correspondence(summary, words_file, ocr_file):
    audit = json.loads(summary.read_text())
    assert audit["media_sha256"] == VIDEO_SHA256
    duration = float(audit["streams"]["video"]["duration"])
    rows = json.loads(words_file.read_text())
    assert len(rows) == audit["timed_words"]
    words = [((r["start"] + r["end"])/2, r["text"]) for r in rows]
    events = [json.loads(line) for line in ocr_file.read_text().splitlines()]
    assert all(0 <= r["t_seconds"] < duration for r in events)
    assert all(a["t_seconds"] < b["t_seconds"] for a, b in zip(events, events[1:]))
    compared = compare(events, words, duration, duration)
    if compared["scored"]:
        controls = compared["circular_shifts"]
        observed = compared["observed"]
        better_or_tied = sum(x >= observed for x in controls)
        compared["circular_controls"] = len(controls)
        compared["rank_fraction_with_ties_including_unshifted"] = (1 + better_or_tied) / (1 + len(controls))
        compared["circular_best"] = max(controls)
    return {"development_recordings": 1, "scope": "content-word agreement of Spanish visible text and Spanish narration",
            "source_and_asr": audit, "ocr_samples": len(events),
            "ocr_samples_nonempty": sum(bool(e["text"].strip()) for e in events),
            "correspondence": compared, "window_seconds": 8, "shared_clock": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    trans = sub.add_parser("transcribe")
    trans.add_argument("video", type=Path)
    trans.add_argument("model_folder", type=Path)
    trans.add_argument("private_words", type=Path)
    trans.add_argument("summary", type=Path)
    assess = sub.add_parser("compare")
    assess.add_argument("summary", type=Path)
    assess.add_argument("private_words", type=Path)
    assess.add_argument("private_ocr_jsonl", type=Path)
    assess.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.cmd == "transcribe":
        data = transcribe(args.video, args.model_folder, args.private_words)
        target = args.summary
    else:
        data = correspondence(args.summary, args.private_words, args.private_ocr_jsonl)
        target = args.output
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
