"""Run the shipped LSA64 offline-video entry point on both public GIFs; score stable and candidate."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent


def extract_timed(path, camera):
    from PIL import Image, ImageSequence
    from tasks_extractor import Extractor

    times, coords, masks = [], [], []
    max_delay_ms = 0
    clock_ms = 0
    next_tick = 0
    models = Path(camera.__file__).resolve().parent / "models"
    with Image.open(path) as gif, Extractor(models) as extractor:
        for image in ImageSequence.Iterator(gif):
            duration_ms = image.info.get("duration", 0)
            if duration_ms <= 0:
                raise ValueError("GIF frame with missing or zero duration")
            max_delay_ms = max(max_delay_ms, duration_ms)
            if 15 * clock_ms >= 1000 * next_tick:
                bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
                x, mask, _, _ = extractor.process(bgr, clock_ms)
                coords.append(x)
                masks.append(mask)
                times.append(clock_ms)
                next_tick = (15 * clock_ms) // 1000 + 1
            clock_ms += duration_ms
    if len(times) != len(set(times)) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Duplicated or out-of-order source timestamps")
    # These two high-rate originals should cover every 15 Hz tick while a new frame exists.
    for i, timestamp_ms in enumerate(times):
        if not 0 <= 15*timestamp_ms - 1000*i <= 15*max_delay_ms:
            raise ValueError("Missing tick or timing error exceeds a source frame")
    if len(times) < 12:
        return None, times
    return (np.stack(coords), np.stack(masks)), times


def run(media, archives, scratch, report, timed):
    sys.path.insert(0, str((archives / "LSA64_V6_2").resolve()))
    import camera
    import cv2
    cv2.setNumThreads(1)
    sources = json.loads((HERE / "extraccion_horas.json").read_text())
    scratch.mkdir(exist_ok=True, parents=True)
    def observations(_, frames):
        if len(frames) >= 12:
            return camera.extract(frames)
        return None
    camera.predict_frames = observations
    rows, inputs = [], {}
    for number, label in [(2, "dos horas"), (3, "tres horas")]:
        name = f"horas_{number}"
        path = media / (name+".gif")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != sources[name]["sha256"]:
            raise ValueError(name)
        cap = cv2.VideoCapture(str(path))
        nominal_fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        start = time.monotonic()
        if timed:
            result, times = extract_timed(path, camera)
        else:
            result, times = camera.video(None, path), []
        count = 0
        if result is not None:
            x, mask = result
            np.savez_compressed(scratch / (name+".npz"), xy=x, mask=mask)
            count = len(x)
        inputs[name] = dict(sha256=digest, opencv_nominal_fps=nominal_fps, input_frames=count,
                            seconds=time.monotonic()-start, gif_duration=sources[name]["seconds"])
        if timed:
            inputs[name]["source_timestamps_ms"] = times
            inputs[name]["max_sampling_delay_ms"] = max((15*t-1000*i)/15 for i,t in enumerate(times))
        rows.append(dict(id=name,label=label,split="development"))
    manifest = scratch/"entradas.json"
    manifest.write_text(json.dumps(rows,ensure_ascii=False)+"\n")
    subprocess.run([sys.executable,str(HERE.parent/"contrastes"/"v62_score.py"),str(archives),str(manifest),
                    str(scratch),str(report),"horas"],check=True)
    scored = json.loads(report.read_text())
    scored["input_receipts"] = inputs
    if timed:
        scored["interface"] = "Standalone replay of source GIF presentation times on a 15 Hz grid; archived V6.2 Extractor.process on original BGR and original milliseconds. Frozen rankings checked against stable.predict."

    report.write_text(json.dumps(scored, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("media","archives","scratch","report"):
        p.add_argument(k,type=Path)
    p.add_argument("--tiempos-gif",action="store_true")
    a = p.parse_args()
    run(a.media,a.archives,a.scratch,a.report,a.tiempos_gif)
