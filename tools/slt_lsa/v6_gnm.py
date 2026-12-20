"""GNM Prediction GLR v4 EDGE_XXS. Native LiteRT, zero-padded face crops, no online calls at inference."""

import argparse
import json
import time
import urllib.request
from pathlib import Path

import cv2
import lsat_pose_bridge
import numpy as np

from .corpus import catalog, key
from .transfer import digest
from .visual import indices

GLR_URL = "https://huggingface.co/google/glr-v4/resolve/e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a/v4_0/tflite/glr_head_small/"
HASHES = {
    "model.tflite": "3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174",
    "metadata.json": "6e3426d4e9d84eeef0fc6fd29b00ed01ce7ea57d7da85e729a00c16bf41102b2",
}


def install(path):
    path.mkdir(parents=True, exist_ok=True)
    for f, h in HASHES.items():
        dst = path / f
        if not dst.exists():
            temp = dst.with_suffix(".part")
            with urllib.request.urlopen(GLR_URL + f, timeout=120) as u:
                temp.write_bytes(u.read(40000000))
            if digest(temp) != h:
                raise ValueError("unexpected download")
            temp.replace(dst)
        if digest(dst) != h:
            raise ValueError("changed GLR file")


class GLR:
    def __init__(self, path):
        for f, h in HASHES.items():
            if digest(path / f) != h:
                raise ValueError("incorrect GNM weights or metadata")
        from ai_edge_litert.interpreter import Interpreter

        self.net = Interpreter(model_path=str(path / "model.tflite"), num_threads=1)
        self.net.allocate_tensors()
        self.run = self.net.get_signature_runner("serving_default")

    def sample(self, frame, xy, mask):
        # Use only the bounding square of the original face points, never the caption.
        h, w = frame.shape[:2]
        pts = xy[mask] * [w, h]
        if len(pts) < 30 or not np.isfinite(pts).all():
            return None
        lo, hi = pts.min(0), pts.max(0)
        side = (hi - lo).max() * 1.2
        if side < 20 or side > max(h, w) * 1.2:
            return None
        x, y = (lo + hi - side) / 2
        s = side / 448
        crop = cv2.warpAffine(
            frame,
            np.float32([[s, 0, x], [0, s, y]]),
            (448, 448),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        )
        output = self.run(image=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)[None])
        points = output["landmarks_pixel"][0]
        sigma = np.sqrt(np.maximum(output["landmarks_variances"][0], 0))
        z = np.concatenate([points, sigma], 1)
        if z.shape != (729, 3) or not np.isfinite(z).all():
            raise ValueError("bad GLR output")
        return z, np.float32([x, y, side])


def extract(d, video, glr):
    ix = indices(len(d["xy"]), d["fps"])[::2]
    raw = np.zeros((len(ix), 729, 3), "f")
    box = np.zeros((len(ix), 3), "f")
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if (
            not cap.isOpened()
            or abs(cap.get(cv2.CAP_PROP_FPS) - d["fps"]) > 0.08
            or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(d["xy"])
        ):
            raise ValueError("video clock mismatch")
        last = -1
        for j, i in enumerate(ix):
            for _ in range(i - last):
                if not cap.grab():
                    raise EOFError("missing GLR frame")
            good, frame = cap.retrieve()
            if not good:
                raise EOFError("unreadable GLR frame")
            result = glr.sample(frame, d["face_xy"][i], d["face_mask"][i])
            if result is not None:
                raw[j], box[j] = result
            last = i
    finally:
        cap.release()
    return {"raw": raw.astype("f2"), "box": box, "frames": ix}


def prepare(root, weights, rows, jobs, wait):
    import concurrent.futures as cf
    import threading

    state = threading.local()
    cv2.setNumThreads(1)
    store = root / "glr"
    store.mkdir(exist_ok=True)
    start = time.monotonic()

    def process(r):
        k = key(r)
        out = store / (k + ".npz")
        if out.exists():
            return
        if not hasattr(state, "tracker"):
            state.tracker = GLR(weights)
        pose = root / "pose" / (k + ".pose")
        video = root / "rgb" / (k + ".mp4")
        deadline = time.monotonic() + wait
        while not (pose.exists() and video.exists()) and time.monotonic() < deadline:
            time.sleep(1)
        d = lsat_pose_bridge.decode(pose.read_bytes())
        if abs(d["fps"] - float(r["fps"])) > 0.01 or len(d["xy"]) != int(r["n_frames"]):
            raise ValueError("pose clock mismatch")
        data = extract(d, video, state.tracker)
        tmp = out.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez(
                f,
                **data,
                video=digest(video),
                pose=digest(pose),
                model=HASHES["model.tflite"],
            )
        tmp.replace(out)
        return k, len(data["box"]), int((data["box"][:, 2] > 0).sum())

    failures = 0
    with cf.ThreadPoolExecutor(jobs) as pool:
        for j, f in enumerate(cf.as_completed([pool.submit(process, r) for r in rows])):
            try:
                v = f.result()
                if v:
                    print(j + 1, round(time.monotonic() - start, 2), *v, flush=True)
            except (ValueError, RuntimeError, OSError, EOFError, cv2.error) as e:
                print("failure", repr(e), flush=True)
                failures += 1
    if failures:
        raise RuntimeError(f"{failures} failed clips")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("root", type=Path)
    p.add_argument("glr", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--wait", type=int, default=0)
    a = p.parse_args()
    install(a.glr)
    rows = catalog(a.csv)
    plan = json.loads((a.root / "plan.json").read_bytes())
    prepare(
        a.root, a.glr, [rows[k] for seq in plan.values() for k in seq], a.jobs, a.wait
    )


if __name__ == "__main__":
    main()
