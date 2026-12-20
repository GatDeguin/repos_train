import argparse
import time
from pathlib import Path

import cv2
import lsat_pose_bridge
import numpy as np

from .corpus import catalog, key, sha
from .visual import Vision, extract


def one(root, r, vision):
    k = key(r)
    pose = root / "pose" / (k + ".pose")
    vid = root / "rgb" / (k + ".mp4")
    dest = root / "features" / (k + ".npz")
    rgb = vid.is_file()
    if dest.exists():
        with np.load(dest, allow_pickle=False) as f:
            if f["video_sha"].item() or not rgb:
                return
    raw = pose.read_bytes()
    d = lsat_pose_bridge.decode(raw)
    if len(d["xy"]) != int(r["n_frames"]) or abs(float(r["fps"]) - d["fps"]) > 0.01:
        raise ValueError("pose clock")
    vals = extract(d, vision, vid if rgb else None)
    with dest.with_suffix(".part").open("wb") as file:
        np.savez_compressed(
            file,
            **vals,
            pose_sha=sha(raw),
            video_sha=sha(vid.read_bytes()) if rgb else "",
        )
    dest.with_suffix(".part").replace(dest)
    return len(vals["pos"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--part", default="0/1")
    p.add_argument("--pose-only-ok", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    i, n = map(int, a.part.split("/"))
    rows = {
        key(r): r for r in catalog(a.csv).values() if r["split"] in ["train", "dev"]
    }
    model = Vision(a.weights, a.device)
    done = set()
    failed = set()
    while True:
        names = {x.stem for x in (a.root / "pose").glob("*.pose")}
        for k in sorted(names):
            rgb = (a.root / "rgb" / (k + ".mp4")).is_file()
            if (
                (not a.pose_only_ok and not rgb)
                or (k, rgb) in done
                or k not in rows
                or int(k, 16) % n != i
            ):
                continue
            start = time.time()
            try:
                count = one(a.root, rows[k], model)
                failed.discard(k)
                if count:
                    print(k, rgb, count, round(time.time() - start, 3), flush=True)
            except Exception as e:
                failed.add(k)
                print("ERROR", k, repr(e), flush=True)
            done.add((k, rgb))
        if not a.watch or (a.root / "end").exists():
            break
        time.sleep(2)
    if failed:
        raise RuntimeError(f"failed to encode {len(failed)} clips")


if __name__ == "__main__":
    main()
