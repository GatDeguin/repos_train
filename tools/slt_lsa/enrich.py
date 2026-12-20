"""Acquire real RGB for a fixed subset, preserve aligned features and source digests."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import lsat_pose_bridge
import numpy as np

from .corpus import catalog, hub, key
from .encode import pack, read
from .expand import selection
from .transfer import Temporal, digest
from .visual import Vision, extract


def prepare(root, weights, rows, jobs=4):
    cv2.setNumThreads(1)
    enc = Temporal(weights)
    vision = Vision(weights)
    base = root / "rgb"
    for sub in ("features", "packed"):
        (base / sub).mkdir(exist_ok=True, parents=True)
    pending = [r for r in rows if not (base / "packed" / (key(r) + ".npz")).exists()]
    with TemporaryDirectory() as tmp:

        def download(r):
            for field in ("pose", "video"):
                data = hub.get(r[field + "_url"])
                hub.check_data(r, field, data)
                (
                    Path(tmp) / (key(r) + (".pose" if field == "pose" else ".mp4"))
                ).write_bytes(data)

        with ThreadPoolExecutor(jobs) as workers:
            queue = {}
            for i, r in enumerate(pending):
                for j in range(i, min(len(pending), i + jobs)):
                    if j not in queue:
                        queue[j] = workers.submit(download, pending[j])
                queue.pop(i).result()
                k = key(r)
                raw = Path(tmp) / (k + ".pose")
                mp4 = Path(tmp) / (k + ".mp4")
                dest = base / "features" / (k + ".npz")
                ph = digest(raw)
                contrast = root / r["split"] / dest.name
                if contrast.exists() and read(contrast)["pose_sha"].item() != ph:
                    raise ValueError("pose mismatch")
                pose = lsat_pose_bridge.decode(raw.read_bytes())
                if (
                    len(pose["xy"]) != int(r["n_frames"])
                    or abs(pose["fps"] - float(r["fps"])) > 0.01
                ):
                    raise ValueError("clock mismatch")
                d = extract(pose, vision, mp4)
                np.savez_compressed(dest, **d, pose_sha=ph, video_sha=digest(mp4))
                data = pack(d, enc)
                out = base / "packed" / dest.name
                with out.with_suffix(".part").open("wb") as f:
                    np.savez(f, x=data.astype("f2"), source=digest(dest))
                out.with_suffix(".part").replace(out)
                raw.unlink()
                mp4.unlink()
                print(r["split"], i + 1, k, flush=True)


def main():
    p = argparse.ArgumentParser()
    for arg in ["csv", "training", "root", "weights"]:
        p.add_argument(arg, type=Path)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--train-count", type=int, default=0)
    args = p.parse_args()
    sets = selection(catalog(args.csv), json.loads(args.training.read_bytes()), 1536)
    prepare(
        args.root,
        args.weights,
        sets["test"] + sets["train"][: args.train_count],
        args.jobs,
    )


if __name__ == "__main__":
    main()
