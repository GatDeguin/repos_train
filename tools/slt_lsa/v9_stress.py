"""Re-encode six fixed training examples under input-level interventions.

All crops are made from decoded source frames. The four overlay variants share
the exact same pose observations and sample clock. Geometry is recalculated
on each changed temporal order before encoding. No transcript is passed to
either encoder. No raw image buffers are persisted.
"""

import argparse
import json
from pathlib import Path

import cv2
import lsat_pose_bridge
import numpy as np
import torch

from .corpus import key, save, sha
from .encode import pack, read
from .transfer import HASH, Temporal, digest
from .v9_fetch import REV, plan
from .visual import Vision, encode_chunks, geometry, indices, patches

SUBSET = (
    "09052021_85",
    "09052021_86",
    "10012021_178",
    "10012021_181",
    "10012021_186",
    "10012021_208",
)
REGIONS = {"no_graphics": (0.0, 0.0, 0.45, 0.64), "no_clock": (0.82, 0.0, 1.0, 0.20)}
MASKED = (*REGIONS, "no_overlays")
MODES = ("real", *MASKED, "no_rgb", "trim", "reverse")
EDGE = 0.4


def orders(count, fps):
    ix = indices(count, fps)
    trimmed = ix[(ix / fps >= EDGE) & ((count - ix) / fps > EDGE)]
    if len(trimmed) < 4:
        raise ValueError("too short after edge removal")
    # For reversed 16 Hz samples the RGB sampler starts at the other end.
    # When (len(ix)-1) is not divisible by four, the 4 Hz crop phase changes.
    return {"real": ix, "trim": trimmed, "reverse": ix[::-1].copy()}


def source_views(video, d, clocks):
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        if (
            not capture.isOpened()
            or abs(capture.get(cv2.CAP_PROP_FPS) - d["fps"]) > 0.08
            or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != len(d["xy"])
        ):
            raise ValueError("source clocks disagree")
        available = {k: set(t[::4].tolist()) for k, t in clocks.items()}
        views = {k: {} for k in (*clocks, *MASKED)}
        hits = {k: {"hand_points": 0, "face_points": 0} for k in MASKED}
        last = -1
        for j in sorted(set.union(*available.values())):
            for _ in range(j - last):
                if not capture.grab():
                    raise EOFError("missing frame")
            last = j
            ok, frame = capture.retrieve()
            if not ok:
                raise EOFError("decode failed")
            original = patches(frame, d, j)
            for k, q in available.items():
                if j in q:
                    views[k][j] = original
            if j not in available["real"]:
                continue
            h, w = frame.shape[:2]
            for m in MASKED:
                src = frame.copy()
                for region in REGIONS.values() if m == "no_overlays" else [REGIONS[m]]:
                    a, b, c, e = np.rint(np.array(region) * [w, h, w, h]).astype(int)
                    src[b:e, a:c] = 0
                    for name, xy, seen in (
                        ("hand_points", d["xy"][j, 33:75], d["mask"][j, 33:75]),
                        ("face_points", d["face_xy"][j], d["face_mask"][j]),
                    ):
                        x, y = xy[seen].T
                        hits[m][name] += int(
                            (
                                (a <= x * w) & (x * w < c) & (b <= y * h) & (y * h < e)
                            ).sum()
                        )
                views[m][j] = patches(src, d, j)
    finally:
        capture.release()
    crops = {
        k: [q[int(j)] for j in clocks.get(k, clocks["real"])[::4]]
        for k, q in views.items()
    }
    ref = crops["real"]
    for m in MASKED:
        diff = np.zeros((len(ref), 3), dtype=int)
        valid = np.zeros_like(diff)
        for t, (original, masked) in enumerate(zip(ref, crops[m], strict=True)):
            for c, (a, b) in enumerate(zip(original, masked, strict=True)):
                if (a is None) != (b is None):
                    raise ValueError("crop presence changed")
                if a is not None:
                    valid[t, c] = 1
                    diff[t, c] = int(np.any(a != b, axis=2).sum())
        hits[m].update(
            valid_crops=valid.sum(0).tolist(),
            changed_crops=(diff > 0).sum(0).tolist(),
            changed_pixels=diff.sum(0).tolist(),
        )
    return crops, hits


def persist(dst, x):
    dst.parent.mkdir(exist_ok=True, parents=True)
    if dst.exists():
        cached = read(dst)["x"]
        if (
            cached.shape != x.shape
            or cached.dtype != x.dtype
            or cached.tobytes() != x.tobytes()
        ):
            raise ValueError(f"existing intervention changed {dst}")
    else:
        tmp = dst.with_suffix(".part")
        with tmp.open("wb") as stream:
            np.savez(stream, x=x)
        tmp.replace(dst)
    return digest(dst)


def process(a, r, meta, vision, encoder):
    k = key(r)
    media = {
        "video": a.root / "rgb" / f"{k}.mp4",
        "pose": a.root / "pose" / f"{k}.pose",
    }
    record = {"key": k}
    for kind, path in media.items():
        obj = meta[r[kind + "_file"]]
        expected = obj["lfs"].get("sha256") or obj["lfs"]["oid"]
        if digest(path) != expected or path.stat().st_size != obj["size"]:
            raise ValueError("source hash")
        record[kind] = expected
    d = lsat_pose_bridge.decode(media["pose"].read_bytes())
    if len(d["xy"]) != int(r["n_frames"]) or abs(float(r["fps"]) - d["fps"]) > 0.01:
        raise ValueError("pose timing")
    clocks = orders(len(d["xy"]), d["fps"])
    crops, hits = source_views(media["video"], d, clocks)
    packed = a.root / "packed" / f"{k}.npz"
    reference = read(packed)["x"]
    record.update(
        original_file=digest(packed),
        n_frames=len(d["xy"]),
        fps=d["fps"],
        overlay_audit=hits,
        views={},
    )
    base = encode_chunks(vision, crops["real"]).astype("f2")
    for m in MODES:
        ix = clocks.get(m, clocks["real"])
        z = geometry(d, ix)
        if m == "no_rgb":
            rgb = np.zeros_like(base)
        elif m == "real" or (m in hits and not any(hits[m]["changed_crops"])):
            rgb = base
        else:
            rgb = encode_chunks(vision, crops[m]).astype("f2")
        z["rgb"] = rgb
        x = pack(z, encoder).astype("f2")
        if x.shape != (len(ix), 1276) or not np.isfinite(x).all():
            raise ValueError("invalid input")
        if m == "real" and (
            x.dtype != reference.dtype
            or x.shape != reference.shape
            or x.tobytes() != reference.tobytes()
        ):
            raise ValueError(f"original control mismatch {k}")
        if (
            m in (*MASKED, "no_rgb")
            and x[:, :505].tobytes() != reference[:, :505].tobytes()
        ):
            raise ValueError("geometry changed")
        if m == "no_rgb" and np.count_nonzero(x[:, 505:]):
            raise ValueError("RGB leaked")
        if m == "reverse" and (
            not np.array_equal(x[:, :202], reference[::-1, :202])
            or not np.array_equal(x[:, 404:505], reference[::-1, 404:505])
            or not np.array_equal(x[1:, 202:404], -reference[:0:-1, 202:404])
        ):
            raise ValueError("reverse order")
        if m in ("trim", "reverse") and x[0, 202:404].any():
            raise ValueError("edge velocity leakage")
        h = persist(a.out / m / f"{k}.npz", x)
        record["views"][m] = {
            "shape": list(x.shape),
            "x_sha": sha(x.tobytes()),
            "npz_sha": h,
            "sample_indices": ix.tolist(),
            "same_as_real": x.tobytes() == reference.tobytes(),
        }
    return record


def main():
    p = argparse.ArgumentParser()
    for arg in ("csv", "v8", "root", "weights", "metadata", "out"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    _, _, allrows = plan(a.csv, a.v8)
    rows = [r for r in allrows if r["id"].endswith(SUBSET)]
    if len(rows) != 6 or any(
        r["split"] != "train" or not r["id"].endswith(s)
        for r, s in zip(rows, SUBSET, strict=True)
    ):
        raise ValueError("unexpected cohort")
    v = json.loads(a.metadata.read_bytes())
    if v["sha"] != REV:
        raise ValueError("wrong media revision")
    meta = {item["rfilename"]: item for item in v["siblings"]}
    vision = Vision(a.weights)
    encoder = Temporal(a.weights)
    results = []
    for r in rows:
        rec = process(a, r, meta, vision, encoder)
        results.append(rec)
        print(
            rec["key"],
            [(m, q["same_as_real"]) for m, q in rec["views"].items()],
            flush=True,
        )
    report = {
        "revision": REV,
        "checkpoint_sha256": HASH,
        "mask_boxes_xyxy": REGIONS,
        "edge_seconds": EDGE,
        "crop_order": ["left_hand", "right_hand", "face"],
        "modes": MODES,
        "inputs": results,
    }
    dst = a.out / "audit.json"
    raw = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    if dst.exists() and dst.read_bytes() != raw:
        raise ValueError("audit changed")
    save(dst, raw)
    print("verified", len(results) * len(MODES), digest(dst))


if __name__ == "__main__":
    main()
