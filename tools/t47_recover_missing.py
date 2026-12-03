"""Re-extract only the 256 previously exposed LSA64 clips missing as local bytes.

No learning, prediction, calibration, or TEST sample is requested here.
Coordinates stay in an encrypted private envelope; logs contain only aggregates.
"""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                 TF_CPP_MIN_LOG_LEVEL="3")
import argparse
import collections
import concurrent.futures as cf
import hashlib
import io
import json
import pathlib
import platform
import resource
import sys
import time
import zipfile

import cv2
import numpy as np

import extract_camera_panel as frozen
from t47_private_envelope import PUBLIC_SHA256, digest, emit_envelope, pack

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXTRACTOR_SHA = "db33a8590f7725ac804d82b168cb085dcddf6cc99295102f207a61116662e004"
PANEL_SHA = "507e7eef0491ab4a594820cd3662e0ef3d21e4054cc22951ca32fbc3b200a662"
SPEC_SHA = "078d0c8b42aef549d61a33e1ab7d93289104ea183f074dfc22556350436e4c50"
ARCHIVE_SHA = "218197acaa188583c1f06d149750af6af0d6b2bd44a627550d55773f5eefb20e"
MODEL_SHA = {
    "hand_landmarker.task": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    "pose_landmarker_full.task": "4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad",
}


def sha(path):
    with pathlib.Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def emit(tag, obj):
    print(tag, json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True), flush=True)


def validate_npz(path, row):
    with np.load(path, allow_pickle=False) as arr:
        if set(arr.files) != {"xy", "mask"}:
            raise ValueError("unexpected NPZ fields")
        xy, mask = arr["xy"], arr["mask"]
        frames = row["frames"]
        if not (1 <= frames <= 150 and xy.shape == (frames, 75, 2) and mask.shape == (frames, 75)):
            raise ValueError("invalid coordinate shape or frame denominator")
        if xy.dtype != np.float32 or mask.dtype != np.bool_:
            raise ValueError("invalid coordinate dtype")
        if not np.isfinite(xy).all() or not np.all(xy[~mask] == 0):
            raise ValueError("invalid finite geometry/mask contract")
        if int(mask[:, 33:].any(1).sum()) != row["hand_frames"]:
            raise ValueError("hand-frame receipt differs from NPZ")
        if int(mask[:, 11:13].all(1).sum()) != row["shoulder_frames"]:
            raise ValueError("shoulder-frame receipt differs from NPZ")
        return {
            "shape": list(xy.shape), "xy_dtype": str(xy.dtype), "mask_dtype": str(mask.dtype),
            "visible_point_fraction": float(mask.mean()),
        }


def task_checked(args):
    ident, member, archive, models, out, expected = args
    target = pathlib.Path(out)/(ident + ".npz")
    begin = time.perf_counter()
    try:
        # Validate the selected original before invoking the frozen RGB extractor.
        with zipfile.ZipFile(archive) as src:
            actual = hashlib.sha256(src.read(member)).hexdigest()
        if actual != expected["video_sha256"]:
            raise ValueError("original RGB SHA256 differs from historical receipt")
        got, row = frozen.task((ident, member, archive, models, out))
        if got != ident:
            raise ValueError("extractor returned a different sample ID")
        if "error" in row:
            return ident, {"error": row["error"], "error_type": "frozen_extractor_error"}
        if row["video_sha256"] != actual or row["pose_sha256"] != sha(target):
            raise ValueError("frozen extractor receipt integrity mismatch")
        row["npz_validation"] = validate_npz(target, row)
        row["historical_frames"] = expected["previous_frames"]
        row["historical_hand_frames"] = expected["previous_hand_frames"]
        row["same_frame_count_as_historical"] = row["frames"] == expected["previous_frames"]
        row["same_hand_frame_count_as_historical"] = row["hand_frames"] == expected["previous_hand_frames"]
        row["worker_max_rss_kib"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        row["task_wall_seconds"] = time.perf_counter() - begin
        row["status"] = "admitted"
        return ident, row
    except Exception as exc:
        target.unlink(missing_ok=True)
        return ident, {"error": str(exc), "error_type": type(exc).__name__, "status": "rejected"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=pathlib.Path, required=True)
    parser.add_argument("--models", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--workers", type=int, default=2, choices=[2])
    args = parser.parse_args()
    started = time.perf_counter()
    spec_path = ROOT/"requests/t47_recovery.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if sha(spec_path) != SPEC_SHA:
        raise ValueError("historical recovery metadata hash mismatch")
    expected = spec["rows"]
    requested = sorted(expected)
    canonical = {f"{c:03d}_{s:03d}_001" for c in range(1, 65) for s in (1, 4, 7, 8)}
    if set(requested) != canonical or len(requested) != 256:
        raise ValueError("recovery IDs differ from exact historical 256; refusing request")
    if spec["archive_sha256"] != ARCHIVE_SHA or spec.get("historical_exposure") is not True:
        raise ValueError("wrong source pin or historical-exposure contract")
    public = (ROOT/"requests/t47_recipient_public.pem").read_bytes()
    if digest(public) != PUBLIC_SHA256:
        raise ValueError("recipient public key mismatch")
    # A resumed/stale directory cannot silently contribute coordinates.
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("output directory must be empty")
    archive = args.archive.resolve()
    models = args.models.resolve()
    rows = {ident: {"error": "not_processed", "error_type": "not_processed"} for ident in requested}
    failure = None
    runtime = {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
               "platform": platform.platform(), "logical_cpus": os.cpu_count(), "workers": args.workers}
    try:
        import mediapipe
        import cryptography
        runtime.update(mediapipe=mediapipe.__version__, cryptography=cryptography.__version__)
        if (np.__version__ != "2.3.5" or mediapipe.__version__ != "0.10.32" or
            cv2.__version__ != "4.13.0" or cryptography.__version__ != "50.0.0"):
            raise ValueError("unexpected runtime version")
        if sys.version_info[:2] != (3, 13):
            raise ValueError("recovery runner must use Python3.13")
        if sha(ROOT/"tools/v62_tasks_extractor.py") != EXTRACTOR_SHA:
            raise ValueError("frozen V6.2 extractor source mismatch")
        if sha(ROOT/"tools/extract_camera_panel.py") != PANEL_SHA:
            raise ValueError("frozen camera panel source mismatch")
        for name, expected_sha in MODEL_SHA.items():
            if sha(models/name) != expected_sha:
                raise ValueError("frozen MediaPipe model hash mismatch: " + name)
        if sha(archive) != ARCHIVE_SHA:
            raise ValueError("original RGB archive hash mismatch")
        found = {}
        with zipfile.ZipFile(archive) as src:
            for entry in src.infolist():
                p = pathlib.PurePosixPath(entry.filename)
                if p.stem not in canonical or p.suffix.lower() not in (".mp4", ".avi", ".mov", ".m4v"):
                    continue
                if p.stem in found or not 0 < entry.file_size <= 50_000_000:
                    raise ValueError("duplicate or oversize selected archive member")
                found[p.stem] = entry.filename
        for ident in canonical - found.keys():
            rows[ident] = {"error": "missing original video", "error_type": "missing_original"}
        emit("T47_PROTOCOL", {
            "requested": 256, "historical_fit": 128, "historical_dev": 128, "test_requested": 0,
            "archive_sha256": ARCHIVE_SHA, "extractor_sha256": EXTRACTOR_SHA,
            "spec_sha256": sha(spec_path), "recipient_public_sha256": PUBLIC_SHA256,
            "models_sha256": MODEL_SHA, "runtime": runtime, "classification": False,
            "historical_exposure": True, "source_fps_handling": "native video fps; sample15Hz",
            "max_image_dimension": 960, "max_sampled_frames": 150,
            "pose_points": 33, "hand_points": 21, "num_poses": 1, "num_hands": 2,
            "running_mode": "VIDEO", "body_visibility_min": .5, "body_presence_min": .5,
            "hand_wrist_max_distance_in_shoulder_spans": .65, "assignment_ambiguity_gap": .10,
        })
        with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(task_checked, (ident, found[ident], archive, models, out, expected[ident])): ident
                       for ident in sorted(found)}
            processed = 0
            for future in cf.as_completed(futures):
                ident = futures[future]
                try:
                    actual_id, row = future.result()
                    if actual_id != ident:
                        raise ValueError("worker ID mismatch")
                    rows[ident] = row
                except Exception as exc:
                    (out/(ident + ".npz")).unlink(missing_ok=True)
                    rows[ident] = {"error": str(exc), "error_type": type(exc).__name__}
                processed += 1
                if processed % 32 == 0 or processed == len(found):
                    emit("T47_PROGRESS", {"processed": processed, "requested": 256,
                         "admitted": sum("error" not in x for x in rows.values()),
                         "wall_seconds": time.perf_counter()-started})
    except Exception as exc:
        failure = {"type": type(exc).__name__, "message": str(exc)}
    admitted = [i for i in requested if "error" not in rows[i]]
    # Remove any orphan output from a rejected or interrupted worker.
    for p in out.glob("*.npz"):
        if p.stem not in admitted:
            p.unlink()
    wall = time.perf_counter()-started
    timing = [rows[i]["extract_seconds"] for i in admitted]
    total_frames = sum(rows[i]["frames"] for i in admitted)
    cpu = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    summary = {
        "requested": 256, "admitted": len(admitted), "rejected": 256-len(admitted),
        "historical_fit_admitted": sum(i.split("_")[1] in ("001", "004") for i in admitted),
        "historical_dev_admitted": sum(i.split("_")[1] in ("007", "008") for i in admitted),
        "no_hand_clips": sum(rows[i]["hand_frames"] == 0 for i in admitted),
        "sampled_frames": total_frames, "wall_seconds": wall,
        "sum_extract_seconds": sum(timing),
        "extract_seconds_median": float(np.median(timing)) if timing else None,
        "extract_seconds_p95": float(np.quantile(timing, .95)) if timing else None,
        "sampled_frames_per_sum_extract_second": total_frames/sum(timing) if sum(timing) else None,
        "main_max_rss_kib": int(cpu.ru_maxrss), "children_max_rss_kib": int(children.ru_maxrss),
        "cpu_user_seconds": cpu.ru_utime+children.ru_utime,
        "cpu_system_seconds": cpu.ru_stime+children.ru_stime,
        "error_types": dict(collections.Counter(rows[i].get("error_type", "unknown") for i in requested if "error" in rows[i])),
        "same_historical_frame_count": sum(rows[i]["same_frame_count_as_historical"] for i in admitted),
        "same_historical_hand_frame_count": sum(rows[i]["same_hand_frame_count_as_historical"] for i in admitted),
        "classification": False, "translation": False, "physical_camera": False,
        "test_requested": 0, "historical_exposure": True,
    }
    manifest = {
        "schema": 1, "requested": requested, "requested_count": 256, "coverage": len(admitted),
        "source": spec["source"], "archive_sha256": ARCHIVE_SHA, "extractor_sha256": EXTRACTOR_SHA,
        "extract_camera_panel_sha256": sha(ROOT/"tools/extract_camera_panel.py"),
        "recovery_script_sha256": sha(pathlib.Path(__file__)), "spec_sha256": sha(spec_path),
        "models_sha256": MODEL_SHA, "historical_manifest_sha256": spec["prior_manifest_sha256"],
        "source_commit": os.environ.get("GITHUB_SHA"), "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        "runtime": runtime, "summary": summary, "fatal_error": failure, "rows": rows,
        "limits": ["historical RGB clips, not a fresh bank", "not new signer identities",
                   "no class or translation evaluation", "CPU batch extraction timing, not camera latency",
                   "original256 used OpenCV4.11.0.86; numerical coordinate equality not asserted"],
    }
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    hashes_by_path = {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}
    (out/"SHA256SUMS.json").write_text(json.dumps(hashes_by_path, indent=2)+"\n", encoding="utf-8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(out.iterdir()):
            if p.is_file():
                z.write(p, p.name)
    data = buffer.getvalue()
    (out.parent/"t47_private_coordinates.zip").write_bytes(data)
    meta, chunks = pack(data, public)
    emit("T47_SUMMARY", summary)
    emit_envelope(meta, chunks)
    emit("T47_COMPLETE", {"admitted": len(admitted), "requested": 256,
         "fatal_error_type": failure["type"] if failure else None,
         "encrypted_transfer": True, "plaintext_exported": False, "weights_changed": False})
    return 0 if len(admitted) == 256 and failure is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
