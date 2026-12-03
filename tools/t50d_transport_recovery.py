"""T50D: recover a frozen 233-ID TRAIN transport denominator, without training.

Only pinned .pose sources are requested. No annotations/captions, DEV or TEST
data are requested. Source bytes and decoded arrays remain transient; only
metadata receipts, aggregates and hashes are written/exported. Zero support is
a diagnostic, never a reason to drop received bytes from the denominator.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import importlib.metadata
import json
import math
import pathlib
import platform
import re
import resource
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import quote

PLAN_SHA256 = "968687ddcad6528a8f8253f22dfa152b05cbe90d3e1d6878491cfbf17c175354"
CATALOG_SHA256 = "7c31b6ad5ee653caed1a221e26af16782eae6b4526ef6dfda1b2b1c285d53adc"
REVISION = "2d50746aac2d6640a5d955e26264424b93401a28"
ANNOTATION_SHA256 = "4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb"
SOURCE_BASE = "https://huggingface.co/datasets/pedroodb/glosl-lsat/resolve/" + REVISION + "/"
COUNT = 233
BYTE_LIMIT = 40 * 1024 * 1024
DEPENDENCIES = {"numpy": "2.3.5", "pose-format": "0.15.0"}


class ContractError(ValueError):
    """A fixed, metadata-only diagnostic safe to export in a receipt."""


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def emit(label, obj):
    print(label + " " + canonical(obj).decode("utf-8"), flush=True)


def write_json(path, obj):
    raw = canonical(obj) + b"\n"
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(raw)
    temp.replace(path)
    return sha(raw)


def validate_selected_rows(rows, catalog_rows, calibration_recordings):
    """Fail before transport on a split/path/clock/metadata mismatch."""
    by = {r["id"]: r for r in catalog_rows}
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ContractError("duplicate_selected_id")
    for row in rows:
        ident = row["id"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,180}", ident) or ident in (".", ".."):
            raise ContractError("unsafe_sample_id")
        if ident not in by or row["split"] != "train" or by[ident]["split"] != "train":
            raise ContractError("only_official_TRAIN_permitted")
        if row["video_ref"] in calibration_recordings:
            raise ContractError("historical_CAL_recording_forbidden")
        if any(by[ident].get(k) != v for k, v in row.items()):
            raise ContractError("plan_row_differs_from_pinned_catalog")
        path = row["pose_file"]
        if not re.fullmatch(r"poses/\d+/[^/\\]+\.pose", path) or ".." in path:
            raise ContractError("unsafe_pose_source_path")
        try:
            start, end, fps = (float(row[k]) for k in ("start", "end", "fps"))
            frames = int(row["n_frames"])
        except (TypeError, ValueError):
            raise ContractError("invalid_annotation_clock") from None
        if not all(math.isfinite(v) for v in (start, end, fps)) or end <= start or fps <= 0 or frames <= 0:
            raise ContractError("invalid_annotation_clock")
    return rows


def load_plan(plan_path, catalog_path):
    plan_raw, catalog_raw = plan_path.read_bytes(), catalog_path.read_bytes()
    if sha(plan_raw) != PLAN_SHA256 or sha(catalog_raw) != CATALOG_SHA256:
        raise ContractError("pinned_plan_or_catalog_hash_mismatch")
    plan, catalog = json.loads(plan_raw), json.loads(catalog_raw)
    if (plan["dataset_revision"] != REVISION or catalog["revision"] != REVISION
            or plan["annotation_sha256"] != ANNOTATION_SHA256
            or catalog["source_annotation_sha256"] != ANNOTATION_SHA256
            or plan["source_base"] != SOURCE_BASE):
        raise ContractError("source_revision_contract_mismatch")
    rows = catalog["rows"]
    if (len(rows) != 8459 or len({r["id"] for r in rows}) != 8459
            or collections.Counter(r["split"] for r in rows) != {"train": 6747, "dev": 898, "test": 814}
            or any("text" in r or "caption" in r for r in rows)):
        raise ContractError("catalog_metadata_contract")
    selected = plan["rows"]
    cal = set(plan["historical_calibration_recordings"])
    if len(cal) != 6 or len(selected) != plan["expected_count"] or len(selected) != COUNT:
        raise ContractError("frozen_denominator_mismatch")
    validate_selected_rows(selected, rows, cal)
    if [r["id"] for r in selected] != sorted(r["id"] for r in selected):
        raise ContractError("noncanonical_plan_order")
    return plan


def array_diagnostics(decoded):
    """Validate the existing decoder's contract and return aggregates only."""
    import numpy as np

    x, m = decoded["xy"], decoded["mask"]
    if not isinstance(x, np.ndarray) or x.ndim != 3:
        raise ContractError("decoded_shape_contract")
    frames = len(x)
    if frames <= 0:
        raise ContractError("zero_length_source")
    expected = {
        "xy": ((frames, 75, 2), np.float32), "mask": ((frames, 75), np.bool_),
        "confidence": ((frames, 75), np.float32), "z_source": ((frames, 75), np.float32),
        "z_mask": ((frames, 75), np.bool_), "face_xy": ((frames, 468, 2), np.float32),
        "face_mask": ((frames, 468), np.bool_), "face_confidence": ((frames, 468), np.float32),
        "face_z_source": ((frames, 468), np.float32), "face_z_mask": ((frames, 468), np.bool_),
        "source_dimensions": ((2,), np.float32),
    }
    for key, (shape, dtype) in expected.items():
        arr = decoded.get(key)
        if not isinstance(arr, np.ndarray) or arr.shape != shape or arr.dtype != dtype:
            raise ContractError("decoded_shape_or_dtype_" + key)
        if not np.isfinite(arr).all():
            raise ContractError("nonfinite_decoded_" + key)
    for value, mask in (("xy", "mask"), ("z_source", "z_mask"),
                        ("face_xy", "face_mask"), ("face_z_source", "face_z_mask")):
        if np.any(decoded[value][~decoded[mask]] != 0):
            raise ContractError("nonzero_masked_value_" + value)
    for key in ("confidence", "face_confidence"):
        if (decoded[key] < 0).any() or (decoded[key] > 1.0001).any():
            raise ContractError("confidence_range_" + key)
    for mask, confidence, depth_mask in (("mask", "confidence", "z_mask"),
                                         ("face_mask", "face_confidence", "face_z_mask")):
        if np.any(decoded[mask] & (decoded[confidence] <= 0)) or np.any(decoded[depth_mask] & ~decoded[mask]):
            raise ContractError("inconsistent_explicit_mask_" + mask)
    fps = float(decoded["fps"])
    if not math.isfinite(fps) or fps <= 0 or (decoded["source_dimensions"] <= 0).any():
        raise ContractError("invalid_decoded_clock_or_dimensions")
    components = {"POSE_LANDMARKS": 33, "FACE_LANDMARKS": 468,
                  "LEFT_HAND_LANDMARKS": 21, "RIGHT_HAND_LANDMARKS": 21}
    if decoded["components"] != components:
        raise ContractError("decoded_component_layout")
    masks = {"body": m[:, :33], "left_hand": m[:, 33:54], "right_hand": m[:, 54:75],
             "face": decoded["face_mask"]}
    mask_stats = {key: {"valid_points": int(value.sum()), "total_points": int(value.size),
                        "frames_any_point": int(value.any(1).sum()),
                        "frames_all_points": int(value.all(1).sum())} for key, value in masks.items()}
    hand_frames = int(m[:, 33:].any(1).sum())
    return {
        "frames": frames, "fps": fps,
        "source_dimensions": [float(v) for v in decoded["source_dimensions"]],
        "shape_xy": list(x.shape), "shape_face_xy": list(decoded["face_xy"].shape),
        "mask_statistics": mask_stats, "frames_any_hand": hand_frames,
        "no_hand_observed": hand_frames == 0,
        "no_geometry_observed": not bool(m.any() or decoded["face_mask"].any()),
        "finite_and_masked_zero_contract": True,
        "array_sha256": {key: sha(np.ascontiguousarray(decoded[key]).tobytes()) for key in expected},
        "quality_filter_applied": False,
    }


def acquire_one(row, downloader, decode, binary_check, private_dir, deadline, now=time.monotonic):
    started = now()
    receipt = {"id": row["id"], "recording": row["video_ref"], "split": row["split"],
               "annotation_frames": int(row["n_frames"]), "annotation_fps": float(row["fps"]),
               "source_revision": REVISION, "source_bytes_received": False,
               "binary_validated": False, "decoded": False, "attempts": None,
               "source_sha256": None, "observed_frames": None, "observed_fps": None,
               "source_data_persisted": False}
    phase = "schedule"
    if started >= deadline:
        return receipt | {"status": "not_attempted_budget_exhausted", "elapsed_seconds": 0.0}
    try:
        phase = "transport"
        url = SOURCE_BASE + "/".join(quote(part, safe="") for part in row["pose_file"].split("/"))
        download = downloader.fetch(url, BYTE_LIMIT)
        raw = download.body
        digest = sha(raw)
        receipt.update(source_bytes_received=True, source_sha256=digest,
                       source_bytes=len(raw), attempts=download.attempts)
        phase = "transient_storage"
        source_path = private_dir / (digest + ".pose")
        source_path.write_bytes(raw)
        if sha(source_path.read_bytes()) != digest:
            raise ContractError("transient_source_write_hash_mismatch")
        phase = "binary_validation"
        binary_check({**row, "dataset": "lsat"}, "pose", raw)
        receipt["binary_validated"] = True
        phase = "decode"
        decoded = decode(raw)
        info = array_diagnostics(decoded)
        receipt.update(decoded=True, observed_frames=info["frames"], observed_fps=info["fps"],
                       decoded_diagnostics=info)
        receipt["frame_count_matches"] = info["frames"] == int(row["n_frames"])
        receipt["fps_matches"] = abs(info["fps"] - float(row["fps"])) <= .05
        phase = "annotation_validation"
        if not receipt["frame_count_matches"] or not receipt["fps_matches"]:
            raise ContractError("decoded_annotation_clock_mismatch")
        receipt["status"] = "decoded_validated"
    except Exception as exc:
        receipt.update(status=phase + "_failed", error_type=type(exc).__name__)
        if isinstance(exc, ContractError):
            receipt["error_code"] = str(exc)
        else:
            # Exception strings can contain URLs/provider bodies. Export no raw text.
            receipt["error_message_sha256"] = sha(str(exc).encode("utf-8"))
        if isinstance(exc, HTTPError):
            receipt["http_status"] = exc.code
    receipt["elapsed_seconds"] = round(now() - started, 6)
    return receipt


def runtime(plan):
    tools_dir = pathlib.Path(__file__).resolve().parent
    for name, expected in plan["source_helper_sha256"].items():
        if sha((tools_dir / name).read_bytes()) != expected:
            raise ContractError("source_helper_hash_mismatch_" + name)
    versions = {name: importlib.metadata.version(name) for name in DEPENDENCIES}
    if versions != DEPENDENCIES:
        raise ContractError("pinned_dependency_version_mismatch")
    import train_data
    import lsat_pose_bridge
    from t41_temporal_downloads import PacedDownloader

    if train_data.SOURCE["lsat"]["base"] != SOURCE_BASE or train_data.SOURCE["lsat"]["revision"] != REVISION:
        raise ContractError("existing_source_helper_revision_mismatch")
    return train_data, lsat_pose_bridge, PacedDownloader, versions


def summarize(records, transport, elapsed, cpu, rss):
    complete = [r for r in records if r["status"] == "decoded_validated"]
    source_received = [r for r in records if r["source_bytes_received"]]
    decoded = [r for r in records if r["decoded"]]
    groups = collections.defaultdict(list)
    for r in records:
        groups[r["recording"]].append(r)
    return {
        "planned": COUNT, "receipts": len(records), "source_bytes_received": len(source_received),
        "source_bytes_total": sum(r["source_bytes"] for r in source_received),
        "decoded": len(decoded), "decoded_and_annotation_validated": len(complete),
        "not_fully_validated": COUNT - len(complete),
        "statuses": dict(collections.Counter(r["status"] for r in records)),
        "frames_decoded": sum(r["observed_frames"] for r in decoded),
        "no_hand_observed_among_decoded": sum(r["decoded_diagnostics"]["no_hand_observed"] for r in decoded),
        "quality_filter_applied": False,
        "by_recording": {ep: {"planned": len(v), "source_bytes_received": sum(r["source_bytes_received"] for r in v),
                               "decoded_validated": sum(r["status"] == "decoded_validated" for r in v)} for ep, v in sorted(groups.items())},
        "wall_seconds": round(elapsed, 6), "cpu_seconds": round(cpu, 6), "peak_rss_bytes": rss,
        "transport": transport, "source_data_persisted": False,
        "source_cache_scope": "Temporary runner directory, removed before final summary. No source/array artifact or cache upload.",
        "corpus_cache_completed": False, "new_signers_claimed": False,
        "model_training_performed": False, "model_inference_performed": False,
        "DEV_or_TEST_pose_or_text_requested": False, "caption_requested": False,
        "meaning": "Recovery receipts only. This does not improve a model or persist the missing corpus. Historical project data, not a new evaluation reserve.",
    }


def main():
    p = argparse.ArgumentParser()
    root = pathlib.Path(__file__).resolve().parents[1]
    p.add_argument("--plan", type=pathlib.Path, default=root / "tools/t50d_recovery_plan.json")
    p.add_argument("--catalog", type=pathlib.Path, default=root / "docs/catalog/lsat.json")
    p.add_argument("--out", type=pathlib.Path, default=root / "audit_t50d")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--requests-per-second", type=float, default=2.)
    p.add_argument("--max-total-seconds", type=float, default=900.)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not 1 <= a.workers <= 2 or not 0 < a.requests_per_second <= 2 or not 0 < a.max_total_seconds <= 900:
        p.error("workers 1..2, rate (0,2]/s and scheduling budget (0,900] seconds are required")
    plan = load_plan(a.plan, a.catalog)
    plan_summary = {"planned": COUNT, "plan_sha256": PLAN_SHA256, "catalog_sha256": CATALOG_SHA256,
                    "recordings": dict(collections.Counter(r["video_ref"] for r in plan["rows"])),
                    "catalog_frames": sum(int(r["n_frames"]) for r in plan["rows"]),
                    "dry_run": a.dry_run, "no_new_signer_or_blind_reserve_claim": True}
    if a.dry_run:
        emit("T50D_PLAN_ONLY", plan_summary)
        return 0
    data, bridge, downloader_class, versions = runtime(plan)
    a.out.mkdir(parents=True, exist_ok=False)
    protocol = plan_summary | {
        "source_revision": REVISION, "annotation_sha256": ANNOTATION_SHA256,
        "source_helper_sha256": plan["source_helper_sha256"], "script_sha256": sha(pathlib.Path(__file__).read_bytes()),
        "python": platform.python_version(), "platform": platform.platform(), "dependencies": versions,
        "workers": a.workers, "requests_per_second": a.requests_per_second,
        "max_attempts": 4, "socket_timeout_seconds": 45., "per_download_retry_window_seconds": 180.,
        "scheduling_budget_seconds": a.max_total_seconds,
        "budget_limit": "No new task starts after scheduling budget. Already active requests may use their remaining 180-second retry window; decoding and cleanup add overhead.",
        "byte_limit_per_source": BYTE_LIMIT, "quality_filter_applied": False,
        "outputs": "Metadata/hash/aggregate receipts only; no captions, source binaries or arrays exported.",
        "source_data_persisted": False, "artifact_upload": False, "cache_upload": False,
    }
    protocol_sha = write_json(a.out / "protocol.json", protocol)
    emit("T50D_PROTOCOL", protocol)
    started = time.monotonic()
    cpu0 = time.process_time()
    deadline = started + a.max_total_seconds
    downloads = downloader_class(requests_per_second=a.requests_per_second, max_attempts=4,
                                 timeout=45., max_elapsed=180.,
                                 reporter=lambda text: emit("T50D_TRANSPORT", {"event": text}))
    records = []
    with tempfile.TemporaryDirectory(prefix="t50d_private_") as tmp:
        private_dir = pathlib.Path(tmp)
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            for start in range(0, COUNT, 8):
                batch = plan["rows"][start:start + 8]
                tasks = [pool.submit(acquire_one, r, downloads, bridge.decode, data.check_data,
                                     private_dir, deadline) for r in batch]
                for task in tasks:
                    receipt = task.result()
                    records.append(receipt)
                    emit("T50D_RECEIPT", receipt)
                write_json(a.out / "receipts.json", records)
                write_json(a.out / "transport.json", downloads.snapshot())
                emit("T50D_PROGRESS", {"receipts": len(records), "planned": COUNT,
                                        "decoded_validated": sum(r["status"] == "decoded_validated" for r in records)})
    # No persistent cache is claimed: source files have been deleted here.
    if len(records) != COUNT or [r["id"] for r in records] != [r["id"] for r in plan["rows"]]:
        raise ContractError("full_receipt_denominator_contract")
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss = int(usage.ru_maxrss * (1 if platform.system() == "Darwin" else 1024))
    summary = summarize(records, downloads.snapshot(), time.monotonic() - started,
                        time.process_time() - cpu0, rss)
    summary["private_source_directory_removed"] = not private_dir.exists()
    if not summary["private_source_directory_removed"]:
        raise ContractError("private_source_cleanup_failed")
    receipts_sha = write_json(a.out / "receipts.json", records)
    summary_sha = write_json(a.out / "summary.json", summary)
    emit("T50D_SUMMARY", summary)
    hashes = {name: sha((a.out / name).read_bytes()) for name in ("protocol.json", "receipts.json", "transport.json", "summary.json")}
    write_json(a.out / "SHA256SUMS.json", hashes)
    emit("T50D_HASHES", hashes)
    return 0 if summary["decoded_and_annotation_validated"] == COUNT else 2


if __name__ == "__main__":
    raise SystemExit(main())
