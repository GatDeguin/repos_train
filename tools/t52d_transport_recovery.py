"""T52D: recover a frozen 612-ID TRAIN transport denominator, without training.

Only pinned .pose sources are requested. No annotations/captions, DEV or TEST
data are requested. Source bytes and decoded arrays remain transient; only
metadata receipts, aggregates and hashes are written/exported. Zero support is
a diagnostic, never a reason to drop received bytes from the denominator.
"""
from __future__ import annotations

import os
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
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
from urllib.request import build_opener
from t52d_body_budget import BodyBudget, BudgetedOpener, BodyBudgetExhausted

PLAN_SHA256 = "f760e3e1847326c1a1e0bbbd6ba1b70f45c943dc5141305d3fe5f817924879bb"
CATALOG_SHA256 = "7c31b6ad5ee653caed1a221e26af16782eae6b4526ef6dfda1b2b1c285d53adc"
REVISION = "2d50746aac2d6640a5d955e26264424b93401a28"
ANNOTATION_SHA256 = "4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb"
SOURCE_BASE = "https://huggingface.co/datasets/pedroodb/glosl-lsat/resolve/" + REVISION + "/"
COUNT = 612
BYTE_LIMIT = 32 * 1024 * 1024
TOTAL_BODY_LIMIT = 8_000_000_000
ADDRESS_SPACE_LIMIT = 2 * 1024**3
MAX_SCHEDULING_SECONDS = 1200.
DEPENDENCIES = {"numpy": "2.3.5", "pose-format": "0.15.0"}
ROW_FIELDS = ("id", "split", "video_ref", "start", "end", "fps", "n_frames", "pose_file")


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


def validate_selected_rows(rows, catalog_rows, calibration_recordings, forbidden_ids=()):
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
        if ident in forbidden_ids:
            raise ContractError("T51_FIT_CAL_source_overlap_forbidden")
        if any(by[ident].get(k) != row.get(k) for k in ROW_FIELDS):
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
    manifest_raw = (plan_path.parent / plan["manifest_file"]).read_bytes()
    excluded_raw = (plan_path.parent / plan["excluded_selection_file"]).read_bytes()
    if sha(manifest_raw) != plan["manifest_sha256"] or sha(excluded_raw) != plan["excluded_selection_sha256"]:
        raise ContractError("fixed_manifest_or_T51_selection_hash_mismatch")
    manifest, excluded = json.loads(manifest_raw), json.loads(excluded_raw)
    if (manifest["source_revision"] != REVISION or manifest["catalog_sha256"] != CATALOG_SHA256
            or manifest["count"] != COUNT or manifest["T51_frozen_FIT_CAL_clip_overlap"] != 0
            or manifest["CAL_recording_overlap"] != 0 or manifest["DEV_TEST_clip_overlap"] != 0):
        raise ContractError("fixed_manifest_provenance_mismatch")
    if len(excluded["fit_ids"]) != 4150 or len(excluded["cal_ids"]) != 144:
        raise ContractError("T51_exclusion_denominator_mismatch")
    forbidden = set(excluded["fit_ids"]) | set(excluded["cal_ids"])
    if len(forbidden) != 4294:
        raise ContractError("T51_exclusion_duplicate_ID")
    selected = manifest["rows"]
    cal = set(plan["historical_calibration_recordings"])
    if len(cal) != 6 or len(selected) != plan["expected_count"] or len(selected) != COUNT:
        raise ContractError("frozen_denominator_mismatch")
    validate_selected_rows(selected, rows, cal, forbidden)
    if [r["id"] for r in selected] != sorted(r["id"] for r in selected):
        raise ContractError("noncanonical_plan_order")
    if (sum(int(r["n_frames"]) for r in selected) != plan["expected_native_frames"]
            or max(int(r["n_frames"]) for r in selected) != plan["expected_max_native_frames"]
            or len({r["video_ref"] for r in selected}) != plan["expected_recordings"]):
        raise ContractError("frozen_native_duration_denominator_mismatch")
    strata = collections.Counter()
    for row in selected:
        duration = int(row["n_frames"]) / float(row["fps"])
        stratum = "below_1.3_seconds" if duration < 1.3 else "above_20_seconds" if duration > 20 else "1.3_to_20_seconds"
        if row["native_seconds_from_metadata"] != duration or row["duration_stratum"] != stratum:
            raise ContractError("frozen_duration_stratum_mismatch")
        strata[stratum] += 1
    if dict(strata) != plan["expected_duration_strata"]:
        raise ContractError("frozen_duration_strata_denominator_mismatch")
    if plan["limits"] != {"workers":2,"requests_per_second":2,"source_bytes":BYTE_LIMIT,
                          "final_source_body_read_budget_bytes":TOTAL_BODY_LIMIT,"address_space_bytes_linux":ADDRESS_SPACE_LIMIT,
                          "scheduling_seconds":MAX_SCHEDULING_SECONDS,"max_attempts":4,
                          "socket_timeout_seconds":45,"per_download_retry_window_seconds":180}:
        raise ContractError("fixed_resource_limits_mismatch")
    plan = {**plan, "rows": selected, "T51_FIT_CAL_clip_overlap":0,
            "metadata_source_bytes_projection": sum(14213+8688*int(r["n_frames"]) for r in selected),
            "metadata_max_source_bytes_projection": max(14213+8688*int(r["n_frames"]) for r in selected)}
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
               "source_data_persisted": False, "transient_source_removed": True,
               "catalog_native_seconds": int(row["n_frames"])/float(row["fps"]),
               "projected_bytes_from_prior_format": 14213+8688*int(row["n_frames"])}
    phase = "schedule"
    source_path = None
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
        # Selected IDs are validated before dispatch; separate paths avoid races
        # if two distinct IDs happen to have the same source bytes.
        source_path = private_dir / (row["id"] + ".pose")
        source_path.write_bytes(raw)
        receipt["transient_source_removed"] = False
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
        if isinstance(exc, BodyBudgetExhausted):
            receipt["error_code"] = "shared_response_body_budget_exhausted"
    finally:
        # Keep at most two active sources on disk; never accumulate the corpus.
        if source_path is not None:
            try:
                source_path.unlink(missing_ok=True)
                receipt["transient_source_removed"] = not source_path.exists()
            except OSError as exc:
                receipt.update(status="transient_cleanup_failed", cleanup_error_type=type(exc).__name__)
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


def enforce_memory_limit():
    # This is a hard process allocation boundary, not a prediction of RSS.
    # The pinned real runner is Linux; no platform-dependent silent fallback.
    if platform.system() != "Linux" or not hasattr(resource, "RLIMIT_AS"):
        raise ContractError("Linux_address_space_guard_required")
    previous_soft, previous_hard = resource.getrlimit(resource.RLIMIT_AS)
    effective = ADDRESS_SPACE_LIMIT
    if previous_hard != resource.RLIM_INFINITY:
        effective = min(effective, previous_hard)
    resource.setrlimit(resource.RLIMIT_AS, (effective, previous_hard))
    return {"address_space_limit_bytes": effective, "limit_type":"Linux RLIMIT_AS",
            "previous_soft_limit":previous_soft,"previous_hard_limit":previous_hard,
            "threads_environment": {k:os.environ[k] for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")}}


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
        "meaning": "Source coverage receipts only. This does not improve a model, admit new training examples, or persist the missing corpus. Historically exposed recordings, not a blind reserve.",
    }


def main():
    p = argparse.ArgumentParser()
    root = pathlib.Path(__file__).resolve().parents[1]
    p.add_argument("--plan", type=pathlib.Path, default=root / "tools/t52d_recovery_plan.json")
    p.add_argument("--catalog", type=pathlib.Path, default=root / "docs/catalog/lsat.json")
    p.add_argument("--out", type=pathlib.Path, default=root / "audit_t52d")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--requests-per-second", type=float, default=2.)
    p.add_argument("--max-total-seconds", type=float, default=MAX_SCHEDULING_SECONDS)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not 1 <= a.workers <= 2 or not 0 < a.requests_per_second <= 2 or not 0 < a.max_total_seconds <= MAX_SCHEDULING_SECONDS:
        p.error("workers 1..2, rate (0,2]/s and scheduling budget (0,1200] seconds are required")
    plan = load_plan(a.plan, a.catalog)
    plan_summary = {"planned": COUNT, "plan_sha256": PLAN_SHA256, "catalog_sha256": CATALOG_SHA256,
                    "recordings": dict(collections.Counter(r["video_ref"] for r in plan["rows"])),
                    "catalog_frames": sum(int(r["n_frames"]) for r in plan["rows"]),
                    "frozen_manifest_sha256":plan["manifest_sha256"],
                    "excluded_T51_selection_sha256":plan["excluded_selection_sha256"],
                    "T51_FIT_CAL_clip_overlap":0,"CAL_recording_overlap":0,"DEV_TEST_clip_overlap":0,
                    "duration_strata":plan["expected_duration_strata"],
                    "projected_source_bytes_not_observed":plan["metadata_source_bytes_projection"],
                    "maximum_projected_source_bytes_not_observed":plan["metadata_max_source_bytes_projection"],
                    "limits":plan["limits"],
                    "dry_run": a.dry_run, "no_new_signer_or_blind_reserve_claim": True}
    if a.dry_run:
        emit("T52D_PLAN_ONLY", plan_summary)
        return 0
    data, bridge, downloader_class, versions = runtime(plan)
    memory_guard = enforce_memory_limit()
    a.out.mkdir(parents=True, exist_ok=False)
    protocol = plan_summary | {
        "source_revision": REVISION, "annotation_sha256": ANNOTATION_SHA256,
        "base_commit":plan["base_commit"],"github_sha":os.environ.get("GITHUB_SHA"),
        "source_helper_sha256": plan["source_helper_sha256"], "script_sha256": sha(pathlib.Path(__file__).read_bytes()),
        "python": platform.python_version(), "platform": platform.platform(), "dependencies": versions,
        "workers": a.workers, "requests_per_second": a.requests_per_second,
        "max_attempts": 4, "socket_timeout_seconds": 45., "per_download_retry_window_seconds": 180.,
        "scheduling_budget_seconds": a.max_total_seconds,
        "budget_limit": "No new task starts after scheduling budget. Already active requests may use their remaining 180-second retry window; decoding and cleanup add overhead.",
        "byte_limit_per_source": BYTE_LIMIT, "quality_filter_applied": False,
        "memory_guard":memory_guard,"body_budget_bytes":TOTAL_BODY_LIMIT,
        "byte_budget_scope":"Shared bound on final source-response body reads through the wrapper, including partial reads and failed-read reservations; excludes headers/TLS and redirect/error bodies internally handled by urllib; not a total network-traffic bound",
        "body_budget_helper_sha256":sha(pathlib.Path(__file__).with_name("t52d_body_budget.py").read_bytes()),
        "source_byte_estimate":"projection 14213+8688*catalog_frames fits all233 prior T50D receipts; new612 byte sizes are unobserved before download",
        "outputs": "Metadata/hash/aggregate receipts only; no captions, source binaries or arrays exported.",
        "source_data_persisted": False, "artifact_upload": False, "cache_upload": False,
    }
    protocol_sha = write_json(a.out / "protocol.json", protocol)
    emit("T52D_PROTOCOL", protocol)
    started = time.monotonic()
    cpu0 = time.process_time()
    deadline = started + a.max_total_seconds
    from t41_temporal_downloads import HTTPSOnlyRedirectHandler
    body_budget = BodyBudget(TOTAL_BODY_LIMIT)
    bounded_opener = BudgetedOpener(build_opener(HTTPSOnlyRedirectHandler()).open, body_budget)
    downloads = downloader_class(requests_per_second=a.requests_per_second, max_attempts=4,
                                 timeout=45., max_elapsed=180.,
                                 opener=bounded_opener,
                                 reporter=lambda text: emit("T52D_TRANSPORT", {"event": text}))
    records = []
    with tempfile.TemporaryDirectory(prefix="t52d_private_") as tmp:
        private_dir = pathlib.Path(tmp)
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            for start in range(0, COUNT, 8):
                batch = plan["rows"][start:start + 8]
                tasks = [pool.submit(acquire_one, r, downloads, bridge.decode, data.check_data,
                                     private_dir, deadline) for r in batch]
                for task in tasks:
                    receipt = task.result()
                    records.append(receipt)
                    emit("T52D_RECEIPT", receipt)
                write_json(a.out / "receipts.json", records)
                write_json(a.out / "transport.json", downloads.snapshot() | body_budget.snapshot())
                emit("T52D_PROGRESS", {"receipts": len(records), "planned": COUNT,
                                        "decoded_validated": sum(r["status"] == "decoded_validated" for r in records)})
    # No persistent cache is claimed: source files have been deleted here.
    if len(records) != COUNT or [r["id"] for r in records] != [r["id"] for r in plan["rows"]]:
        raise ContractError("full_receipt_denominator_contract")
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss = int(usage.ru_maxrss * (1 if platform.system() == "Darwin" else 1024))
    summary = summarize(records, downloads.snapshot() | body_budget.snapshot(), time.monotonic() - started,
                        time.process_time() - cpu0, rss)
    summary["private_source_directory_removed"] = not private_dir.exists()
    summary["all_per_source_transient_files_removed"] = all(r["transient_source_removed"] for r in records)
    summary["memory_guard"] = memory_guard
    summary["T51_FIT_CAL_clip_overlap"] = 0
    summary["complete_frozen_612_source_coverage"] = summary["decoded_and_annotation_validated"] == COUNT
    summary["global_annotations_CSV_requested"] = False
    if not summary["private_source_directory_removed"]:
        raise ContractError("private_source_cleanup_failed")
    receipts_sha = write_json(a.out / "receipts.json", records)
    summary_sha = write_json(a.out / "summary.json", summary)
    emit("T52D_SUMMARY", summary)
    hashes = {name: sha((a.out / name).read_bytes()) for name in ("protocol.json", "receipts.json", "transport.json", "summary.json")}
    write_json(a.out / "SHA256SUMS.json", hashes)
    emit("T52D_HASHES", hashes)
    return 0 if summary["decoded_and_annotation_validated"] == COUNT else 2


if __name__ == "__main__":
    raise SystemExit(main())
