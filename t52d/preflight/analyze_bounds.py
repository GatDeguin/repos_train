"""Metadata-only T52D bounds audit; no network, pose bytes, arrays or captions.

Input receipts describe previously measured T50D sources. Projections below
are deliberately distinguished from observations of the still-unread 612 files.
"""
from pathlib import Path
import collections
import hashlib
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
MANIFEST = ROOT / "t51/data_closure/NEXT_FIT_612_METADATA_MANIFEST.json"
CATALOG = ROOT / "t50/cohort_audit/input/catalog_lsat.json"
RECEIPTS = ROOT / "t50/transport_recovery/completed/receipts.json"
SUMMARY = ROOT / "t50/transport_recovery/completed/summary.json"
PINS = {
    MANIFEST: "498fa20d562e224e24e9449dfc0e029d13914428e1e7e6b74e202e113cd957fb",
    CATALOG: "7c31b6ad5ee653caed1a221e26af16782eae6b4526ef6dfda1b2b1c285d53adc",
    RECEIPTS: "3225ead5736e15031751f1fc024f4baa498dad4918cc5cd919ecf40157242825",
    SUMMARY: "a93e9a65edad9d2383f24a840697ff694e9e53c0276b4daba7bdf11fd5e1861b",
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def stats(values):
    return {"count": len(values), "sum": sum(values), "minimum": min(values),
            "p50": float(np.quantile(values, .5)), "p90": float(np.quantile(values, .9)),
            "p95": float(np.quantile(values, .95)), "p99": float(np.quantile(values, .99)),
            "maximum": max(values), "quantile_method": "numpy linear"}


def main():
    inputs = {}
    for path, expected in PINS.items():
        raw = path.read_bytes()
        if sha(raw) != expected:
            raise ValueError("pinned metadata mismatch: " + str(path.relative_to(ROOT)))
        inputs[path] = json.loads(raw)
    manifest, catalog, receipts, summary = (inputs[p] for p in (MANIFEST, CATALOG, RECEIPTS, SUMMARY))
    rows = manifest["rows"]
    by_id = {row["id"]: row for row in catalog["rows"]}
    assert len(rows) == len({r["id"] for r in rows}) == manifest["count"] == 612
    assert len(by_id) == 8459 and len(receipts) == 233
    assert catalog["revision"] == manifest["source_revision"] == "2d50746aac2d6640a5d955e26264424b93401a28"
    common_fields = ("id", "split", "video_ref", "start", "end", "fps", "n_frames", "pose_file")
    for row in rows:
        assert row["split"] == by_id[row["id"]]["split"] == "train"
        assert all(row[k] == by_id[row["id"]][k] for k in common_fields)
        assert math.isclose(row["native_seconds_from_metadata"], int(row["n_frames"])/float(row["fps"]), abs_tol=1e-9)
    assert not ({r["id"] for r in rows} & {r["id"] for r in receipts})
    assert all(r["status"] == "decoded_validated" and r["decoded"] and r["source_bytes_received"] for r in receipts)
    assert all(r["observed_frames"] == r["annotation_frames"] for r in receipts)

    bytes_per_frame = 543 * (3+1) * 4  # xyz and confidence float32, empirical corroboration below.
    residuals = collections.Counter(r["source_bytes"]-bytes_per_frame*r["observed_frames"] for r in receipts)
    assert residuals == {14213: 233}
    header = 14213
    frames = [int(r["n_frames"]) for r in rows]
    durations = [r["native_seconds_from_metadata"] for r in rows]
    predicted = [header+bytes_per_frame*n for n in frames]
    # Optional more precise per-source bounds; no duration or quality exclusion.
    bounded = [max(1024*1024, math.ceil(1.25*n/65536)*65536) for n in predicted]
    hard_max = 32*1024*1024
    assert max(bounded) < hard_max
    logical_per_frame = 543*(8+1+4+4+1)  # xy,mask,confidence,z,zmask.
    # Face slices retain the original 543-point arrays; 75-point body/hand
    # advanced-index copies add storage. This is not peak RSS.
    retained_per_frame = (543+75)*(8+1+4+4+1)
    code_files = [ROOT/"t50/active_t49/source/tools"/name for name in
                  ("lsat_pose_bridge.py", "t41_temporal_downloads.py", "train_data.py")]
    report = {
        "schema": 1, "stage": "T52D_preflight_metadata_bounds", "network_calls": 0,
        "source_bytes_or_arrays_opened": False, "caption_opened": False,
        "input_sha256": {str(p.relative_to(ROOT)): h for p,h in PINS.items()},
        "inspected_code_sha256": {str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in code_files},
        "manifest": {"count": len(rows), "official_TRAIN": len(rows),
            "recordings": len({r["video_ref"] for r in rows}),
            "duration_strata": dict(collections.Counter(r["duration_stratum"] for r in rows)),
            "fps_counts": dict(collections.Counter(r["fps"] for r in rows)),
            "native_frames": stats(frames), "native_seconds": stats(durations),
            "metadata_equal_to_catalog": True, "overlap_with_T50D_233": 0,
            "catalog_has_source_size_field": False,
            "manifest_reports_T51_FIT_CAL_overlap": manifest["T51_frozen_FIT_CAL_clip_overlap"],
            "manifest_reports_CAL_recording_overlap": manifest["CAL_recording_overlap"],
            "manifest_reports_DEV_TEST_overlap": manifest["DEV_TEST_clip_overlap"],
            "history_complete": manifest["history_complete"], "new_signer_or_blind_bank_claim": False},
        "measured_T50D_calibration": {"sources": len(receipts),
            "recordings": len({r["recording"] for r in receipts}),
            "bytes_per_frame": bytes_per_frame, "constant_header_bytes": header,
            "exact_formula_matches": 233, "maximum_absolute_residual_bytes": 0,
            "observed_frames": stats([r["observed_frames"] for r in receipts]),
            "observed_source_bytes": stats([r["source_bytes"] for r in receipts]),
            "wall_seconds": summary["wall_seconds"], "cpu_seconds": summary["cpu_seconds"],
            "peak_rss_bytes": summary["peak_rss_bytes"], "retries": summary["transport"]["retries"]},
        "projection_not_measurement_of_612": {
            "formula": "14213 + 8688 * catalog_n_frames",
            "scope": "Exact on the 233 observed T50D files from three recordings; extrapolated to 612 unrequested files in 43 recordings. No Content-Length is present in the catalog.",
            "source_bytes": stats(predicted), "source_GiB_total": sum(predicted)/2**30,
            "maximum_source_MiB": max(predicted)/2**20,
            "linear_CPU_seconds_from_T50D_not_a_guarantee": summary["cpu_seconds"]*sum(frames)/summary["frames_decoded"]},
        "recommended_bounds": {"workers": 2, "maximum_request_starts_per_second": 2.,
            "max_attempts_per_source": 4, "per_response_hard_ceiling_bytes": hard_max,
            "hard_ceiling_margin_over_largest_projection": hard_max/max(predicted)-1.,
            "optional_per_row_limit": "max(1MiB, ceil(1.25*predicted_bytes/64KiB)*64KiB), never above32MiB",
            "optional_limits": stats(bounded),
            "all_response_body_reads_4_attempts_per_row_upper_bytes": 4*sum(x+1 for x in bounded),
            "all_response_body_reads_fixed32MiB_4_attempts_upper_bytes": 4*len(rows)*(hard_max+1),
            "smaller_total_budget_requires_per_read_retry_aware_meter": True,
            "selected_total_body_budget_bytes_by_parent": 8_000_000_000,
            "selected_meter_contract": "Injectable PacedDownloader opener wrapper meters reads of final source response bodies, including partial reads and retries. Reserve bytes before each read of at most 1 MiB; successful reads reconcile the reservation to bytes actually returned, while read errors retain their reservation. Successful sources are not charged 32 MiB each. Redirect/error response bodies managed internally by urllib are outside this meter.",
            "budget_semantics": "The 8,000,000,000-byte budget bounds metered final-source response body reads/reservations, including partial reads and retries; it is not a bound on total network traffic. It excludes redirect/error response bodies handled internally by urllib, HTTP headers and TLS overhead. Aggregate successful receipt bytes alone would not account for failed or partial metered reads.",
            "nominal_request_spacing_floor_seconds": (len(rows)-1)/2.,
            "suggested_new_task_scheduling_budget_seconds": 1200,
            "suggested_workflow_timeout_minutes": 30,
            "wall_limit_semantics": "Existing tasks may consume their remaining180s retry window plus decoder/cleanup overhead; timeout is a final runner bound, not a completion promise."},
        "memory_and_disk": {
            "logical_output_array_bytes_per_frame": logical_per_frame,
            "logical_output_array_max_bytes_one_source": max(frames)*logical_per_frame+8,
            "decoder_output_backing_estimate_bytes_per_frame": retained_per_frame,
            "decoder_output_backing_estimate_max_two_workers_bytes": 2*(max(frames)*retained_per_frame+8),
            "two_workers_raw_body_ceiling_bytes": 2*(hard_max+1),
            "memory_not_RSS": "These are logical/buffer calculations from decoder source, not measured T52D peak RSS. Pose.read data/masks, intermediate NumPy expressions, hashing copies, Python/runtime and allocator retention add memory.",
            "conservative_working_memory_reservation_bytes": 2*2**30,
            "selected_process_limit_by_parent": "Linux RLIMIT_AS 2GiB, OMP/BLAS1; this limits virtual address space, not RSS. Parent implementation pending review.",
            "limit_not_measured_or_executed_in_this_audit": True,
            "recommendation": "Two workers; no stacked cross-source arrays; release decoded/raw per source; delete each transient .pose in finally instead of accumulating the whole cohort.",
            "temporary_pose_disk_ceiling_if_deleted_per_source_bytes": 2*hard_max,
            "source_arrays_persisted": False,
            "parser_limit": "A byte bound alone does not prove an allocation bound for malformed internal frame counts. Validate declared layout/frame metadata before large allocation or use an OS process memory limit if a hard memory guarantee is required."},
        "no_duration_or_quality_filter": True,
        "next_step": "Parent reviews limits and implements acquisition; this audit neither requests a source nor authorizes promotion."
    }
    (OUT/"bounds_analysis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    print(json.dumps({"sources":len(rows), "estimated_source_bytes":sum(predicted),
                      "largest_estimated_source_bytes":max(predicted),
                      "recommended_max_bytes":hard_max,
                      "report_sha256":sha((OUT/"bounds_analysis.json").read_bytes())},sort_keys=True))


if __name__ == "__main__":
    main()
