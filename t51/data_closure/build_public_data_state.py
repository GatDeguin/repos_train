"""Build a metadata-only T50D data closure; no acquisition, arrays or training.

Only the LSA64 ZIP's byte stream is hashed. ZIP members are never opened.
"""
import collections
import hashlib
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).resolve().parent


def read(p): return json.loads(p.read_bytes())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    audit = ROOT / "t50/cohort_audit"
    recovery = ROOT / "t50/transport_recovery"
    done = recovery / "completed"
    report, summary, delta = (read(done / n) for n in ("audit_report.json", "summary.json", "exposure_delta.json"))
    assert sha(done / "audit_report.json") == "fd4b3166cd5351c866fd27c9af99d8a7fa0062054fbb933e7a2e3574bce58c70"
    assert sha(done / "summary.json") == "a93e9a65edad9d2383f24a840697ff694e9e53c0276b4daba7bdf11fd5e1861b"
    assert sha(done / "receipts.json") == "3225ead5736e15031751f1fc024f4baa498dad4918cc5cd919ecf40157242825"
    assert summary["planned"] == summary["decoded_and_annotation_validated"] == 233
    catalog_path = audit / "input/catalog_lsat.json"
    assert sha(catalog_path) == "7c31b6ad5ee653caed1a221e26af16782eae6b4526ef6dfda1b2b1c285d53adc"
    catalog = read(catalog_path)
    by = {r["id"]: r for r in catalog["rows"]}
    fit = set(read(audit / "fit_catalog_acquisition_manifest.json")["ids"])
    cal = set(read(audit / "historical_calibration_recordings.json")["recordings"])
    ledger = read(audit / "clip_exposure_ledger.json")
    known = {i for i, v in ledger.items() if v["source_observed_by"]}
    known |= {r["id"] for r in read(done / "receipts.json") if r["source_bytes_received"]}
    unknown = sorted(fit - known)
    assert len(unknown) == delta["updated_fit_without_known_source_receipt"] == 612
    rows = []
    duration_counts = collections.Counter()
    for ident in unknown:
        r = by[ident]
        assert r["split"] == "train" and r["video_ref"] not in cal
        seconds = int(r["n_frames"]) / float(r["fps"])
        bucket = "below_1.3_seconds" if seconds < 1.3 else "1.3_to_20_seconds" if seconds <= 20 else "above_20_seconds"
        duration_counts[bucket] += 1
        rows.append({k: r[k] for k in ("id", "split", "video_ref", "start", "end", "fps", "n_frames", "pose_file")} |
                    {"native_seconds_from_metadata": seconds, "duration_stratum": bucket})
    t51_fit = {r["id"] for r in read(audit / "input/t41/fit_acquisition.json")}
    t51_cal = {r["id"] for r in read(audit / "input/t42_frozen/cal_acquisition.json")}
    t31_eligible = {r["id"] for r in read(audit / "input/t31/fit_acquisition.json")}
    assert len(t51_fit) == 4150 and len(t51_cal) == 144
    assert not set(unknown) & (t51_fit | t51_cal | t31_eligible)
    assert not set(unknown) & set(ledger)
    assert duration_counts == {"above_20_seconds": 510, "1.3_to_20_seconds": 96, "below_1.3_seconds": 6}
    next_plan = {
        "schema": 1, "purpose": "Frozen metadata manifest for a future native-duration TRAIN ingestion step; not an evaluation bank",
        "source_revision": catalog["revision"], "catalog_sha256": sha(catalog_path), "count": 612,
        "source_recordings": len({r["video_ref"] for r in rows}), "duration_strata": dict(duration_counts),
        "native_frame_count_from_metadata": sum(int(r["n_frames"]) for r in rows),
        "native_seconds_from_metadata": sum(r["native_seconds_from_metadata"] for r in rows),
        "maximum_native_seconds_from_metadata": max(r["native_seconds_from_metadata"] for r in rows),
        "T51_frozen_FIT_CAL_clip_overlap": 0, "T31_eligible_fit_clip_overlap": 0,
        "CAL_recording_overlap": 0, "DEV_TEST_clip_overlap": 0,
        "known_prior_requests_in_audited_ledger": 0, "history_complete": False,
        "new_signer_or_blind_recording_claim": False, "acquisition_executed_for_this_manifest": False,
        "next_step": "Native duration ingestion and explicit source masks, with all statuses retained. Verify private persistence before calling the expansion a reusable cache. Coordinate after T51; no duplicate acquisition or training.",
        "rows": rows,
    }
    dump("NEXT_FIT_612_METADATA_MANIFEST.json", next_plan)
    zip_path = ROOT / "t47/cache/LSA64_V62_RGB_3200_privado.zip"
    with zip_path.open("rb") as source:
        archive_sha = hashlib.file_digest(source, "sha256").hexdigest()
    assert archive_sha == "27cb2e8033f61816a41f110967808b1418a594516895e60932b0e6bafd7dc3b2"
    archive = {
        "filename": zip_path.name, "bytes": zip_path.stat().st_size, "sha256": archive_sha,
        "historical_consolidated_sample_count": 3200, "identity_matches_prior_backup": True,
        "verification_performed": "SHA256 of the ZIP byte stream only; no ZIP members or TEST arrays opened",
        "cache_private": True, "archive_redistributed_in_this_report": False,
        "durable_backup_status": "Previously recorded by the project; this check verifies local archive identity, not a new remote persistence operation",
    }
    source51 = ROOT / "t51/repo_files/tools/t51_direct_translation.py"
    assert sha(source51) == "9b0f510937d48eeafdca15301741bca24e38c6906359a52df5b78892b35d143f"
    sampling_path = ROOT / "t51/recovery/sampling_metadata.json"
    assert sha(sampling_path) == "2679c805c0ddc6157658c1a0d2bf9ec9384208d2cf2b7656791ed0a130b1211c"
    sampling = read(sampling_path)
    assert sampling["FIT"]["clips_below_5_unique_hz"] == 1446 and sampling["CAL"]["clips_below_5_unique_hz"] == 49
    t41_path = OUT / "T41_CADENCE_AGGREGATES.json"
    assert sha(t41_path) == "077c7559c7540238db7c7d90734f2cff0df7e735a4665f7d3baca4159bd80cb6"
    t41 = read(t41_path)
    source_hashes = {
        "catalog": sha(catalog_path), "annotation": catalog["source_annotation_sha256"],
        "T50D_producer_script": sha(recovery / "repo_files/tools/t50d_transport_recovery.py"),
        "T50D_plan": sha(recovery / "repo_files/tools/t50d_recovery_plan.json"),
        "T50D_audit_script": sha(recovery / "audit_completed_logs.py"),
        "T50D_audit_report": sha(done / "audit_report.json"),
        "T50D_exposure_delta": sha(done / "exposure_delta.json"),
        "T50D_log": report["job_log_sha256"],
        "T50D_producer_output": report["reconstructed_producer_hashes_verified"],
        "T51_producer_script": sha(source51),
        "T51_sampling_metadata": sha(sampling_path), "T41_aggregate_review": sha(t41_path),
        "next_612_metadata_manifest": sha(OUT / "NEXT_FIT_612_METADATA_MANIFEST.json"),
    }
    result = {
        "schema": 1, "scope": "Public metadata-only data closure; no caption/reference text, predictions, coordinates or corpus binaries",
        "source_revision": catalog["revision"], "hashes_sha256": source_hashes,
        "T50D": {
            "run_id": 47031100934, "job_id": 143995877262, "status": "completed", "conclusion": "success",
            "producer_commit": "d9f11979c95280b668dda36ff0a34568ab46a8a7",
            "requested": 233, "receipts": 233, "source_bytes_received": 233,
            "decoded_and_annotation_validated": 233, "unique_source_hashes": report["unique_source_hashes"],
            "source_bytes": summary["source_bytes_total"], "frames": summary["frames_decoded"],
            "wall_seconds": summary["wall_seconds"], "cpu_seconds": summary["cpu_seconds"],
            "peak_rss_bytes": summary["peak_rss_bytes"], "transport_attempts": summary["transport"]["request_attempts"],
            "transport_retries": summary["transport"]["retries"], "no_hand_clips": summary["no_hand_observed_among_decoded"],
            "training_performed": False, "new_training_admissions": 0, "semantic_improvement_measured": False,
            "source_data_persisted": False, "private_source_directory_removed": True,
            "global_annotations_CSV_requested": False, "TEST_geometry_or_caption_requested": False,
        },
        "LSA_T_data_state_after_T50D": {
            "catalog": {s: {"clips": sum(r["split"] == s for r in by.values()),
                             "recordings": len({r["video_ref"] for r in by.values() if r["split"] == s})}
                        for s in ("train", "dev", "test")},
            "known_TRAIN_source_receipt_clips_before": 5298, "known_TRAIN_source_receipt_clips_after": 5531,
            "TRAIN_without_known_source_receipt_after": 1216,
            "potential_FIT_catalog_excluding_CAL_recordings": 5949,
            "FIT_without_known_source_receipt_before": 845, "FIT_without_known_source_receipt_after": 612,
            "historical_CAL_recordings": 6, "catalog_clips_in_CAL_recordings": 798,
            "T31_transport_failed_ids_with_receipts_before": 48, "T31_transport_failed_ids_with_receipts_after": 281,
            "known_historical_training_admitted_clips_unchanged": 4209,
            "known_TRAIN_recordings_with_source_exposure": 51,
            "official_TEST_policy": "814 clips / 5 recordings excluded from fitting, model selection and pose acquisition in T50D/T51; not claimed historically blind",
            "nonempty_signer_identifiers": sum(bool(r.get("signer")) for r in by.values()),
            "history_complete": False, "new_blind_TRAIN_recording_available_in_audited_catalog": False,
            "known_receipts_are_not_persistent_cache_or_training_admission": True,
        },
        "T51_annotation_access_distinction": {
            "run_id": 47033788492, "producer_commit": "e5b82fc3a8f65728b4c029cc2554be23a82adb0a",
            "basis": "Published producer source and prelaunch review; T51 completion and metrics are outside this data closure",
            "complete_pinned_annotation_CSV_downloaded_and_parsed_by_code": True,
            "other_split_rows_materialized_before_allowlist_filter": True,
            "targets_used_by_code": "Explicit existing FIT 4150 / 43 recordings and CAL 144 / 6 recordings only",
            "DEV_TEST_geometry_or_acquisition_receipts_loaded_by_code": False,
            "DEV_TEST_targets_used_for_fitting_selection_generation_or_scoring_by_code": False,
            "historical_CAL_is_blind": False,
            "interpretation": "T50D does not access the global CSV. T51 does; claiming that DEV/TEST text bytes are never read by T51 would be inaccurate. This is not a claim that earlier project stages never accessed the global CSV.",
        },
        "LSA64_private_cache": archive,
        "next_independent_data_intervention": {
            "decision_status": "Deferred pending completed T51 results; physical16 is not an automatic next attack or a demonstrated semantic improvement",
            "sampling_limit_measured": {
                "FIT_below_5_unique_hz": 1446, "FIT_denominator": 4150,
                "CAL_below_5_unique_hz": 49, "CAL_denominator": 144,
                "metadata_checks_in_existing_diagnostic": sampling["FIT"]["metadata_checks"] + sampling["CAL"]["metadata_checks"],
                "semantic_damage_measured_by_sampling_diagnostic": False,
            },
            "T41_counterevidence": {
                "seed_present": 411204, "other_seeds_reviewed": False,
                "strict_fixed48": 36, "strict_physical16": 35, "DEV_pair_denominator": 119,
                "physical16_reversed_strict": 40,
                "visual_fit_time_ratio_physical16_to_fixed48": t41["derived"]["physical16_to_fixed48_visual_fit_time_ratio"],
                "conclusion": "No absolute strict improvement in preserved T41 seed; larger nuisance gap mainly came from nuisance regression",
            },
            "conditional_hypothesis": "Only if T51 results justify a temporal representation bottleneck: test fixed physical cadence, variable length and valid-time masks in the ordered decoder with matched examples, tokenizer, initialization, schedules and controls. Require absolute generation gain; do not tune on T41 DEV.",
            "component_implemented": False, "T52_started": False,
            "future_expansion_manifest_metadata": {k: v for k, v in next_plan.items() if k != "rows"},
        },
        "actions_during_this_closure": {"new_corpus_acquisition": False, "training": False, "inference": False,
                                        "GitHub_mutation": False, "TEST_arrays_opened": False},
    }
    assert result["LSA_T_data_state_after_T50D"]["catalog"]["test"] == {"clips": 814, "recordings": 5}
    assert result["LSA_T_data_state_after_T50D"]["nonempty_signer_identifiers"] == 0
    dump("T50D_DATA_STATE.json", result)
    print(json.dumps({"result": "metadata closure generated", "T50D": "233/233 verified", "unknown_FIT": 612,
                      "next_duration_strata": duration_counts, "LSA64_zip_sha256": archive_sha,
                      "output_summary_sha256": sha(OUT / "T50D_DATA_STATE.json"),
                      "next_manifest_sha256": source_hashes["next_612_metadata_manifest"]}, sort_keys=True))


if __name__ == "__main__": main()
