"""Reconstruct T50D JSON files from immutable completed job logs and audit metadata.

No network, corpus arrays, captions, training or inference. Source-array checks
are runner-reported and content-hashed; they cannot be repeated without sources.
"""
import argparse
import collections
import hashlib
import json
import math
import pathlib
import re
import statistics

RUN = 47031100934
JOB = 143995877262
COMMIT = "d9f11979c95280b668dda36ff0a34568ab46a8a7"
TREE = "057dfb4608cfa02589b2965a36f4b96ad0337b97"
PLAN_SHA = "968687ddcad6528a8f8253f22dfa152b05cbe90d3e1d6878491cfbf17c175354"
SCRIPT_SHA = "e75c8a1cb6b76ec362d3d34cd39089d71e37dfad0f3f8da9b65f4c89f0006375"
REV = "2d50746aac2d6640a5d955e26264424b93401a28"


def sha(raw): return hashlib.sha256(raw).hexdigest()
def canonical(obj): return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8") + b"\n"
def read(path): return json.loads(path.read_bytes())
def valid_hash(value): return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def main():
    p = argparse.ArgumentParser()
    base = pathlib.Path(__file__).resolve().parent
    p.add_argument("--out", type=pathlib.Path, default=base / "completed")
    p.add_argument("--plan", type=pathlib.Path, default=base / "repo_files/tools/t50d_recovery_plan.json")
    p.add_argument("--prior-audit", type=pathlib.Path, default=base.parent / "cohort_audit")
    a = p.parse_args(); out = a.out
    raw = (out / "job.log").read_bytes()
    logs = raw.decode("utf-8", errors="strict")
    assert "\ufffd" not in logs, "decoded log contains Unicode replacement characters"
    run = read(out / "run_final.json"); job = read(out / "job_final.json")
    artifacts = read(out / "artifact_listing.json")
    assert artifacts["artifacts"] == []
    assert run["id"] == RUN and job["id"] == JOB and job["run_id"] == RUN
    assert run["head_sha"] == COMMIT
    # The connector's job summary omits head_sha; bind it to this exact run_id.
    if "head_sha" in job:
        assert job["head_sha"] == COMMIT
    assert run["head_commit"]["tree_id"] == TREE
    assert run["status"] == job["status"] == "completed"
    assert run["run_attempt"] == 1 and run["head_branch"] == "lsat-t50d-transport-recovery"
    plan_bytes = a.plan.read_bytes(); assert sha(plan_bytes) == PLAN_SHA
    plan = json.loads(plan_bytes); expected = {r["id"]: r for r in plan["rows"]}
    assert len(expected) == 233 and plan["expected_count"] == 233
    found = collections.defaultdict(list)
    pattern = re.compile(r"(?<![A-Za-z0-9_])T50D_(PROTOCOL|RECEIPT|SUMMARY|HASHES) (\{.*\})$")
    for n, line in enumerate(logs.splitlines(), 1):
        match = pattern.search(line)
        if match:
            found[match.group(1)].append((n, json.loads(match.group(2))))
    for label in ("PROTOCOL", "SUMMARY", "HASHES"):
        assert len(found[label]) == 1, (label, len(found[label]))
    protocol, summary, hashes = (found[k][0][1] for k in ("PROTOCOL", "SUMMARY", "HASHES"))
    receipts = [value for _, value in found["RECEIPT"]]
    assert len(receipts) == 233
    assert [r["id"] for r in receipts] == list(expected)
    assert len({r["id"] for r in receipts}) == 233
    objects = {"protocol.json": protocol, "receipts.json": receipts,
               "transport.json": summary["transport"], "summary.json": summary}
    assert set(hashes) == set(objects)
    reconstructed = {name: canonical(value) for name, value in objects.items()}
    for name, data in reconstructed.items():
        assert valid_hash(hashes[name]) and sha(data) == hashes[name], name
    assert protocol["plan_sha256"] == PLAN_SHA and protocol["script_sha256"] == SCRIPT_SHA
    assert protocol["source_helper_sha256"] == plan["source_helper_sha256"]
    assert protocol["source_revision"] == REV and protocol["planned"] == 233
    assert protocol["dependencies"] == {"numpy": "2.3.5", "pose-format": "0.15.0"}
    assert protocol["python"].startswith("3.13.")
    assert protocol["workers"] == 2 and protocol["requests_per_second"] == 2
    assert not any(protocol[k] for k in ("quality_filter_applied", "source_data_persisted", "artifact_upload", "cache_upload"))
    allowed_receipt = {"id", "recording", "split", "annotation_frames", "annotation_fps", "source_revision",
                       "source_bytes_received", "binary_validated", "decoded", "attempts", "source_sha256",
                       "observed_frames", "observed_fps", "source_data_persisted", "source_bytes", "decoded_diagnostics",
                       "frame_count_matches", "fps_matches", "status", "elapsed_seconds", "error_type", "error_code",
                       "error_message_sha256", "http_status"}
    allowed_diag = {"frames", "fps", "source_dimensions", "shape_xy", "shape_face_xy", "mask_statistics",
                    "frames_any_hand", "no_hand_observed", "no_geometry_observed", "finite_and_masked_zero_contract",
                    "array_sha256", "quality_filter_applied"}
    array_names = {"xy", "mask", "confidence", "z_source", "z_mask", "face_xy", "face_mask",
                   "face_confidence", "face_z_source", "face_z_mask", "source_dimensions"}
    by_recording = collections.defaultdict(list)
    for r in receipts:
        assert set(r) <= allowed_receipt, r["id"]
        metadata = expected[r["id"]]
        assert r["split"] == metadata["split"] == "train"
        assert r["recording"] == metadata["video_ref"]
        assert r["recording"] not in plan["historical_calibration_recordings"]
        assert r["annotation_frames"] == int(metadata["n_frames"])
        assert r["annotation_fps"] == float(metadata["fps"])
        assert r["source_revision"] == REV and r["source_data_persisted"] is False
        assert math.isfinite(r["elapsed_seconds"]) and r["elapsed_seconds"] >= 0
        if r["source_bytes_received"]:
            assert valid_hash(r["source_sha256"])
            assert 0 < r["source_bytes"] <= 40 * 1024 * 1024
            assert isinstance(r["attempts"], int) and 1 <= r["attempts"] <= 4
        else:
            assert r["source_sha256"] is None and r["attempts"] is None
            assert r["observed_frames"] is None and r["observed_fps"] is None
            assert r["decoded"] is False and "decoded_diagnostics" not in r
        if r["decoded"]:
            d = r["decoded_diagnostics"]
            assert set(d) == allowed_diag
            n = d["frames"]
            assert isinstance(n, int) and n > 0
            assert d["shape_xy"] == [n, 75, 2] and d["shape_face_xy"] == [n, 468, 2]
            assert r["observed_frames"] == n and r["observed_fps"] == d["fps"]
            assert math.isfinite(d["fps"]) and d["fps"] > 0
            assert len(d["source_dimensions"]) == 2 and all(math.isfinite(v) and v > 0 for v in d["source_dimensions"])
            assert d["finite_and_masked_zero_contract"] is True and d["quality_filter_applied"] is False
            assert set(d["array_sha256"]) == array_names and all(valid_hash(v) for v in d["array_sha256"].values())
            assert set(d["mask_statistics"]) == {"body", "left_hand", "right_hand", "face"}
            for key, points in (("body", 33), ("left_hand", 21), ("right_hand", 21), ("face", 468)):
                stats = d["mask_statistics"][key]
                assert set(stats) == {"valid_points", "total_points", "frames_any_point", "frames_all_points"}
                assert all(isinstance(value, int) for value in stats.values())
                assert stats["total_points"] == n * points
                assert 0 <= stats["valid_points"] <= stats["total_points"]
                assert 0 <= stats["frames_all_points"] <= stats["frames_any_point"] <= n
            left = d["mask_statistics"]["left_hand"]["frames_any_point"]
            right = d["mask_statistics"]["right_hand"]["frames_any_point"]
            assert max(left, right) <= d["frames_any_hand"] <= min(n, left + right)
            assert d["no_hand_observed"] == (d["frames_any_hand"] == 0)
            assert r["frame_count_matches"] == (n == r["annotation_frames"])
            assert r["fps_matches"] == (abs(d["fps"] - r["annotation_fps"]) <= .05)
        else:
            assert r["observed_frames"] is None and r["observed_fps"] is None
        if r["status"] == "decoded_validated":
            assert all(r[k] for k in ("source_bytes_received", "binary_validated", "decoded", "frame_count_matches", "fps_matches"))
        by_recording[r["recording"]].append(r)
    received = [r for r in receipts if r["source_bytes_received"]]
    decoded = [r for r in receipts if r["decoded"]]
    validated = [r for r in receipts if r["status"] == "decoded_validated"]
    independently_recomputed = {
        "planned": 233, "receipts": len(receipts), "source_bytes_received": len(received),
        "source_bytes_total": sum(r["source_bytes"] for r in received), "decoded": len(decoded),
        "decoded_and_annotation_validated": len(validated), "not_fully_validated": 233 - len(validated),
        "statuses": dict(collections.Counter(r["status"] for r in receipts)),
        "frames_decoded": sum(r["observed_frames"] for r in decoded),
        "no_hand_observed_among_decoded": sum(r["decoded_diagnostics"]["no_hand_observed"] for r in decoded),
        "by_recording": {ep: {"planned": len(v), "source_bytes_received": sum(r["source_bytes_received"] for r in v),
                               "decoded_validated": sum(r["status"] == "decoded_validated" for r in v)} for ep, v in sorted(by_recording.items())},
    }
    assert all(summary[k] == v for k, v in independently_recomputed.items())
    assert summary["private_source_directory_removed"] is True
    assert not any(summary[k] for k in ("quality_filter_applied", "source_data_persisted", "corpus_cache_completed",
                                       "new_signers_claimed", "model_training_performed", "model_inference_performed",
                                       "DEV_or_TEST_pose_or_text_requested", "caption_requested"))
    assert summary["transport"]["successful_downloads"] == len(received)
    if len(validated) == 233:
        assert run["conclusion"] == job["conclusion"] == "success"
    else:
        assert run["conclusion"] == job["conclusion"] == "failure"
    unique_sources = collections.defaultdict(list)
    for r in received: unique_sources[r["source_sha256"]].append(r["id"])
    for name, data in reconstructed.items(): (out / name).write_bytes(data)
    (out / "producer_SHA256SUMS.json").write_bytes(canonical(hashes))
    report = {
        "run_id": RUN, "job_id": JOB, "producer_commit": COMMIT, "producer_tree": TREE,
        "run_url": f"https://github.com/GatDeguin/repos_train/actions/runs/{RUN}",
        "job_url": f"https://github.com/GatDeguin/repos_train/actions/runs/{RUN}/job/{JOB}",
        "run_status": run["status"], "run_conclusion": run["conclusion"], "job_conclusion": job["conclusion"],
        "job_log_utf8_bytes": len(raw), "job_log_sha256": sha(raw), "log_unicode_replacement_characters": 0,
        "log_representation": "Exact UTF-8 encoding of decoded text returned by the GitHub job-log connector, with no newline normalization or extra newline. Original wire encoding is not separately attested.",
        "reconstructed_producer_hashes_verified": hashes,
        "receipt_denominator": 233, "exact_plan_ids_order_and_metadata": True,
        "recording_CAL_DEV_TEST_overlap": 0, "metadata_schema_contains_no_corpus_arrays_or_captions": True,
        "github_artifacts_found": len(artifacts["artifacts"]),
        "unique_source_hashes": len(unique_sources),
        "duplicate_source_hash_groups": {h: ids for h, ids in unique_sources.items() if len(ids) > 1},
        "recomputed_summary": independently_recomputed,
        "source_fps_counts": dict(collections.Counter(str(r["observed_fps"]) for r in decoded)),
        "array_validation_scope": "Real source arrays were decoded and validated inside the producer runner. This local replay verifies recorded contracts, metadata coherence and hashes, not the deleted arrays themselves.",
        "source_data_persisted": False, "model_semantic_improvement_measured": False,
        "wall_seconds_producer_reported": summary["wall_seconds"], "cpu_seconds_producer_reported": summary["cpu_seconds"],
        "peak_rss_bytes_producer_reported": summary["peak_rss_bytes"],
        "receipt_latency_seconds": {"min": min(r["elapsed_seconds"] for r in receipts),
                                    "median": statistics.median(r["elapsed_seconds"] for r in receipts),
                                    "mean": statistics.mean(r["elapsed_seconds"] for r in receipts),
                                    "max": max(r["elapsed_seconds"] for r in receipts)},
    }
    (out / "audit_report.json").write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    def dump(name, value):
        (out / name).write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    diagnostics = [r["decoded_diagnostics"] for r in decoded]
    total_frames = sum(d["frames"] for d in diagnostics)
    components = {key: {field: sum(d["mask_statistics"][key][field] for d in diagnostics)
                        for field in ("valid_points", "total_points", "frames_any_point", "frames_all_points")}
                  for key in ("body", "left_hand", "right_hand", "face")}
    for stats in components.values():
        stats["point_coverage"] = stats["valid_points"] / stats["total_points"] if stats["total_points"] else None
        stats["frame_any_point_coverage"] = stats["frames_any_point"] / total_frames if total_frames else None
    hand_any = sum(d["frames_any_hand"] for d in diagnostics)
    no_hand = [{"id": r["id"], "frames": r["observed_frames"],
                "no_geometry_observed": r["decoded_diagnostics"]["no_geometry_observed"],
                "mask_statistics": r["decoded_diagnostics"]["mask_statistics"], "source_sha256": r["source_sha256"]}
               for r in decoded if r["decoded_diagnostics"]["no_hand_observed"]]
    dump("source_availability_diagnostics.json", {
        "source_frames": total_frames, "frames_any_hand": hand_any,
        "frames_both_hands": components["left_hand"]["frames_any_point"] + components["right_hand"]["frames_any_point"] - hand_any,
        "any_hand_frame_coverage": hand_any / total_frames if total_frames else None,
        "components": components, "no_hand_clips": no_hand,
        "interpretation": "Source-decoder availability diagnostics only, not class accuracy or semantic fidelity. No quality threshold was used to remove receipts.",
    })
    prior = read(a.prior_audit / "exposure_summary.json")
    ledger = read(a.prior_audit / "clip_exposure_ledger.json")
    transport_plan = read(a.prior_audit / "transport429_recovery_ids.json")
    new = {r["id"] for r in received}
    assert set(expected) == set(transport_plan["without_source_receipt"])
    assert all(not ledger[i]["source_observed_by"] for i in new)
    prior_known = {i for i, v in ledger.items() if v["split"] == "train" and v["source_observed_by"]}
    updated = prior_known | new
    dump("exposure_delta.json", {
        "scope": "Observed-source receipt ledger, not persistent geometry cache or training admission",
        "prior_summary_sha256": sha((a.prior_audit / "exposure_summary.json").read_bytes()),
        "new_receipts_sha256": hashes["receipts.json"], "newly_recorded_source_ids": sorted(new),
        "new_source_count": len(new), "prior_train_known_source_receipts": prior["known_train_source_observed_clips"],
        "updated_train_known_source_receipts": len(updated), "train_catalog_total": 6747,
        "updated_train_without_known_source_receipt": 6747 - len(updated),
        "prior_fit_without_known_source_receipt": prior["fit_no_known_source_receipt"],
        "updated_fit_without_known_source_receipt": prior["fit_no_known_source_receipt"] - len(new),
        "T31_281_transport_ids_now_with_known_source_receipts": len(set(transport_plan["ids"]) & updated),
        "T31_281_transport_ids_remaining_without_receipts": len(set(transport_plan["ids"]) - updated),
        "known_training_admitted_clips_unchanged": prior["known_train_training_admitted_clips"],
        "train_recordings_observed_unchanged": 51, "new_blind_recording_or_signer_claim": False,
        "source_arrays_persisted_by_T50D": False, "exposure_history_complete": False,
    })
    print(json.dumps({k: v for k, v in report.items() if k not in ("recomputed_summary", "duplicate_source_hash_groups")}, ensure_ascii=False))


if __name__ == "__main__": main()
