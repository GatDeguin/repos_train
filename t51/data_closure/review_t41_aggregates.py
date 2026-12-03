"""Read only preserved T41 aggregate reports; no tensors, references or inference."""
import hashlib
import json
import pathlib
import re
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).resolve().parent


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    path = ROOT / "t50/cohort_audit/input/t50_t41_cohort_source.zip"
    expected_zip = "e525d1906dc0d27877e189661e44a0cb592a84194ea8424b8abaff6cfb28fc05"
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == expected_zip
    source_hashes = {}
    with zipfile.ZipFile(path) as z:
        hashes = json.loads(z.read("SHA256SUMS.json"))
        def raw(name):
            b = z.read(name)
            assert hashlib.sha256(b).hexdigest() == hashes[name]
            source_hashes[name] = hashes[name]
            return b
        summary = json.loads(raw("summary.json"))
        comparison = json.loads(raw("comparison.json"))
        protocol = json.loads(raw("protocol.json"))
        assert summary["seeds"] == protocol["seeds"] == [411204]
        conditions = {}
        for view in ("fixed48", "physical16"):
            for kind in ("original", "reverse", "shuffle", "static", "zero"):
                name = f"s411204_{view}_visual_{kind}_dev.json"
                text = raw(name).decode("utf-8")
                match = re.search(r'"summary"\s*:\s*', text)
                assert match
                # Decode only the aggregate object; do not parse per-example rows.
                aggregate, _ = json.JSONDecoder().raw_decode(text, match.end())
                assert aggregate["pairs"] == 119 and aggregate["clips"] == 238
                conditions[f"{view}/{kind}"] = aggregate
        frozen = {}
        for view in ("fixed48", "physical16"):
            for arm in ("visual", "nuisance"):
                obj = json.loads(raw(f"s411204_{view}_{arm}_frozen.json"))
                chosen = next(row for row in obj["history"] if row["epoch"] == obj["best_epoch"])
                frozen[f"{view}/{arm}"] = {k: obj[k] for k in ("best_epoch", "fit_seconds", "processed_training_frames", "schedule_sha256", "sha256")}
                frozen[f"{view}/{arm}"]["selected_CAL_aggregate"] = chosen
    table = comparison["411204"]["table"]
    a, b = table["fixed48_visual"], table["physical16_visual"]
    assert conditions["fixed48/original"] == a and conditions["physical16/original"] == b
    assert frozen["fixed48/visual"]["schedule_sha256"] == frozen["physical16/visual"]["schedule_sha256"]
    result = {
        "scope": "Aggregate-only review of the preserved third-seed T41 artifact, not all T41 runs",
        "run_id": 47000420051, "artifact_id": 15672840192, "artifact_sha256": expected_zip,
        "run_url": "https://github.com/GatDeguin/repos_train/actions/runs/47000420051",
        "seeds_present": [411204], "other_seeds_reviewed": False, "entry_sha256_verified": source_hashes,
        "FIT_clips": 4150, "CAL_clips": 144, "DEV_clips": 238, "DEV_pairs": 119,
        "DEV_recordings": len(comparison["411204"]["by_episode"]),
        "protocol": protocol, "sampling": summary["sampling"], "comparison": comparison["411204"],
        "visual_condition_aggregates": conditions, "frozen_training_aggregates": frozen,
        "frequency_prior_aggregate": summary["frequency"],
        "derived": {
            "strict_count_delta_physical16_minus_fixed48": b["strict"] - a["strict"],
            "strict_rate_delta_percentage_points": 100 * (b["strict"] - a["strict"]) / 119,
            "macro_strict_delta_percentage_points": 100 * (b["macro_strict"] - a["macro_strict"]),
            "strict_gap_to_trained_nuisance_fixed48": a["strict"] - table["fixed48_trained_nuisance"]["strict"],
            "strict_gap_to_trained_nuisance_physical16": b["strict"] - table["physical16_trained_nuisance"]["strict"],
            "original_strict_minus_reversed_fixed48": a["strict"] - conditions["fixed48/reverse"]["strict"],
            "original_strict_minus_reversed_physical16": b["strict"] - conditions["physical16/reverse"]["strict"],
            "physical16_to_fixed48_visual_fit_time_ratio": frozen["physical16/visual"]["fit_seconds"] / frozen["fixed48/visual"]["fit_seconds"],
            "physical16_to_fixed48_processed_training_frames_ratio": frozen["physical16/visual"]["processed_training_frames"] / frozen["fixed48/visual"]["processed_training_frames"],
            "recordings_with_strict_improvement": sum(r["strict_difference"] > 0 for r in comparison["411204"]["by_episode"]),
            "recordings_with_strict_regression": sum(r["strict_difference"] < 0 for r in comparison["411204"]["by_episode"]),
            "recordings_with_strict_tie": sum(r["strict_difference"] == 0 for r in comparison["411204"]["by_episode"]),
        },
        "conclusion": "Physical16 preserved more frames but did not improve absolute strict association in this preserved seed. A larger gap to nuisance mainly reflects a weaker nuisance model. No translation/ordered semantic benefit established.",
        "conditional_transfer_hypothesis": "Test physical cadence in the direct ordered decoder using matched tokenizer, examples, initialization, schedules and controls. New justification is T51's measured temporal undersampling plus a different sequence objective, not a claimed T41 semantic win. Wait for T51 results before deciding to implement.",
        "read_tensor_or_pose_entries": False, "TEST_arrays_or_targets_read": False,
        "new_inference_or_training": False, "T52_implemented": False,
    }
    dump("T41_CADENCE_AGGREGATES.json", result)
    print(json.dumps({"seed": 411204, "strict_fixed48": a["strict"], "strict_physical16": b["strict"],
                      "derived": result["derived"], "aggregate_entry_hashes_verified": len(source_hashes)}, sort_keys=True))


if __name__ == "__main__": main()
