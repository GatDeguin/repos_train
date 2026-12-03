"""Write caption-free T52 closure aggregates from the completed frozen audit."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
RECOVERY = WORKSPACE / "t52/recovery"
AUDIT_SHA = "7552bc1fb7df95bd1709c88a1d9b0df13a27c8d1845dc10baa9fb9e56257edf9"
PREPARED_SHA = "5ba3e826e7ea9fd832a8ac31db5061cb0462972eb4c8cc8eaa212c6f62eda35b"
ZIP_SHA = "3907e9afd35005ff5a99e70a64bfa594e73a25f6a73671186d7383121b442590"
LOG_SHA = "f921e25476dd80ac362e07e7f90a73e04d2d8976dd8188a95672cecd27b360a7"
COMMIT = "0362510b6bc07471b1bec4161e3aef3bb889c45d"
RUN, JOB = 47039823279, 144025057087


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(name, value):
    path = HERE / name
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return {"bytes": path.stat().st_size, "sha256": sha(path)}


def api(name):
    value = read(RECOVERY / name)
    assert value.get("isError") is False
    value = value["structuredContent"]
    if isinstance(value.get("content"), str):
        value = json.loads(value["content"])
    return value


def main():
    assert sha(HERE / "completed_t52_audit.json") == AUDIT_SHA
    assert sha(HERE / "PREPARED_SHA256SUMS.json") == PREPARED_SHA
    prepared = read(HERE / "PREPARED_SHA256SUMS.json")
    for name, entry in prepared["files"].items():
        assert sha(HERE / name) == entry["sha256"] and (HERE / name).stat().st_size == entry["bytes"]
    data = read(HERE / "completed_t52_audit.json")
    train = data["training_contract_audit"]
    assert data["status"] == train["status"] == "PASS"
    assert data["generation_reports_audited"] == 98 and data["generation_rows_audited"] == 14112
    run, jobs, artifacts = api("run_final.json"), api("jobs_final.json"), api("artifacts_final.json")
    assert run["id"] == RUN and run["head_sha"] == COMMIT and run["status"] == "completed" and run["conclusion"] == "success"
    producer = [j for j in jobs["jobs"] if j["id"] == JOB]
    assert len(producer) == 1 and producer[0]["name"] == "T52 research" and producer[0]["conclusion"] == "success"
    relays = [j for j in jobs["jobs"] if j["name"].startswith("T52 log relay ")]
    assert len(relays) == 8 and {j["name"].split()[-1] for j in relays} == set(map(str, range(8)))
    assert all(j["status"] == "completed" and j["conclusion"] == "success" for j in relays)
    assert artifacts["artifacts"] == []
    at_publication = api("producer_jobs_at_auditor_publication.json")
    assert [j for j in at_publication["jobs"] if j["id"] == JOB][0]["status"] == "in_progress"
    zip_path = RECOVERY / "SLT_LSA_T52_CAL_pesos_evidencia_privada.zip"
    log_path = RECOVERY / f"run_{RUN}_job_{JOB}.log"
    assert zip_path.stat().st_size == 14158067 and sha(zip_path) == ZIP_SHA
    assert log_path.stat().st_size == 19362967 and sha(log_path) == LOG_SHA
    smoke, events = [], []
    completion = transfer = None
    tags = ("T52_SMOKE", "T52_FROZEN", "T52_CAL_PAIRED", "T52_CAL", "T52_BASELINE", "T52_TRANSFER", "T52_COMPLETE")
    for number, line in enumerate(log_path.read_text(encoding="utf-8").splitlines(), 1):
        for tag in tags:
            position = line.find(tag + " ")
            if position < 0:
                continue
            try:
                value = json.loads(line[position + len(tag) + 1:])
            except json.JSONDecodeError:
                continue
            events.append({"line": number, "tag": tag})
            if tag == "T52_SMOKE": smoke.append(value)
            if tag == "T52_TRANSFER": transfer = value
            if tag == "T52_COMPLETE": completion = value
    freeze = [v["line"] for v in events if v["tag"] == "T52_FROZEN"]
    evaluation = [v["line"] for v in events if v["tag"] in ("T52_CAL_PAIRED", "T52_CAL", "T52_BASELINE")]
    assert len(freeze) == 1 and len(evaluation) == 110 and freeze[0] < min(evaluation)
    assert len(smoke) == 2
    assert transfer["status"] == "complete" and transfer["artifact_sha256"] == completion["artifact_sha256"] == ZIP_SHA
    assert completion["fit"] == 4150 and completion["cal"] == 144 and completion["models"] == 12
    assert completion["dev_opened"] is False and completion["test_opened"] is False and completion["promoted"] is False
    provenance = {
        "status": "PASS", "producer_commit": COMMIT, "producer_run": RUN, "producer_job": JOB,
        "producer_conclusion": producer[0]["conclusion"], "workflow_conclusion": run["conclusion"],
        "prepared_auditor_git_commit": "cb218c421bebf8a8b68842c3ea95ddb4c646e857",
        "prepared_manifest_sha256": PREPARED_SHA, "prepared_files_unchanged": len(prepared["files"]),
        "producer_in_progress_in_saved_API_at_auditor_publication": True,
        "completed_audit_sha256": AUDIT_SHA,
        "ZIP": {"bytes": zip_path.stat().st_size, "sha256": ZIP_SHA},
        "producer_log": {"bytes": log_path.stat().st_size, "sha256": LOG_SHA},
        "payloads": data["payload_files"], "payload_manifest_sha256": data["payload_manifest_sha256"],
        "relay_jobs": [{k: j[k] for k in ("id", "name", "status", "conclusion")} for j in relays],
        "relay_is_training": False, "Actions_artifacts": 0,
        "smoke_receipts": smoke, "producer_events": events,
        "freeze_marker_precedes_all_110_evaluation_markers": True,
        "scope": "Independent local read of saved API/log/ZIP receipts; no new API query, decryption, training or inference.",
        "input_API_file_sha256": {n: sha(RECOVERY / n) for n in
                                  ("run_final.json", "jobs_final.json", "artifacts_final.json", "producer_jobs_at_auditor_publication.json")},
    }
    write_json("completion_provenance.json", provenance)
    originals = {}
    for name, value in data["originals"].items():
        originals[name] = dict(value)
        if name in train["models"]:
            originals[name]["selected_epoch"] = train["models"][name]["selected_epoch"]
    controls = {name: {condition: {key: report[key] for key in
                     ("clips", "exact", "word_edits", "wer", "character_edits", "cer", "distinct_predictions", "eos", "generated_words", "producer_metrics_not_recomputed")}
                      for condition, report in variants.items()}
                for name, variants in data["all_conditions"].items()}
    comparison_keys = ("same_selected_epoch", "file_sha256_equal", "all_tensor_payload_bytes_equal",
                       "all_tensor_values_equal", "changed_numeric_parameters", "l2", "max_abs", "relative_l2_to_a")
    weight_comparisons = {name: {key: value[key] for key in comparison_keys}
                          for name, value in train["ce_vs_contrast_weights"].items()}
    repeated = data["prior_T51_replay"]
    assert all(v["file_sha256_equal"] for v in repeated["CE_weights_against_T51"].values())
    assert all(v["prediction_hashes_differ"] == 0 for name, variants in repeated["generation_current_minus_T51"].items()
               if "_ce_" in name for v in variants.values())
    lexical = {name: value["summary"] for name, value in data["lexical_diagnostics_original_only"]["models"].items()}
    summary = {
        "stage": "T52", "audit_status": "PASS", "semantic_robust_improvement": False,
        "promoted": False, "selected_model_after_opening": None,
        "decision": "No promotion. Relation WER falls in both seeds, but source-ranking wins do not improve, destructive controls remain competitive, all new visual WER exceed 100%, and factual fidelity is unverified.",
        "producer_commit": COMMIT, "workflow_run": RUN, "training_job": JOB,
        "prepared_audit_git_commit": provenance["prepared_auditor_git_commit"],
        "audit_sha256": AUDIT_SHA, "ZIP_sha256": ZIP_SHA,
        "denominators": {"fit_clips": 4150, "fit_recordings": 43, "cal_clips": 144, "cal_recordings": 6,
                         "reference_words": 2049, "reference_characters": 12115, "target_subwords_including_EOS": 4718,
                         "generation_reports": 98, "generation_rows": 14112},
        "main_checks": data["checks_passed"], "training_checks": sum(train["checks"].values()),
        "cohorts": data["cohorts"], "pair_plans": train["pair_plans"], "pair_equality_receipts": train["pair_equality_receipts"],
        "originals": originals, "all_conditions": controls, "paired_CAL_teacher_forced": train["paired_cal"],
        "original_objective_comparison_by_recording": data["objective_comparison_recording_sensitivity"],
        "teacher_forced_token_arithmetic": data["teacher_forced_token_arithmetic"],
        "gates": data["gate_reports"], "CE_vs_contrast_weights": weight_comparisons,
        "CE_repeat_T51": {"all_six_weights_byte_identical": True, "all_6912_saved_condition_predictions_identical": True,
                          "T42_predictions_identical": all(v["prediction_hashes_differ"] == 0 for v in repeated["T42_repeat_against_T51_run"].values())},
        "nuisance_repeat_prediction_changes": {name: {condition: report["prediction_hashes_differ"] for condition, report in variants.items()}
             for name, variants in repeated["generation_current_minus_T51"].items() if "_contrast_nuisance" in name},
        "lexical_diagnostics_originals": lexical,
        "lexical_definitions": data["lexical_diagnostics_original_only"]["definitions"],
        "lexical_not_evaluated": data["lexical_diagnostics_original_only"]["not_evaluated"],
        "runtime": data["runtime_reported_by_producer"],
        "saved_ID_decodes": {"sequences": data["saved_token_decodes"]["saved_sequences_decoded"],
                            "invalid_UTF8_replacements": data["saved_token_decodes"]["invalid_byte_replacement_instances"],
                            "unknown_token_instances": sum(v["unknown_token_instances"] for v in data["saved_token_decodes"]["models"].values()),
                            "byte_token_instances": sum(v["byte_token_instances"] for v in data["saved_token_decodes"]["models"].values())},
        "limits": data["limits"] + [
            "Mean ranking margin and ranking win frequency are different quantities; neither is free-generation semantic accuracy.",
            "Six recording groups are used for descriptive leave-one-out sensitivity; no significance claim or independent-clip assumption.",
            "Nuisance gradients are numerically nonzero in the synthetic smoke; actual weight divergence is measured, not assumed zero or attributed to a single cause.",
        ],
    }
    write_json("public_summary.json", summary)
    print(json.dumps({"status": "PASS", "public_summary": {"bytes": (HERE / "public_summary.json").stat().st_size,
                      "sha256": sha(HERE / "public_summary.json")}, "completion_provenance_sha256": sha(HERE / "completion_provenance.json"),
                      "captions_read_or_printed_by_this_summary_script": False}))


if __name__ == "__main__":
    main()
