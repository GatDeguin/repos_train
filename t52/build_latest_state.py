"""Join completed model and source-coverage evidence without exposing corpus text."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
read = lambda p: json.loads(p.read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
model = read(ROOT / "t52/research/T52_STATE.json")
data_root = ROOT / "t52d/postrun_audit/completed"
summary = read(data_root / "summary.json")
delta = read(data_root / "exposure_delta.json")
assert summary["decoded_and_annotation_validated"] == summary["planned"] == 612
assert model["decision"]["promoted"] is False
coverage = {k: v for k, v in delta.items() if k != "newly_recorded_source_ids"}
state = {
    "as_of_completed_stages": ["T52", "T52D"],
    "stable_version": "V6.2 Windows UTF-8 / Python 3.14, user-confirmed; not modified",
    "robust_semantic_improvement_achieved": False,
    "models_promoted": [],
    "last_model_experiment": {
        "stage": "T52", "producer_commit": model["producer_commit"],
        "run_id": model["run_id"], "run_url": "https://github.com/GatDeguin/repos_train/actions/runs/47039823279",
        "audit_sha256": model["independent_audit"]["sha256"],
        "private_artifact": model["private_artifact"],
        "public_report_path": "research/T52_RESULTS_AND_STATE.md",
        "public_state_path": "research/T52_STATE.json",
        "public_state_sha256": sha(ROOT / "t52/research/T52_STATE.json"),
        "models": 12, "FIT_clips": 4150, "FIT_recordings": 43, "CAL_clips": 144, "CAL_recordings": 6,
        "decision": "No promotion: mixed word-error changes, no source-ranking hit improvement, temporal controls and lexical critical diagnostics still fail",
    },
    "last_data_execution": {
        "stage": "T52D", "producer_commit": "ac2b5bd6bcd74d4e75cb393306bd99bd978fb938",
        "run_id": 47043853126, "producer_job": 144038613933,
        "run_url": "https://github.com/GatDeguin/repos_train/actions/runs/47043853126",
        "audit_sha256": sha(data_root / "audit_report.json"),
        "receipt_sha256": sha(data_root / "receipts.json"),
        "output_manifest_sha256": sha(data_root / "AUDIT_OUTPUT_SHA256SUMS.json"),
        "summary": summary, "coverage_update": coverage,
        "source_arrays_persisted": False, "training_admissions": 0,
    },
    "preserved_artifacts": model["preservation"],
    "prior_model_closure_commit": "f6ac4f77c818da69fb68bcd699393ca5be1e84cb",
    "prior_model_report": "https://github.com/GatDeguin/repos_train/blob/f6ac4f77c818da69fb68bcd699393ca5be1e84cb/research/T51_RESULTS_AND_STATE.md",
    "next_hypothesis": "Isolate optimization budget: 48 epochs with the matched CE/contrast design and original 4150 FIT; measure frozen-checkpoint FIT and CAL generation/source controls, not only online training loss. No training extension has been executed yet.",
    "next_hypothesis_review_path": "t52/next_step_review/REVISION_PROXIMA_HIPOTESIS.md",
    "limits": [
        "Historical CAL selected checkpoints; no new blind-bank or certified new-signer claim",
        "No TEST fitting, selection, geometry acquisition or metrics in these runs; T52 parsed the global annotation CSV before filtering",
        "Full-clip offline generation, no physical camera or end-to-end streaming latency measured",
        "No certified factual/video audit or BERTScore; lexical marker counts are limited diagnostics",
        "Receipt coverage is not a reusable LSA-T cache or automatic training admission",
        "LSA64 recognition denominators remain separate from LSA-T translation",
    ],
    "main_or_production_dependencies_modified": False,
    "external_execution_pending_at_this_checkpoint": False,
}
out = ROOT / "t52/research/SLT_LSA_CURRENT_STATE.json"
out.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"file":str(out),"bytes":out.stat().st_size,"sha256":sha(out)}))
