"""Export non-identifying T73D FIT aggregates from completed private evidence.

This is reporting only: no acquisition, fitting, selection or promotion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def weighted(metric):
    counts = metric["observed_coordinates"]
    return sum(n * value for n, value in zip(counts, metric["mae"])) / sum(counts)


def summarize(root):
    root = Path(root)
    fit = root / "fit_diagnostic"
    result, protocol, completion = (read(fit / name) for name in
                                    ("results.json", "protocol.json", "completion.json"))
    require(completion["complete"] and completion["models"] == 8, "incomplete fit")
    for name in ("results", "protocol", "agendas"):
        require(digest(fit / (name + ".json")) == completion[name + "_sha256"], name + " digest")
    manifest = read(root / "fit_manifest.json")
    require(digest(root / "fit_manifest.json") == protocol["manifest_sha256"], "manifest digest")
    require(manifest["fit_only"] and not manifest["blind_validation"] and not manifest["promotion"], "FIT-only scope")
    require(protocol["code_sha256"] == "b2092f1fdc50b7559f6df51a862dc66484ee322bbf456565c296f3d149ae4697", "frozen trainer")
    online, offline = (read(root / name / "aggregate.json") for name in ("acquisition", "acquisition_offline"))
    require(online["source_set_sha256"] == offline["source_set_sha256"], "source set changed")
    require(offline["status_counts"] == {"hit": 352} and offline["transport"]["request_attempts"] == 0, "offline replay")
    cv = read(root / "velocity_audit" / "aggregate.json")
    comparison = read(root / "velocity_audit" / "comparison.json")
    require(comparison["identical_targets_masks_windows"] and comparison["identical_persistence_and_denominators"], "CV comparison")
    require(comparison["training_results_sha256"] == completion["results_sha256"], "CV result binding")
    persistence = result["persistence"]["all"]
    counts = persistence["observed_coordinates"]
    output_models, arms = {}, {}
    for name, model in result["models"].items():
        require(digest(fit / (name + ".safetensors")) == model["weights_sha256"], "weight digest: " + name)
        conditions = {}
        for condition, values in model["after"].items():
            metric = values["metrics"]["all"]
            require(metric["observed_coordinates"] == counts, "denominator: " + name)
            require(values["maximum_reload_difference"] == 0, "reload mismatch: " + name)
            conditions[condition] = dict(mae=metric["mae"], weighted_mae=weighted(metric),
                                         maximum_reload_difference=values["maximum_reload_difference"])
        output_models[name] = dict(weights_sha256=model["weights_sha256"],
                                  trainable_parameters=model["trainable_parameters"],
                                  conditions=conditions, history=model["history"])
    for arm in manifest["arms"]:
        entries = [output_models[f"{arm}_{seed}"] for seed in manifest["seeds"]]
        arms[arm] = dict(trainable_parameters=entries[0]["trainable_parameters"], seeds=manifest["seeds"],
                        weighted_mae_by_seed=[entry["conditions"]["original"]["weighted_mae"] for entry in entries],
                        mean_by_condition={condition: {
                            "weighted_mae": sum(entry["conditions"][condition]["weighted_mae"] for entry in entries) / len(entries),
                            "mae": [sum(entry["conditions"][condition]["mae"][h] for entry in entries) / len(entries) for h in range(3)]}
                            for condition in ("original", "static", "reversepast", "zero")})
    mean = lambda arm: arms[arm]["mean_by_condition"]["original"]["weighted_mae"]
    pers = weighted(persistence)
    cv_weighted = sum(n * value for n, value in zip(counts, cv["constant_velocity_mae"])) / sum(counts)
    return dict(
        schema="t73d-completed-fit-aggregate-v1", date="2026-12-03",
        scope="historically exposed official TRAIN; same FIT windows for training and scoring",
        fit_only=True, blind_validation=False, semantic_evaluation=False, promotion=False,
        current_lineage_cal_dev_test_geometry_access=False, global_reservations_are_not_released=True,
        preregistration_commit="d5025d53b9ee36bcaa06dd9f61b697cc8cc987f0",
        source_revision=manifest["revision"], manifest_sha256=protocol["manifest_sha256"],
        trainer_sha256=protocol["code_sha256"], completion=completion,
        source_parent=dict(name="archived T68-P cross; LSA64 FIT participants 1-4",
                           protocol_sha256=manifest["source_parent_protocol_sha256"],
                           frozen_sha256=manifest["source_parent_frozen_sha256"],
                           weights=manifest["source_parent_weights"],
                           newer_sparse_checkpoint_private_bytes_recovered=False),
        acquisition={key: online[key] for key in ("clips", "recordings", "native_frames", "bytes", "manual_observations", "face_observations", "integrity_counts", "source_set_sha256")},
        offline_replay=dict(cache_hits=352, network_requests=0, source_set_sha256=offline["source_set_sha256"]),
        fixed_budget=dict(epochs=6, seeds=manifest["seeds"], arms=manifest["arms"],
                          windows=persistence["windows"], models=8, runtime=read(root / "fit_runtime.json")),
        measurement=dict(target="future displacement of 42 normalized hand points in 2D",
                         units="T68 per-frame shoulder/wrist normalization; not metres or accuracy",
                         observed_coordinates=counts, total_observed_coordinates=sum(counts),
                         horizon_sample_steps=[1, 2, 4], actual_horizon_seconds=cv["actual_horizon_seconds"],
                         aggregation="coordinate-weighted micro MAE, then arithmetic mean of two seeds",
                         recordings=24, signer_independence_established=False,
                         windows_are_not_independent_replicates=True),
        references=dict(persistence=dict(mae=persistence["mae"], weighted_mae=pers),
                        constant_velocity=dict(mae=cv["constant_velocity_mae"], weighted_mae=cv_weighted,
                            declaration="additional descriptive reference after protocol freeze; no tuning or selection",
                            velocity_supported_fraction=cv["velocity_supported_fraction"],
                            missing_previous_endpoint="zero displacement, retained in same denominator",
                            note="uncalibrated normalized-coordinate velocity; inferior to persistence globally")),
        arms=arms, models=output_models,
        descriptive_comparisons_percent=dict(
            adapter_error_reduction_vs_frozen=100 * (mean("frozen") - mean("adapter")) / mean("frozen"),
            adapter_error_reduction_vs_persistence=100 * (pers - mean("adapter")) / pers,
            scratch_error_reduction_vs_adapter=100 * (mean("adapter") - mean("scratch")) / mean("adapter"),
            scratch_error_reduction_vs_persistence=100 * (pers - mean("scratch")) / pers,
            adapter_error_increase_vs_scratch=100 * (mean("adapter") - mean("scratch")) / mean("scratch")),
        conclusion="Small in-sample adapter gain over a frozen source encoder; scratch has lower error in both seeds. No demonstrated transfer advantage over scratch, independent generalization, meaning or translation improvement.",
        limitations=["Only two seeds and six fixed epochs; no significance claim or model selection.",
                     "Scratch has 42,636 trainable parameters versus adapter 13,948; this is not a matched-capacity causal test of pretraining.",
                     "Original pose bytes preserve face, confidence and native clocks; this trainer uses normalized hand features with shoulder support, not face or captions.",
                     "Historical reservations from other lineages remain recorded; these FIT examples are not previously unseen validation.",
                     "61 source hashes were predeclared; 291 objects have a first-use hash pin rather than an independent prior checksum."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    Path(args.out).write_text(json.dumps(summarize(args.evidence_root), indent=2, ensure_ascii=False, allow_nan=False) + "\n")
