"""Post-freeze descriptive constant-velocity reference for T73D FIT only.
No training, acquisition, model selection, promotion or semantic evaluation.
The frozen T73D script supplies admission, normalization, windows and target masks.
"""
from __future__ import annotations
import argparse
import datetime
import json
import pathlib

import numpy as np
import torch
import t73_fit_diagnostic as fit

TRAINER_SHA256 = "b2092f1fdc50b7559f6df51a862dc66484ee322bbf456565c296f3d149ae4697"
MANIFEST_SHA256 = "9f08a8a236a874a0a13d9e65547aeae315ce819798767a01fd54c1a86661de72"


def constant_velocity(context, masks, times, future_times):
    """Predict from the final two context observations and requested times only."""
    context = np.asarray(context, dtype=np.float64)
    masks = np.asarray(masks, dtype=bool)
    times, future_times = np.asarray(times), np.asarray(future_times)
    fit.require(context.shape == (*masks.shape, 2) and masks.shape[1:] == (16, 42), "context shape")
    fit.require(times.shape == masks.shape[:2] and future_times.shape == (len(context), 3), "clock shape")
    fit.require(np.isfinite(times).all() and np.isfinite(future_times).all(), "nonfinite clock")
    gap = times[:, -1] - times[:, -2]
    clock_ok = (gap > 0) & (gap <= .14)
    usable = masks[:, -1] & masks[:, -2] & clock_ok[:, None]
    elapsed = future_times - times[:, -1, None]
    fit.require((elapsed > 0).all(), "requested target must be later than anchor")
    delta = np.where(usable[..., None], context[:, -1] - context[:, -2], 0.)
    fit.require(np.isfinite(delta).all(), "nonfinite observed endpoint")
    velocity = delta / np.where(clock_ok, gap, 1.)[:, None, None]
    prediction = velocity[:, None] * elapsed[:, :, None, None]
    return prediction.astype(np.float32), usable


def recording_comparison(left, right):
    """Positive right-minus-left means the left reference has lower MAE."""
    recording_ids = sorted(left["by_recording"])
    fit.require(recording_ids == sorted(right["by_recording"]), "recording denominator mismatch")
    difference, wins = [], []
    for horizon in range(3):
        values = []
        for name in recording_ids:
            a, b = left["by_recording"][name], right["by_recording"][name]
            fit.require(a["observed_coordinates"] == b["observed_coordinates"], "recording target denominator mismatch")
            if a["mae"][horizon] is not None:
                values.append(b["mae"][horizon] - a["mae"][horizon])
        difference.append(float(np.mean(values)) if values else None)
        wins.append(sum(v > 0 for v in values))
    return dict(recordings=len(recording_ids), left_better_recordings=wins,
                macro_recording_right_minus_left_mae=difference)


def audit(manifest_path, manifest_sha256, cache, out, training_protocol=None):
    fit.require(fit.file_sha(fit.__file__) == TRAINER_SHA256, "frozen training code changed")
    fit.require(manifest_sha256 == MANIFEST_SHA256, "different frozen manifest")
    manifest = fit.load_manifest(manifest_path, manifest_sha256)
    objects = fit.preflight_cache(cache, manifest)
    torch.set_num_threads(1)
    out = pathlib.Path(out).resolve()
    fit.require(not any((p / ".git").exists() for p in (out, *out.parents)), "private output must be outside Git")
    fit.require(not out.exists() or not any(out.iterdir()), "reference output must be new/empty")
    plan = []
    for row in manifest["rows"]:
        idx, _ = fit.causal_sample(int(row["n_frames"]), float(np.float32(row["fps"])))
        plan.append(dict(id=row["id"], sampled_source_indices=idx.tolist(), anchors=fit.choose_anchors(row["id"], len(idx))))
    fit.require(sum(len(p["anchors"]) for p in plan) == 4579, "frozen window count mismatch")
    protocol_sha = None
    if training_protocol:
        protocol = fit.read(training_protocol)
        fit.require(protocol["manifest_sha256"] == manifest_sha256 and protocol["code_sha256"] == TRAINER_SHA256,
                    "training protocol provenance mismatch")
        fit.require(protocol["window_plan"] == plan, "window plan differs from trained protocol")
        protocol_sha = fit.file_sha(training_protocol)
    declaration = dict(scope="post-protocol-freeze descriptive FIT reference", fit_only=True,
        historically_exposed=True, blind_validation=False, promotion=False, selection=False, semantic_evaluation=False,
        declared_before_target_decoding_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        manifest_sha256=manifest_sha256, trainer_code_sha256=TRAINER_SHA256, audit_code_sha256=fit.file_sha(__file__),
        training_protocol_sha256=protocol_sha,
        formula="(q_anchor-q_previous)/(t_anchor-t_previous) * (t_future-t_anchor)",
        support="last two sampled endpoints observed; 0 < previous gap <= 0.14s; otherwise displacement zero",
        future_information="requested endpoint times from fixed source indices/FPS only; no future geometry or visibility",
        denominator="unchanged original T73D target mask, including zero-fallback cases", clipping="none",
        units="per-frame T68-normalized 2D coordinates; not calibrated physical velocity")
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    fit.write(out / "declaration.json", declaration)
    from lsat_pose_bridge import decode
    predictions, targets, target_masks, velocity_support, recordings, elapsed, provenance = [], [], [], [], [], [], []
    for row, item in zip(manifest["rows"], plan):
        obj, receipt = objects[row["id"]]
        raw = obj.read_bytes()
        fit.require(fit.sha(raw) == receipt["sha256"], "cached source changed after preflight")
        d = decode(raw)
        fit.require(len(d["xy"]) == int(row["n_frames"]) and d["fps"] == float(np.float32(row["fps"])), "source clock mismatch")
        q, mask = fit.normalize_pose(d["xy"], d["mask"] & (d["confidence"] > 0))
        idx = np.asarray(item["sampled_source_indices"])
        q, mask, times = q[idx], mask[idx], idx / d["fps"]
        provenance.append(dict(id=row["id"], raw_sha256=receipt["sha256"], integrity=receipt["integrity"]))
        if not item["anchors"]: continue
        x, m, t, y, valid = fit.window_arrays(q, mask, times, item["anchors"])
        future = np.stack([times[np.array([a + 1, a + 2, a + 4])] for a in item["anchors"]])
        pred, supported = constant_velocity(x, m, t, future)
        predictions.append(pred); targets.append(y); target_masks.append(valid); velocity_support.append(supported)
        elapsed.append(future - t[:, -1, None]); recordings.extend([row["video_ref"]] * len(x))
    prediction, target, valid, supported, durations = map(np.concatenate, (predictions, targets, target_masks, velocity_support, elapsed))
    recordings = np.asarray(recordings)
    persistence = fit.metrics(np.zeros_like(target), target, valid, recordings)
    cv = fit.metrics(prediction, target, valid, recordings)
    denominator = valid.sum((0, 2)) * 2
    support_counts = (valid & supported[:, None]).sum((0, 2)) * 2
    aggregate = dict(scope=declaration["scope"], fit_only=True, promotion=False, selection=False, semantic_evaluation=False,
        clips=len(manifest["rows"]), recordings=len(set(recordings)), windows=len(target), horizons=[1, 2, 4],
        observed_target_coordinates=denominator.tolist(), velocity_supported_target_coordinates=support_counts.tolist(),
        velocity_supported_fraction=(support_counts / denominator).tolist(),
        persistence_mae=persistence["all"]["mae"], constant_velocity_mae=cv["all"]["mae"],
        persistence_minus_cv_mae=(np.array(persistence["all"]["mae"]) - np.array(cv["all"]["mae"])).tolist(),
        cv_vs_persistence=recording_comparison(cv, persistence),
        actual_horizon_seconds={"min": durations.min(0).tolist(), "median": np.median(durations, axis=0).tolist(), "max": durations.max(0).tolist()})
    reference = dict(declaration=declaration, declaration_sha256=fit.file_sha(out / "declaration.json"),
        window_plan=plan, source_objects=provenance, target_sha256=fit.sha(target.tobytes()),
        target_mask_sha256=fit.sha(valid.tobytes()), predictions_sha256=fit.sha(prediction.tobytes()),
        persistence=persistence, constant_velocity=cv, aggregate=aggregate)
    fit.write(out / "reference.json", reference)
    fit.write(out / "aggregate.json", aggregate)
    return aggregate


def compare_saved(out, training_results):
    out, training_results = pathlib.Path(out), pathlib.Path(training_results)
    reference = fit.read(out / "reference.json")
    parent = training_results.parent
    complete = fit.read(parent / "completion.json")
    fit.require(complete.get("complete") is True and complete.get("models") == 8, "training incomplete")
    fit.require(complete["results_sha256"] == fit.file_sha(training_results), "training result digest mismatch")
    protocol, result = fit.read(parent / "protocol.json"), fit.read(training_results)
    fit.require(complete["protocol_sha256"] == fit.file_sha(parent / "protocol.json"), "training protocol digest mismatch")
    fit.require(protocol["code_sha256"] == TRAINER_SHA256 and protocol["manifest_sha256"] == MANIFEST_SHA256, "different training lineage")
    fit.require(protocol["window_plan"] == reference["window_plan"], "different windows")
    fit.require(result["target_sha256"] == reference["target_sha256"] and result["target_mask_sha256"] == reference["target_mask_sha256"], "different targets/masks")
    fit.require(result["persistence"] == reference["persistence"], "persistence/counts differ from training")
    cv, output = reference["constant_velocity"], {}
    for name, model in result["models"].items():
        metric = model["after"]["original"]["metrics"]
        fit.require(metric["all"]["observed_coordinates"] == cv["all"]["observed_coordinates"], "model denominator mismatch")
        delta = np.array(metric["all"]["mae"]) - np.array(cv["all"]["mae"])
        output[name] = dict(model_mae=metric["all"]["mae"], model_minus_cv_mae=delta.tolist(),
                           cv_better_by_horizon=(delta > 0).tolist(), **recording_comparison(cv, metric))
    comparison = dict(scope="post-freeze descriptive comparison on identical FIT targets", selection=False, promotion=False,
        semantic_evaluation=False, reference_sha256=fit.file_sha(out / "reference.json"),
        training_results_sha256=fit.file_sha(training_results), identical_targets_masks_windows=True,
        identical_persistence_and_denominators=True, constant_velocity_mae=cv["all"]["mae"], models=output)
    fit.require(not (out / "comparison.json").exists(), "preserve previous comparison")
    fit.write(out / "comparison.json", comparison)
    return comparison


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "manifest-sha256", "cache", "training-protocol", "training-results"): p.add_argument("--" + name)
    p.add_argument("--out", required=True)
    p.add_argument("--compare-only", action="store_true")
    a = p.parse_args()
    if a.compare_only:
        if not a.training_results: p.error("--training-results is required for comparison")
        result = compare_saved(a.out, a.training_results)
    else:
        if not all((a.manifest, a.manifest_sha256, a.cache)): p.error("manifest, manifest SHA256 and cache are required")
        result = audit(a.manifest, a.manifest_sha256, a.cache, a.out, a.training_protocol)
    print(json.dumps(result, indent=2, allow_nan=False))
