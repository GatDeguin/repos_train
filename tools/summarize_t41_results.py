#!/usr/bin/env python3
"""Aggregate completed T41 artifacts without inference or network access.

Example with independently verified seed artifacts:
  python summarize_t41_results.py --audit audit_seed1 --verification verify1.json \
      --audit audit_seed2 --verification verify2.json --out t41_summary.json

Alternatively supply --parent-zip instead of --verification; the adjacent
verify_t41_artifact.py runs first and saves one verification JSON per audit.
The audit directories are never modified. A receipt is accepted only when it
passed, its manifest still matches every artifact file, and cross_run_identity
is exactly equal across all runs. Duplicate seeds are rejected, not counted
twice or selected by result. Statistics align pairs by their stable clip IDs.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

VIEWS = ("fixed48", "physical16")
KINDS = ("original", "zero", "static", "shuffle", "reverse")
METRICS = ("strict", "assigned", "raw_top1_hits", "raw_top5_hits",
           "content_top1_hits", "content_top5_hits")
PER_PAIR_DENOMINATORS = np.array([1, 1, 2, 10, 2, 10], dtype=np.int64)
SUMMARY_KEYS = ("strict", "assigned", "top1_hits", "top5_hits",
                "content_top1_hits", "content_top5_hits")
EXPECTED_PAIRS, EXPECTED_RECORDINGS = 119, 7
EPS = np.float32(1e-6)
DIGEST = re.compile(r"[0-9a-f]{64}\Z")
IDENTITY_FIELDS = {
    "parent_frozen_sha256", "vocabulary_sha256", "cohort_sha256",
    "content_indices_sha256", "fit_prior_sha256", "dev_references_sha256",
    "training_settings_sha256", "fit_source_identity_sha256",
    "cal_source_identity_sha256", "dev_source_identity_sha256",
}
LIMITATIONS = [
    "No new pose acquisition, inference, training, semantic adjudication or independent text verification is performed.",
    "The 119 pairs / 238 clips are the same reused DEV material from seven recordings; they are not a new blind evaluation.",
    "Seeds are repeated fits evaluated on those same clips, not additional independent language examples.",
    "Joint uncertainty averages seed effects within each recording before resampling seven recording clusters; it is conditional on the observed seeds and does not estimate a population of random seeds.",
    "The percentile recording bootstrap and all 128 sign flips are descriptive. Exchangeability/symmetry of recording effects is not established, and no confirmatory significance, multiplicity correction or promotion threshold is claimed.",
    "Recorded matrices and top-k hit counts are recomputed, but rankings cannot be tied back to checkpoint logits without model reinference.",
    "Top-5 totals count matching subtitle-vocabulary entries in five output slots, not correctly translated sentences or recovered facts.",
    "The content subset is a FIT frequency/recording-support filter; it does not certify semantic content, signs or glosses.",
    "Zero, static, shuffle and reverse are interventions on this system; an unchanged prediction is not by itself a universal linguistic failure.",
    "Both T41 views use physical descriptors and other shared changes. Their difference is the temporal-representation contrast, not a pure causal comparison against historical T34.",
    "Fit time includes recorded fitting/CAL/checkpoint work. Valid-frame exposure excludes padding and is not FLOPs. Summed fit seconds across parallel runs are not elapsed wall time.",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


def object_without_duplicates(pairs):
    value = {}
    for key, item in pairs:
        require(key not in value, "duplicate JSON key: " + str(key))
        value[key] = item
    return value


def load(path):
    def invalid(value):
        raise ValueError("non-finite JSON constant: " + value)
    return json.loads(Path(path).read_text(encoding="utf-8"),
                      object_pairs_hook=object_without_duplicates, parse_constant=invalid)


def int_value(value):
    return isinstance(value, int) and not isinstance(value, bool)


def verified_source(directory, verification):
    directory, verification = Path(directory).resolve(), Path(verification).resolve()
    receipt = load(verification)
    require(receipt.get("status") == "passed" and receipt.get("error_count") == 0
            and receipt.get("errors") == [], "independent verification did not pass: " + str(verification))
    manifest_path = directory / "SHA256SUMS.json"
    require(receipt.get("manifest_sha256") == sha(manifest_path),
            "verification is not bound to the current artifact manifest: " + str(directory))
    manifest = load(manifest_path)
    require(isinstance(manifest, dict) and manifest, "empty artifact manifest")
    actual = set()
    for path in directory.iterdir():
        require(not path.is_symlink(), "symlink in artifact: " + str(path))
        if path.resolve() == verification or path.name == "SHA256SUMS.json":
            continue
        require(path.is_file(), "unexpected artifact directory: " + str(path))
        actual.add(path.name)
    require(actual == set(manifest), "artifact files differ from verified manifest coverage")
    require("failure.json" not in manifest, "artifact contains failure.json")
    for name, expected in manifest.items():
        require(isinstance(name, str) and Path(name).name == name and name not in (".", ".."),
                "unsafe manifest filename")
        require(isinstance(expected, str) and DIGEST.fullmatch(expected), "invalid manifest digest")
        require(sha(directory / name) == expected, "artifact bytes changed: " + name)
    identity = receipt.get("cross_run_identity")
    require(isinstance(identity, dict) and IDENTITY_FIELDS <= set(identity),
            "verification lacks a complete cross_run_identity")
    require(all(isinstance(v, str) and DIGEST.fullmatch(v) for v in identity.values()),
            "invalid cross-run identity digest")
    return receipt, {
        "audit_directory": str(directory), "verification_file": str(verification),
        "verification_sha256": sha(verification), "manifest_sha256": sha(manifest_path),
        "verifier_sha256": receipt.get("verifier_sha256"),
        "independent_checks": receipt.get("checks"), "cross_run_identity": identity,
    }


def same_identity(identities):
    require(bool(identities), "no artifact identities")
    first = identities[0]
    for index, current in enumerate(identities[1:], 2):
        differences = sorted(k for k in set(first) | set(current) if first.get(k) != current.get(k))
        require(not differences, f"run {index} cannot be pooled; cross_run_identity differs: {differences}")
    return first


@dataclass
class Report:
    counts: dict
    metadata: dict

    def matrix(self, order):
        require(set(order) == set(self.counts), "comparison pair sets differ")
        return np.stack([self.counts[key] for key in order])


def parse_report(data, vocabulary_size, content_indices):
    rows = data["rows"]
    require(len(rows) == EXPECTED_PAIRS, "report does not contain 119 DEV pairs")
    counts, metadata, used_clips = {}, {}, set()
    content = set(content_indices)
    for row in rows:
        ids = row["ids"]
        require(isinstance(ids, list) and len(ids) == 2 and all(isinstance(i, str) for i in ids)
                and ids[0] != ids[1], "invalid pair IDs")
        key = tuple(sorted(ids))
        require(key not in counts and not (set(ids) & used_clips), "duplicate pair or reused clip")
        used_clips.update(ids)
        refs_list = row["reference_indices"]
        require(len(refs_list) == 2, "invalid reference pair")
        require(all(isinstance(ref, list) and all(int_value(i) and 0 <= i < vocabulary_size for i in ref)
                    and len(ref) == len(set(ref)) for ref in refs_list), "invalid reference indices")
        refs = [set(ref) for ref in refs_list]
        supported = bool(refs[0] - refs[1]) and bool(refs[1] - refs[0])
        require(row["supported"] is supported, "lexical support differs from references")
        matrix = np.asarray(row["matrix"], dtype=np.float32)
        require(matrix.shape == (2, 2) and np.isfinite(matrix).all(), "invalid contrast matrix")
        a, b, c, d = matrix.ravel()
        strict = supported and bool(min(a - b, a - c, d - b, d - c) > EPS)
        assigned = supported and bool(a + d - b - c > EPS)
        require(row["strict"] is strict and row["assigned"] is assigned, "matrix decisions differ")
        values = [int(strict), int(assigned)]
        for prefix in ("", "content_"):
            predictions = row[prefix + "top5"]
            require(len(predictions) == 2 and all(len(p) == 5 for p in predictions), "invalid top5 shape")
            hits, first = [], []
            for side, prediction in enumerate(predictions):
                require(all(int_value(i) and 0 <= i < vocabulary_size for i in prediction)
                        and len(set(prediction)) == 5, "invalid top5 indices")
                require(not prefix or set(prediction) <= content, "prediction outside content vocabulary")
                hits.append(sum(i in refs[side] for i in prediction))
                first.append(int(prediction[0] in refs[side]))
            require(row[prefix + "top5_hits"] == hits and row[prefix + "top1_hits"] == first,
                    "reported hit count differs from references")
            values.extend((sum(first), sum(hits)))
        counts[key] = np.array(values, dtype=np.int64)
        by_id = {clip: sorted(refs[side]) for side, clip in enumerate(ids)}
        metadata[key] = {"episode": row["episode"], "supported": supported,
                         "references": [by_id[clip] for clip in key]}
    require(len({r["episode"] for r in metadata.values()}) == EXPECTED_RECORDINGS,
            "report does not contain seven DEV recordings")
    total = np.stack(list(counts.values())).sum(0)
    for index, field in enumerate(SUMMARY_KEYS):
        require(data["summary"][field] == int(total[index]), "report summary count differs: " + field)
    require(data["summary"]["pairs"] == EXPECTED_PAIRS and data["summary"]["clips"] == 2 * EXPECTED_PAIRS,
            "report denominators differ")
    return Report(counts, metadata)


def aggregate(report, order, episodes):
    matrix = report.matrix(order)
    denominators = len(order) * PER_PAIR_DENOMINATORS
    by_recording = {}
    for episode in episodes:
        selected = [i for i, key in enumerate(order) if report.metadata[key]["episode"] == episode]
        value = matrix[selected].sum(0)
        denominator = len(selected) * PER_PAIR_DENOMINATORS
        by_recording[episode] = {
            "pairs": len(selected),
            "counts": {metric: int(value[i]) for i, metric in enumerate(METRICS)},
            "rates": {metric: float(value[i] / denominator[i]) for i, metric in enumerate(METRICS)},
        }
    total = matrix.sum(0)
    return {
        "pairs": len(order), "clips": 2 * len(order), "recordings": len(episodes),
        "counts": {metric: int(total[i]) for i, metric in enumerate(METRICS)},
        "denominators": {metric: int(denominators[i]) for i, metric in enumerate(METRICS)},
        "micro_rates": {metric: float(total[i] / denominators[i]) for i, metric in enumerate(METRICS)},
        "macro_recording_rates": {metric: float(np.mean([g["rates"][metric] for g in by_recording.values()]))
                                  for metric in METRICS},
        "by_recording": by_recording,
    }


def cluster_statistics(effects, bootstrap_draws=20000, bootstrap_seed=411941):
    """effects[seed, recording, metric]; retain all seeds in each cluster."""
    effects = np.asarray(effects, dtype=np.float64)
    require(effects.ndim == 3 and effects.shape[0] >= 1 and effects.shape[1] == EXPECTED_RECORDINGS
            and np.isfinite(effects).all(), "invalid clustered effect tensor")
    require(int_value(bootstrap_draws) and bootstrap_draws > 0, "bootstrap draws must be positive")
    clustered = effects.mean(axis=0)  # Never flatten seed x recording into independent observations.
    observed = clustered.mean(axis=0)
    rng = np.random.default_rng(bootstrap_seed)
    indices = rng.integers(0, len(clustered), (bootstrap_draws, len(clustered)))
    draws = clustered[indices].mean(axis=1)
    interval = np.quantile(draws, [.025, .975], axis=0)
    signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=len(clustered))))
    sign_flips = signs @ clustered / len(clustered)
    tail = np.mean(np.abs(sign_flips) >= np.abs(observed)[None] - 1e-12, axis=0)
    return {"mean": observed, "interval": interval, "sign_flip_tail": tail,
            "recordings": len(clustered), "observed_seeds": len(effects), "sign_patterns": len(signs)}


def comparison(terms, seed_reports, order, episodes, bootstrap_draws, bootstrap_seed):
    seeds = sorted(seed_reports)
    exemplar = next(iter(seed_reports[seeds[0]].values()))
    indices = [[i for i, key in enumerate(order) if exemplar.metadata[key]["episode"] == episode]
               for episode in episodes]
    deltas, effects = [], []
    for seed in seeds:
        delta = sum(coefficient * seed_reports[seed][label].matrix(order) for label, coefficient in terms)
        deltas.append(delta)
        effects.append(np.stack([delta[ix].sum(0) / (len(ix) * PER_PAIR_DENOMINATORS) for ix in indices]))
    deltas, effects = np.stack(deltas), np.stack(effects)
    counts = deltas.sum(axis=1)
    denominator = len(order) * PER_PAIR_DENOMINATORS
    statistics = cluster_statistics(effects, bootstrap_draws, bootstrap_seed)
    per_seed = {}
    for si, seed in enumerate(seeds):
        s = cluster_statistics(effects[si:si + 1], bootstrap_draws, bootstrap_seed)
        per_seed[str(seed)] = {
            "metrics": {
                metric: {"count_difference": int(counts[si, mi]),
                         "micro_rate_difference": float(counts[si, mi] / denominator[mi]),
                         "macro_recording_rate_difference": float(s["mean"][mi]),
                         "recording_bootstrap_95": s["interval"][:, mi].tolist(),
                         "descriptive_two_sided_sign_flip_tail": float(s["sign_flip_tail"][mi]),
                         "pairs_higher_count": int((deltas[si, :, mi] > 0).sum()),
                         "pairs_lower_count": int((deltas[si, :, mi] < 0).sum()),
                         "pairs_equal_count": int((deltas[si, :, mi] == 0).sum())}
                for mi, metric in enumerate(METRICS)
            }
        }
    return {
        "terms": [{"report": label, "coefficient": coefficient} for label, coefficient in terms],
        "seeds": seeds, "recording_clusters": len(episodes), "resampling_clusters": len(episodes),
        "bootstrap_draws": bootstrap_draws, "bootstrap_seed": bootstrap_seed,
        "uncertainty_estimand": "Macro recording-rate difference: average observed seeds within each recording, then weight the seven recordings equally. Intervals and sign-flip tails do not describe the micro rate difference.",
        "sign_flip_patterns": statistics["sign_patterns"],
        "joint_metrics": {
            metric: {"mean_count_difference_per_seed": float(counts[:, mi].mean()),
                     "denominator_per_seed": int(denominator[mi]),
                     "mean_micro_rate_difference": float((counts[:, mi] / denominator[mi]).mean()),
                     "mean_macro_recording_rate_difference": float(statistics["mean"][mi]),
                     "recording_bootstrap_95": statistics["interval"][:, mi].tolist(),
                     "descriptive_two_sided_sign_flip_tail": float(statistics["sign_flip_tail"][mi]),
                     "per_seed_macro_range": [float(effects[:, :, mi].mean(1).min()),
                                              float(effects[:, :, mi].mean(1).max())]}
            for mi, metric in enumerate(METRICS)
        },
        "per_seed": per_seed,
        "by_recording": [
            {"episode": episode, "pairs": len(indices[ei]),
             "mean_seed_rate_differences": {metric: float(effects[:, ei, mi].mean()) for mi, metric in enumerate(METRICS)},
             "per_seed_rate_differences": {
                 str(seed): {metric: float(effects[si, ei, mi]) for mi, metric in enumerate(METRICS)}
                 for si, seed in enumerate(seeds)}}
            for ei, episode in enumerate(episodes)
        ],
    }


def report_key(view, arm="visual", kind="original"):
    return ":".join((view, arm, kind))


def summarize(audits, verifications, bootstrap_draws=20000, bootstrap_seed=411941):
    require(len(audits) == len(verifications) and audits, "provide one verification per audit")
    checked = [verified_source(d, v) for d, v in zip(audits, verifications)]
    identity = same_identity([receipt["cross_run_identity"] for receipt, _ in checked])
    seed_reports, resources, source_info = {}, {}, []
    common_metadata = None
    for run_index, (directory, (verification, info)) in enumerate(zip(audits, checked), 1):
        directory = Path(directory)
        protocol, frozen, vocab = (load(directory / name) for name in ("protocol.json", "frozen.json", "vocab.json"))
        cohort, summary = load(directory / "cohort.json"), load(directory / "summary.json")
        require(summary["status"] == "completed", "cannot aggregate an incomplete run")
        seeds = protocol["seeds"]
        require(seeds == verification["seeds"] and len(seeds) == len(set(seeds)), "verified seed set differs")
        require(not (set(seeds) & set(seed_reports)), "duplicate seed across artifacts; do not count or select it twice")
        info.update(run_index=run_index, seeds=seeds, recorded_elapsed_seconds=summary["elapsed_seconds"])
        source_info.append(info)
        frequency = parse_report(load(directory / "frequency_dev.json"), len(vocab["words"]), cohort["content_indices"])
        for seed in seeds:
            reports = {"frequency": frequency}
            cost = {}
            for view in VIEWS:
                for arm in ("visual", "nuisance"):
                    label = f"s{seed}_{view}_{arm}"
                    spec = frozen["models"][label]
                    seconds, frames = spec["fit_seconds"], spec["processed_training_frames"]
                    require(isinstance(seconds, (int, float)) and math.isfinite(seconds) and seconds >= 0,
                            "invalid recorded fit time")
                    require(int_value(frames) and frames > 0, "invalid recorded frame exposure")
                    cost[view + ":" + arm] = {
                        "reported_fit_seconds": seconds, "valid_training_frame_exposures": frames,
                        "epochs_executed": spec["epochs"], "epoch_selected_on_cal": spec["best_epoch"],
                        "schedule_sha256": spec["schedule_sha256"], "checkpoint_sha256": spec["sha256"],
                    }
                    for kind in KINDS if arm == "visual" else ("zero",):
                        report = parse_report(load(directory / (label + "_" + kind + "_dev.json")),
                                              len(vocab["words"]), cohort["content_indices"])
                        reports[report_key(view, arm, kind)] = report
            for report in reports.values():
                if common_metadata is None:
                    common_metadata = report.metadata
                require(report.metadata == common_metadata, "stable pair IDs, recording or references differ across reports")
            ratios = {}
            for arm in ("visual", "nuisance"):
                f, v = cost["fixed48:" + arm], cost["physical16:" + arm]
                ratios[arm] = {
                    "physical16_over_fixed48_valid_frame_exposures": v["valid_training_frame_exposures"] / f["valid_training_frame_exposures"],
                    "physical16_over_fixed48_fit_seconds": v["reported_fit_seconds"] / f["reported_fit_seconds"] if f["reported_fit_seconds"] else None,
                }
            seed_reports[seed] = reports
            resources[str(seed)] = {"source_run_index": run_index, "models": cost, "ratios": ratios}
    order = sorted(common_metadata)
    episodes = sorted({r["episode"] for r in common_metadata.values()})
    contrasts = {"physical16_minus_fixed48_visual": [(report_key("physical16"), 1), (report_key("fixed48"), -1)]}
    for view in VIEWS:
        original = report_key(view)
        for kind in KINDS[1:]:
            contrasts[view + "_original_minus_" + kind] = [(original, 1), (report_key(view, kind=kind), -1)]
        contrasts[view + "_original_minus_trained_nuisance"] = [(original, 1), (report_key(view, "nuisance", "zero"), -1)]
        contrasts[view + "_original_minus_frequency"] = [(original, 1), ("frequency", -1)]
    for control in ("same_model_zero", "trained_nuisance"):
        arm = "visual" if control == "same_model_zero" else "nuisance"
        contrasts["change_in_geometry_advantage_" + control] = [
            (report_key("physical16"), 1), (report_key("physical16", arm, "zero"), -1),
            (report_key("fixed48"), -1), (report_key("fixed48", arm, "zero"), 1)]
    alignment = [{"ids": list(key), **common_metadata[key]} for key in order]
    return {
        "schema_version": 1, "status": "aggregated_verified_artifacts",
        "summarizer_sha256": sha(__file__), "sources": source_info, "cross_run_identity": identity,
        "seeds": sorted(seed_reports), "pairs_per_seed": len(order), "clips_per_seed": 2 * len(order),
        "recording_clusters": len(episodes), "pair_alignment_sha256": hashlib.sha256(canonical(alignment)).hexdigest(),
        "recordings": episodes,
        "metric_definitions": {
            "strict": "Both directions and both cross-clip score inequalities correct; denominator 119 pairs.",
            "assigned": "Positive joint pair assignment margin with lexical support; denominator 119 pairs.",
            "raw_top1_hits": "First predicted term occurs in the clip subtitle vocabulary; denominator 238 clips.",
            "raw_top5_hits": "Predicted terms occurring in the clip subtitle vocabulary; denominator 1190 slots.",
            "content_top1_hits": "Same top1 count restricted to the common FIT-derived content subset; denominator 238 clips.",
            "content_top5_hits": "Same top5 slot count restricted to the common FIT-derived content subset; denominator 1190 slots.",
            "macro_recording": "Arithmetic mean of seven recording-specific rates, each recording equally weighted.",
        },
        "per_seed_reports": {str(seed): {name: aggregate(report, order, episodes) for name, report in reports.items()}
                             for seed, reports in sorted(seed_reports.items())},
        "comparisons": {name: comparison(terms, seed_reports, order, episodes, bootstrap_draws, bootstrap_seed)
                        for name, terms in contrasts.items()},
        "resource_cost": {
            "per_seed": resources,
            "sum_reported_fit_seconds_not_elapsed_wall_time": sum(
                m["reported_fit_seconds"] for r in resources.values() for m in r["models"].values()),
            "sum_valid_training_frame_exposures": sum(
                m["valid_training_frame_exposures"] for r in resources.values() for m in r["models"].values()),
        },
        "limitations": LIMITATIONS,
    }


def self_test():
    """Synthetic statistics/integrity fixtures, never natural-LSA evidence."""
    import unittest

    class Tests(unittest.TestCase):
        def test_seed_repetitions_are_not_extra_clusters(self):
            opposing = np.stack((np.ones((7, 2)), -np.ones((7, 2))))
            result = cluster_statistics(opposing, 1000)
            np.testing.assert_array_equal(result["mean"], 0)
            np.testing.assert_array_equal(result["interval"], 0)
            np.testing.assert_array_equal(result["sign_flip_tail"], 1)
            self.assertEqual(result["recordings"], 7)
            self.assertEqual(result["sign_patterns"], 128)

        def test_exact_sign_flip_and_determinism(self):
            first = cluster_statistics(np.ones((2, 7, 1)), 1000)
            second = cluster_statistics(np.ones((2, 7, 1)), 1000)
            np.testing.assert_array_equal(first["interval"], second["interval"])
            self.assertEqual(float(first["sign_flip_tail"][0]), 2 / 128)
            np.testing.assert_array_equal(first["interval"], 1)

        def test_identity_mismatch_is_rejected(self):
            self.assertEqual(same_identity([{"x": "a"}, {"x": "a"}]), {"x": "a"})
            with self.assertRaises(ValueError):
                same_identity([{"x": "a"}, {"x": "b"}])

        def test_stable_ids_align_reordered_reports(self):
            a, b = ("a", "b"), ("c", "d")
            report = Report({b: np.ones(6, dtype=int), a: np.zeros(6, dtype=int)}, {})
            np.testing.assert_array_equal(report.matrix([a, b]), [np.zeros(6), np.ones(6)])
            with self.assertRaises(ValueError):
                report.matrix([a, ("x", "y")])

        def test_parse_reordered_pairs_and_reversed_pair_orientation(self):
            import copy
            rows = []
            for i in range(EXPECTED_PAIRS):
                rows.append({"ids": [f"a{i}", f"b{i}"], "episode": f"e{i % 7}",
                             "reference_indices": [[0], [1]], "supported": True,
                             "matrix": [[.6, .1], [.2, .7]], "strict": True, "assigned": True,
                             "top5": [[0, 2, 3, 4, 5], [1, 2, 3, 4, 5]],
                             "top1_hits": [1, 1], "top5_hits": [1, 1],
                             "content_top5": [[0, 2, 3, 4, 5], [1, 2, 3, 4, 5]],
                             "content_top1_hits": [1, 1], "content_top5_hits": [1, 1]})
            data = {"rows": rows, "summary": {"pairs": 119, "clips": 238,
                    **dict(zip(SUMMARY_KEYS, [119, 119, 238, 238, 238, 238]))}}
            original = parse_report(data, 16, list(range(16)))
            changed = copy.deepcopy(data)
            changed["rows"].reverse()
            for row in changed["rows"]:
                for field in ("ids", "reference_indices", "top5", "top1_hits", "top5_hits",
                              "content_top5", "content_top1_hits", "content_top5_hits"):
                    row[field].reverse()
                row["matrix"] = np.asarray(row["matrix"])[::-1, ::-1].tolist()
            reversed_report = parse_report(changed, 16, list(range(16)))
            self.assertEqual(original.metadata, reversed_report.metadata)
            np.testing.assert_array_equal(original.matrix(sorted(original.counts)),
                                          reversed_report.matrix(sorted(original.counts)))
            changed["rows"][0]["top1_hits"][0] = 0
            with self.assertRaises(ValueError):
                parse_report(changed, 16, list(range(16)))

        def test_full_comparison_keeps_opposing_seed_effects_paired(self):
            order = [(f"a{i}", f"b{i}") for i in range(119)]
            metadata = {key: {"episode": f"e{i % 7}"} for i, key in enumerate(order)}
            low = Report({key: np.zeros(6, dtype=np.int64) for key in order}, metadata)
            high = Report({key: np.ones(6, dtype=np.int64) for key in order}, metadata)
            reports = {1: {"fixed": low, "variable": high}, 2: {"fixed": high, "variable": low}}
            result = comparison([("variable", 1), ("fixed", -1)], reports,
                                order, sorted({v["episode"] for v in metadata.values()}), 1000, 411941)
            self.assertEqual(result["sign_flip_patterns"], 128)
            for metric in METRICS:
                self.assertEqual(result["joint_metrics"][metric]["mean_count_difference_per_seed"], 0)
                np.testing.assert_array_equal(result["joint_metrics"][metric]["recording_bootstrap_95"], [0, 0])
            self.assertEqual(result["per_seed"]["1"]["metrics"]["strict"]["count_difference"], 119)
            self.assertEqual(result["per_seed"]["2"]["metrics"]["strict"]["count_difference"], -119)
            json.dumps(result, allow_nan=False)

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    return 0 if result.wasSuccessful() else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, action="append", help="Completed audit directory; repeat for separate seed runs")
    parser.add_argument("--verification", type=Path, action="append", help="Passed independent verification JSON; same order as --audit")
    parser.add_argument("--parent-zip", type=Path, help="Instead of receipts, run adjacent verifier against this T34 parent ZIP")
    parser.add_argument("--out", type=Path, help="Result JSON outside the audit directories")
    parser.add_argument("--bootstrap-draws", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=411941)
    parser.add_argument("--self-test", action="store_true", help="Run synthetic statistics/integrity fixtures only")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if not args.audit or not args.out:
        parser.error("--audit and --out are required")
    if bool(args.verification) == bool(args.parent_zip):
        parser.error("provide either one --verification per audit or --parent-zip")
    audits = [p.resolve() for p in args.audit]
    output = args.out.resolve()
    if any(output == d or d in output.parents for d in audits):
        parser.error("output must be outside every audited artifact directory")
    if args.verification and len(args.verification) != len(audits):
        parser.error("provide exactly one --verification for each --audit")
    if args.bootstrap_draws < 1 or args.bootstrap_seed < 0:
        parser.error("bootstrap draws must be positive and the bootstrap seed nonnegative")
    if args.parent_zip and output == args.parent_zip.resolve():
        parser.error("output must not overwrite the parent ZIP")
    output.parent.mkdir(parents=True, exist_ok=True)
    verifications = args.verification
    if args.parent_zip:
        from verify_t41_artifact import Audit
        verifications = []
        for index, directory in enumerate(audits, 1):
            receipt = output.with_name(output.stem + f".verification_{index}.json")
            require(Audit(directory, args.parent_zip, receipt).run() == 0,
                    "independent verification failed: " + str(directory))
            verifications.append(receipt)
    require(output not in [Path(v).resolve() for v in verifications], "output would overwrite a verification receipt")
    result = summarize(audits, verifications, args.bootstrap_draws, args.bootstrap_seed)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "seeds": result["seeds"],
                      "pairs_per_seed": result["pairs_per_seed"], "recording_clusters": result["recording_clusters"],
                      "output": str(output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "failed", "error": type(exc).__name__ + ": " + str(exc)}), file=sys.stderr)
        sys.exit(1)
