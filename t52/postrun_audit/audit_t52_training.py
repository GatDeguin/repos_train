"""Independent T52 training, source-pair, and conditional-ranking auditor.

Reads allowlisted numeric/hash metadata and 12 safetensors, never captions,
results.json, private_predictions.json, source arrays, or DEV/TEST receipts.
Uses hash-verified immutable T51 helpers for tensor layout and exact schedules.
No Torch, model inference, extraction, optimization, or network access.

Public APIs:
    audit_training_and_pairs(extract_dir, expected_github_sha=PRODUCER_COMMIT)
    compare_weights(path_a, path_b)
Both return JSON-serializable dictionaries or sanitized AssertionError.
"""
from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import struct
import sys

import numpy as np


PRODUCER_COMMIT = "0362510b6bc07471b1bec4161e3aef3bb889c45d"
SEEDS = (511203, 511204)
ARMS = ("ce", "contrast")
MODES = ("relation", "raw", "nuisance")
MODEL_NAMES = tuple(f"{seed}_{arm}_{mode}" for seed in SEEDS for arm in ARMS for mode in MODES)
FIT_COUNT, CAL_COUNT, FIT_TOKENS, CAL_TOKENS = 4150, 144, 132973, 4718
EPOCHS, BATCH, BATCHES, STEPS, PARAMETERS = 12, 32, 130, 1560, 216144
RANK_TOLERANCE = 1e-6
SELECTION_RULE = "minimum CAL token NLL; earliest exact tie; all epochs predeclared"
PRIOR_SELECTION_SHA = "0f343b60014e4530c1cd0a82c30ef47f4954e6b11ef8c7821a9f3f7d2f6ba66d"
PRIOR_SCHEDULE_SHA = "0246b41f316102ed15cd91ff8478c77ccc96269cc61ac32d450e9966f6bc6a87"
PRIOR_TOKENIZER_SHA = "26954d6572be6e40737603f5607464243fc85751764705de7659c050ea9538af"
BASE_SOURCE_SHA = "6a8a193ad7ad1cbc7ab976c0c7679f5892c7c779b3aad426ce0c27db61dc3f35"
IMPLEMENTATION_SHA256 = {
    "t52_source_contrast.py": "3247ce50f58848f9acd0a2e9a7577da675c37711f7b22ce303fd02b0d1e4b359",
    "t52_pairs.py": "9f0a4e24659bc6913dbce1cbd6ed9037fc0b4d40dba616f3c551e4c91839faa4",
    "t52_private_envelope.py": "be95a33df2cffe0c3075d3fb25d25aebf87d41de46d661a2403eeb322c8bb929",
    "t51_features.py": "2787be1a790ad6708b0a2b9f7959120fd201af330feaa093b36940fe273790d7",
    "t51_direct_translation.py": "9b0f510937d48eeafdca15301741bca24e38c6906359a52df5b78892b35d143f",
}
HELPER_SHA256 = {
    "audit_training_contract.py": "48a680b67a5d3ad23bde024f666909b2291dd93597e9efefb865a64bd88f13eb",
    "t51_features.py": IMPLEMENTATION_SHA256["t51_features.py"],
}
REQUIRED_FILES = (
    "protocol.json", "selection.json", "schedules.json", "checkpoint.json", "frozen.json",
    "fit_acquisition.json", "cal_acquisition.json", "fit_pairs.json", "cal_pairs.json",
    "fit_pair_equality.json", "cal_pair_equality.json", "paired_cal.json",
    "export_status.json", "SHA256SUMS.json",
)
LIST_FILES = {"fit_acquisition.json", "cal_acquisition.json", "fit_pairs.json", "cal_pairs.json",
              "fit_pair_equality.json", "cal_pair_equality.json"}
PLAN_FIELDS = {
    "anchor", "donor", "same_recording", "anchor_recording", "donor_recording",
    "anchor_reference_sha256", "donor_reference_sha256", "anchor_duration", "donor_duration",
    "anchor_target_tokens_including_eos", "donor_target_tokens_including_eos", "distance", "tie_break_sha256",
}
EQUALITY_FIELDS = {
    "anchor", "donor", "anchor_source_sha256", "donor_source_sha256", "common_visible_points",
    "common_visible_frames", "common_visible_hand_points", "common_mask_sha256", "anchor_clock_sha256",
    "shared_duration", "nuisance_positive_sha256", "nuisance_negative_sha256", "nuisance_byte_identical",
    "geometry_identical",
}
RANK_ROW_FIELDS = {
    "anchor", "donor", "recording", "positive_mean_target_nll", "negative_mean_target_nll",
    "margin_negative_minus_positive", "outcome",
}
MAX_JSON_BYTES = 24_000_000
MAX_MODEL_BYTES = PARAMETERS * 4 + 65_536 + 8
SCOPE = "Exported T52 training, pair selection, and conditional source-ranking contracts; no inference or semantic certification"


class _Violation(AssertionError):
    pass


class _Checks:
    def __init__(self):
        self.counts = collections.Counter()

    def require(self, condition, category):
        if not condition:
            # category is always a literal/program-authored label, never input text.
            raise _Violation("T52 training/pairs contract failed: " + category)
        self.counts[category] += 1

    def close(self, actual, expected, category, atol=1e-12, rtol=1e-12):
        self.require(_real(actual) and _real(expected)
                     and math.isclose(actual, expected, abs_tol=atol, rel_tol=rtol), category)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _hex(value, length=64):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{%d}" % length, value) is not None


def _int(value, minimum=0):
    return type(value) is int and value >= minimum


def _real(value, minimum=None):
    return type(value) in (int, float) and math.isfinite(value) and (minimum is None or value >= minimum)


def _load_verified(path, expected, name):
    if path.is_symlink() or not path.is_file():
        raise _Violation("T52 training/pairs contract failed: missing immutable helper")
    raw = path.read_bytes()
    if _sha(raw) != expected:
        raise _Violation("T52 training/pairs contract failed: immutable helper hash")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # Execute the bytes that were verified, rather than rereading an editable file.
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


@functools.lru_cache(maxsize=1)
def _helpers():
    workspace = Path(__file__).resolve().parents[2]
    contract = _load_verified(workspace / "t51/postrun_audit/audit_training_contract.py",
                              HELPER_SHA256["audit_training_contract.py"], "_t52_verified_t51_audit")
    features = _load_verified(workspace / "t51/repo_files/tools/t51_features.py",
                              HELPER_SHA256["t51_features.py"], "_t52_verified_t51_features")
    return contract, features


def _safe_call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except _Violation as exc:
        raise AssertionError(str(exc)) from None
    except Exception as exc:
        # No source values, file contents, exception message, or local variables.
        raise AssertionError("T52 training/pairs contract failed: invalid allowed evidence ("
                             + type(exc).__name__ + ")") from None


def _read(root, filename, checks):
    helper, _ = _helpers()
    raw = helper._read_allowed(root, filename, MAX_JSON_BYTES, checks)
    value = helper._json_bytes(raw, filename)
    return raw, value


def _model_blob(path, checks):
    helper, _ = _helpers()
    path = Path(path)
    checks.require(path.suffix == ".safetensors" and not path.is_symlink() and path.is_file(),
                   "regular safetensors path")
    checks.require(8 < path.stat().st_size <= MAX_MODEL_BYTES, "safetensors file bound")
    raw = path.read_bytes()
    checks.require(len(raw) <= MAX_MODEL_BYTES, "safetensors read bound")
    report = helper._audit_safetensors(raw, checks)
    size = struct.unpack("<Q", raw[:8])[0]
    header = helper._json_bytes(raw[8:8 + size], "safetensors header")
    tensors = {}
    for name, shape in helper.expected_shapes().items():
        start, end = header[name]["data_offsets"]
        payload = memoryview(raw)[8 + size + start:8 + size + end]
        tensors[name] = {"array": np.frombuffer(payload, dtype="<f4"), "sha256": _sha(payload), "shape": shape}
    return report, tensors


def _compare_blobs(left, right):
    left_report, a = left
    right_report, b = right
    per, squared, a_squared, b_squared = {}, [], [], []
    maximum, changed, bytes_equal, values_equal = 0.0, 0, True, True
    for name in sorted(a):
        av, bv = a[name]["array"].astype(np.float64), b[name]["array"].astype(np.float64)
        difference = bv - av
        sq = float(np.dot(difference, difference))
        asq, bsq = float(np.dot(av, av)), float(np.dot(bv, bv))
        max_abs = float(np.max(np.abs(difference)))
        count = int(np.count_nonzero(difference))
        equal_bytes = a[name]["sha256"] == b[name]["sha256"]
        equal_values = bool(np.array_equal(av, bv))
        per[name] = {"shape": a[name]["shape"], "parameters": len(av),
                     "a_payload_sha256": a[name]["sha256"], "b_payload_sha256": b[name]["sha256"],
                     "payload_bytes_equal": equal_bytes, "values_equal": equal_values,
                     "changed_numeric_parameters": count, "l2": math.sqrt(sq), "max_abs": max_abs}
        squared.append(sq); a_squared.append(asq); b_squared.append(bsq)
        maximum = max(maximum, max_abs); changed += count
        bytes_equal &= equal_bytes; values_equal &= equal_values
    l2, a_l2, b_l2 = math.sqrt(math.fsum(squared)), math.sqrt(math.fsum(a_squared)), math.sqrt(math.fsum(b_squared))
    return {"parameters": PARAMETERS, "tensors": len(per),
            "a_file_sha256": left_report["sha256"], "b_file_sha256": right_report["sha256"],
            "file_sha256_equal": left_report["sha256"] == right_report["sha256"],
            "all_tensor_payload_bytes_equal": bool(bytes_equal), "all_tensor_values_equal": bool(values_equal),
            "changed_numeric_parameters": changed, "l2": l2, "max_abs": maximum,
            "a_l2": a_l2, "b_l2": b_l2, "relative_l2_to_a": l2 / a_l2 if a_l2 else None,
            "difference_direction": "b minus a; distances accumulated in float64", "by_tensor": per,
            "interpretation": "Measured differences only. Signed zeros and container encoding can change hashes without numerical distance; no equality or roundoff-only explanation is assumed."}


def compare_weights(path_a, path_b):
    """Measure two exact-architecture finite F32 models, without assuming equality."""
    def run():
        checks = _Checks()
        return _compare_blobs(_model_blob(path_a, checks), _model_blob(path_b, checks))
    return _safe_call(run)


def _validate_history(record, seed, arm, mode, fit_tokens, cal_tokens, checks):
    checks.require(isinstance(record, dict), "checkpoint record object")
    checks.require(record.get("seed") == seed and record.get("arm") == arm and record.get("mode") == mode,
                   "checkpoint model identity")
    history = record.get("history")
    checks.require(isinstance(history, list) and len(history) == EPOCHS, "12 history epochs")
    losses, contrasts = [], []
    for epoch, row in enumerate(history, 1):
        checks.require(isinstance(row, dict) and type(row.get("epoch")) is int and row["epoch"] == epoch,
                       "consecutive history epochs")
        checks.require(_real(row.get("fit_online_token_nll"), 0) and _real(row.get("cal_token_nll"), 0),
                       "finite nonnegative history NLL")
        checks.require(type(row.get("fit_tokens")) is int and row["fit_tokens"] == fit_tokens
                       and type(row.get("cal_target_tokens")) is int and row["cal_target_tokens"] == cal_tokens,
                       "complete FIT CAL token denominators")
        checks.require(type(row.get("contrast_anchors")) is int
                       and row["contrast_anchors"] == (FIT_COUNT if arm == "contrast" else 0),
                       "contrast anchor denominator")
        if arm == "ce":
            checks.require(row.get("fit_online_contrast_mean") is None, "CE has no contrast loss receipt")
        else:
            checks.require(_real(row.get("fit_online_contrast_mean"), 0), "finite contrast loss receipt")
            contrasts.append(row["fit_online_contrast_mean"])
        losses.append(row["cal_token_nll"])
    best = min(range(EPOCHS), key=losses.__getitem__)
    checks.require(type(record.get("selected_epoch")) is int and record["selected_epoch"] == best + 1,
                   "minimum original CAL NLL earliest exact tie")
    checks.require(_real(record.get("minimum_cal_nll"), 0) and record["minimum_cal_nll"] == losses[best],
                   "selected original CAL NLL equality")
    checks.require(type(record.get("parameters")) is int and record["parameters"] == PARAMETERS
                   and type(record.get("fit_steps")) is int and record["fit_steps"] == STEPS,
                   "216144 parameters and 1560 steps")
    checks.require(record.get("selection") == SELECTION_RULE and record.get("reload_exact") is True
                   and _real(record.get("train_seconds"), 0) and _hex(record.get("initial_state_sha256"))
                   and _hex(record.get("sha256")), "checkpoint metadata declarations")
    return {"selected_epoch": best + 1, "minimum_cal_nll": losses[best],
            "minimum_tie_epochs": [i + 1 for i, loss in enumerate(losses) if loss == losses[best]],
            "epochs": EPOCHS, "fit_steps": STEPS,
            "fit_tokens_per_epoch": fit_tokens, "cal_tokens_per_epoch": cal_tokens,
            "contrast_anchors_per_epoch": FIT_COUNT if arm == "contrast" else 0,
            "producer_reported_reload_exact": True,
            "nuisance_contrast_max_abs_difference_from_log2":
                max(abs(v - math.log(2.0)) for v in contrasts) if mode == "nuisance" and contrasts else None}


def _receipts(rows, ids, checks):
    checks.require(isinstance(rows, list) and len(rows) == len(ids), "acquisition receipt population")
    checks.require(all(isinstance(r, dict) and isinstance(r.get("id"), str) for r in rows),
                   "acquisition receipt row schema")
    current = {r["id"]: r for r in rows}
    checks.require(len(current) == len(ids) and set(current) == set(ids), "acquisition exact ID set")
    for row in rows:
        checks.require(row.get("status") == "admitted" and row.get("split") == "train",
                       "admitted TRAIN receipt")
        checks.require(_hex(row.get("sha256")) and row["sha256"] == row.get("expected_sha256")
                       and _hex(row.get("cache_sha256")), "source and cache hash receipt")
        checks.require(isinstance(row.get("episode"), str) and bool(row["episode"])
                       and _int(row.get("frames"), 1) and _real(row.get("fps")) and row["fps"] > 0,
                       "recording frame and clock metadata")
    return current


def _pair_distance(anchor, donor):
    return (abs(math.log(anchor["duration"] / donor["duration"]))
            + abs(math.log(anchor["length"] / donor["length"])))


def _audit_plan(plan, ids, receipts, checks):
    checks.require(isinstance(plan, list) and len(plan) == len(ids), "pair plan population")
    checks.require(all(isinstance(row, dict) and set(row) == PLAN_FIELDS for row in plan), "pair plan fields")
    checks.require([row["anchor"] for row in plan] == ids, "pair anchor order equals selection")
    catalog = {}
    for row in plan:
        cid = row["anchor"]
        checks.require(_real(row["anchor_duration"]) and row["anchor_duration"] > 0
                       and _int(row["anchor_target_tokens_including_eos"], 1)
                       and _hex(row["anchor_reference_sha256"]), "anchor numeric and reference metadata")
        checks.require(row["anchor_recording"] == receipts[cid]["episode"], "anchor recording from receipt")
        catalog[cid] = {"recording": row["anchor_recording"], "duration": row["anchor_duration"],
                        "length": row["anchor_target_tokens_including_eos"], "ref": row["anchor_reference_sha256"]}
    checks.require(len(catalog) == len(ids) and len({v["ref"] for v in catalog.values()}) >= 2,
                   "complete distinct-reference anchor catalog")
    by_recording = collections.defaultdict(list)
    for cid in ids:
        by_recording[catalog[cid]["recording"]].append(cid)
    distances, same_count = [], 0
    for row in plan:
        cid, did = row["anchor"], row["donor"]
        checks.require(isinstance(did, str) and did in catalog and did != cid, "donor belongs to same allowed cohort")
        a, d = catalog[cid], catalog[did]
        checks.require(a["ref"] != d["ref"], "different-reference donor")
        checks.require(row["donor_recording"] == d["recording"]
                       and row["donor_reference_sha256"] == d["ref"]
                       and type(row["donor_target_tokens_including_eos"]) is int
                       and row["donor_target_tokens_including_eos"] == d["length"]
                       and _real(row["donor_duration"]) and row["donor_duration"] == d["duration"],
                       "donor fields agree with donor anchor catalog")
        local = [j for j in by_recording[a["recording"]] if catalog[j]["ref"] != a["ref"]]
        pool = local or [j for j in ids if catalog[j]["ref"] != a["ref"]]
        checks.require(type(row["same_recording"]) is bool and row["same_recording"] == bool(local)
                       and row["same_recording"] == (a["recording"] == d["recording"]),
                       "same-recording preference and fallback")
        # No epsilon in donor selection: preserve the declared lexicographic minimum.
        selected = min(pool, key=lambda j: (_pair_distance(a, catalog[j]), _sha((cid + "\0" + j).encode("utf-8"))))
        checks.require(did == selected, "independently reconstructed donor minimum")
        distance = _pair_distance(a, d)
        checks.close(row["distance"], distance, "exported pair distance")
        checks.require(row["tie_break_sha256"] == _sha((cid + "\0" + did).encode("utf-8")),
                       "anchor NUL donor tie-break digest")
        same_count += int(bool(local)); distances.append(distance)
    lengths = [catalog[cid]["length"] for cid in ids]
    return catalog, {"anchors": len(ids), "same_recording_pairs": same_count,
                     "cross_recording_fallback_pairs": len(ids) - same_count,
                     "unique_donors": len({r["donor"] for r in plan}),
                     "reference_hash_classes": len({v["ref"] for v in catalog.values()}),
                     "target_tokens_including_eos": sum(lengths), "maximum_target_tokens": max(lengths),
                     "mean_distance": math.fsum(distances) / len(distances), "maximum_distance": max(distances),
                     "donor_selection_reconstructed_exactly": True,
                     "scope": "Reconstructed from exported metadata and reference hashes; no caption or semantic contradiction certification."}


def _clock(receipt):
    _helper, features = _helpers()
    return features.sample_indices(receipt["frames"]).astype(np.float64) / float(receipt["fps"])


def _audit_equality(rows, plan, receipts, checks):
    checks.require(isinstance(rows, list) and len(rows) == len(plan), "equality receipt population")
    counts_by_mask, nuisance_by_inputs = {}, {}
    zero_points = zero_hands = identical = 0
    for row, pair in zip(rows, plan):
        checks.require(isinstance(row, dict) and set(row) == EQUALITY_FIELDS, "equality receipt fields")
        cid, did = pair["anchor"], pair["donor"]
        checks.require(row["anchor"] == cid and row["donor"] == did, "equality receipt pair order")
        checks.require(row["anchor_source_sha256"] == receipts[cid]["sha256"]
                       and row["donor_source_sha256"] == receipts[did]["sha256"], "equality source hash linkage")
        points, frames, hands = row["common_visible_points"], row["common_visible_frames"], row["common_visible_hand_points"]
        checks.require(all(_int(v) for v in (points, frames, hands)) and frames <= 48
                       and frames <= points <= 104 * frames
                       and hands <= min(points, 42 * frames) and points - hands <= 62 * frames,
                       "common visibility count bounds")
        checks.require(_real(row["shared_duration"]) and row["shared_duration"] == pair["anchor_duration"],
                       "shared anchor duration")
        checks.require(all(_hex(row[key]) for key in ("common_mask_sha256", "anchor_clock_sha256",
                                                       "nuisance_positive_sha256", "nuisance_negative_sha256")),
                       "equality SHA256 formats")
        checks.require(row["nuisance_byte_identical"] is True
                       and row["nuisance_positive_sha256"] == row["nuisance_negative_sha256"],
                       "reported nuisance positive negative byte identity")
        checks.require(type(row["geometry_identical"]) is bool, "geometry identity receipt type")
        if points == 0:
            checks.require(frames == hands == 0 and row["geometry_identical"] is True,
                           "zero common support retained and geometry identical")
            checks.require(row["common_mask_sha256"] == _sha(np.zeros((48, 104), dtype=np.bool_).tobytes()),
                           "known all-zero common mask hash")
        if points == 48 * 104:
            checks.require(row["common_mask_sha256"] == _sha(np.ones((48, 104), dtype=np.bool_).tobytes()),
                           "known all-visible common mask hash")
        # Endian is specified because the pinned producer is little-endian x86_64.
        checks.require(row["anchor_clock_sha256"] == _sha(_clock(receipts[cid]).astype("<f8", copy=False).tobytes()),
                       "sampled anchor clock reconstructed without geometry")
        signature = (points, frames, hands)
        mask_hash = row["common_mask_sha256"]
        checks.require(mask_hash not in counts_by_mask or counts_by_mask[mask_hash] == signature,
                       "same common mask hash has same counts")
        counts_by_mask[mask_hash] = signature
        inputs = (mask_hash, row["anchor_clock_sha256"], row["shared_duration"])
        checks.require(inputs not in nuisance_by_inputs or nuisance_by_inputs[inputs] == row["nuisance_positive_sha256"],
                       "same nuisance inputs have same feature hash receipt")
        nuisance_by_inputs[inputs] = row["nuisance_positive_sha256"]
        zero_points += points == 0; zero_hands += hands == 0; identical += row["geometry_identical"]
    return {"pairs": len(rows), "zero_common_support_pairs": zero_points,
            "zero_common_hand_support_pairs": zero_hands, "geometry_identical_receipts": identical,
            "all_reported_nuisance_bytes_equal": True, "anchor_clock_hashes_reconstructed": len(rows),
            "geometry_reextracted": False,
            "scope": "Receipt consistency only for masks/features/coordinates. Sampled clock hashes were reconstructed from frames/fps; durations were not equated to decoded frames/fps."}


def _audit_schedules(schedules, fit_ids, catalog, checks):
    _helper, features = _helpers()
    checks.require(isinstance(schedules, dict) and set(schedules) == {str(s) for s in SEEDS}, "two exact schedule seeds")
    lengths = [catalog[cid]["length"] + 1 for cid in fit_ids]  # Add BOS; EOS is already counted.
    for seed in SEEDS:
        agenda = schedules[str(seed)]
        checks.require(isinstance(agenda, list) and len(agenda) == EPOCHS, "12 schedule epochs")
        for groups in agenda:
            checks.require(isinstance(groups, list) and len(groups) == math.ceil(len(fit_ids) / BATCH),
                           "schedule batch count")
            checks.require(all(isinstance(g, list) and 1 <= len(g) <= BATCH for g in groups), "schedule batch sizes")
            flattened = [i for g in groups for i in g]
            checks.require(all(_int(i) and i < len(fit_ids) for i in flattened)
                           and sorted(flattened) == list(range(len(fit_ids))), "every FIT schedule index once")
        regenerated = features.bucket_schedule(lengths, seed, EPOCHS, BATCH)
        checks.require(agenda == regenerated, "exact schedule regenerated from exported target lengths")
    return {"seeds": list(SEEDS), "epochs_per_seed": EPOCHS, "FIT_indices_per_epoch": len(fit_ids),
            "batches_per_epoch": math.ceil(len(fit_ids) / BATCH),
            "steps_per_model": EPOCHS * math.ceil(len(fit_ids) / BATCH),
            "schedule_reconstructed_exactly": True,
            "length_source": "fit_pairs anchor target tokens including EOS plus one BOS; no captions read"}


def _rank_aggregate(rows):
    counts = collections.Counter(r["outcome"] for r in rows)
    n = len(rows)
    return {"anchors": n, "wins": counts["win"], "ties": counts["tie"], "losses": counts["loss"],
            "ranking_half_credit_ties": (counts["win"] + 0.5 * counts["tie"]) / n,
            "positive_mean_nll_macro_anchor": math.fsum(r["positive_mean_target_nll"] for r in rows) / n,
            "negative_mean_nll_macro_anchor": math.fsum(r["negative_mean_target_nll"] for r in rows) / n,
            "mean_margin": math.fsum(r["margin_negative_minus_positive"] for r in rows) / n}


def _check_rank_aggregate(actual, expected, checks):
    checks.require(isinstance(actual, dict) and set(actual) == set(expected), "ranking aggregate fields")
    for key in ("anchors", "wins", "ties", "losses"):
        checks.require(type(actual[key]) is int and actual[key] == expected[key], "ranking count arithmetic")
    for key in ("ranking_half_credit_ties", "positive_mean_nll_macro_anchor", "negative_mean_nll_macro_anchor", "mean_margin"):
        checks.close(actual[key], expected[key], "ranking macro-anchor arithmetic")


def _audit_rankings(rankings, plan, equalities, checks, model_names=MODEL_NAMES):
    checks.require(isinstance(rankings, dict) and set(rankings) == set(model_names), "all model paired CAL reports")
    episodes = {p["anchor_recording"] for p in plan}
    output = {}
    for name in model_names:
        report = rankings[name]
        checks.require(isinstance(report, dict) and report.get("tie_tolerance_nll") == RANK_TOLERANCE,
                       "declared 1e-6 ranking tolerance")
        rows = report.get("by_anchor")
        checks.require(isinstance(rows, list) and len(rows) == len(plan), "ranking anchor population")
        reconstructed = []
        for row, pair, receipt in zip(rows, plan, equalities):
            checks.require(isinstance(row, dict) and set(row) == RANK_ROW_FIELDS, "ranking row fields")
            checks.require(row["anchor"] == pair["anchor"] and row["donor"] == pair["donor"]
                           and row["recording"] == pair["anchor_recording"], "ranking exact plan order")
            pos, neg = row["positive_mean_target_nll"], row["negative_mean_target_nll"]
            checks.require(_real(pos, 0) and _real(neg, 0), "finite paired target NLL")
            margin = neg - pos
            checks.require(_real(row["margin_negative_minus_positive"])
                           and row["margin_negative_minus_positive"] == margin, "ranking margin subtraction")
            outcome = "win" if margin > RANK_TOLERANCE else "loss" if margin < -RANK_TOLERANCE else "tie"
            checks.require(row["outcome"] == outcome, "ranking sign with inclusive tolerance ties")
            if receipt["geometry_identical"]:
                checks.require(outcome == "tie", "identical geometry pair ranks as tie")
            reconstructed.append(row)
        summary = _rank_aggregate(reconstructed)
        _check_rank_aggregate(report.get("summary"), summary, checks)
        by = report.get("by_recording")
        checks.require(isinstance(by, dict) and set(by) == episodes, "paired ranking recording set")
        per_recording = {}
        for ep in sorted(episodes):
            value = _rank_aggregate([r for r in reconstructed if r["recording"] == ep])
            _check_rank_aggregate(by[ep], value, checks)
            per_recording[ep] = value
        if name.endswith("_nuisance"):
            checks.require(summary["wins"] == summary["losses"] == 0 and summary["ties"] == len(plan)
                           and summary["ranking_half_credit_ties"] == 0.5,
                           "all nuisance pairs tie at tolerance")
        output[name] = {"summary": summary, "by_recording": per_recording,
                        "maximum_absolute_margin": max(abs(r["margin_negative_minus_positive"]) for r in rows),
                        "tie_tolerance_nll": RANK_TOLERANCE,
                        "arithmetic_recomputed": True, "network_NLL_recomputed": False}
    return output


def _check_protocol(protocol, expected_github_sha, checks):
    checks.require(protocol.get("stage") == "T52" and protocol.get("github_sha") == expected_github_sha,
                   "T52 producer commit identity")
    checks.require(protocol.get("implementation_sha256") == IMPLEMENTATION_SHA256
                   and protocol.get("base_source_sha256") == BASE_SOURCE_SHA
                   and protocol.get("prior_T51_source_sha256") == IMPLEMENTATION_SHA256["t51_direct_translation.py"],
                   "published producer and inherited source hashes")
    for key, value in (("seeds", list(SEEDS)), ("arms", list(ARMS)), ("modes", list(MODES)),
                       ("epochs", EPOCHS), ("batch", BATCH), ("fit_clips", FIT_COUNT), ("cal_clips", CAL_COUNT),
                       ("fit_recordings", 43), ("cal_recordings", 6), ("parameters_per_model", PARAMETERS),
                       ("input_dim", 873), ("max_generation_tokens", 123), ("T42_generation_limit", 90)):
        checks.require(protocol.get(key) == value, "fixed T52 design")
    checks.require(protocol.get("optimizer") == "AdamW lr=.002 weight_decay=.004; grad clip1",
                   "matched optimizer declaration")
    checks.require(protocol.get("promotion") is False and protocol.get("cal_historical") is True
                   and protocol.get("dev_acquired") is False and protocol.get("test_acquired") is False,
                   "historical CAL scope declarations")
    objective, pairing, ranking = protocol.get("objective"), protocol.get("pair_selection"), protocol.get("paired_CAL")
    checks.require(isinstance(objective, dict) and _real(objective.get("contrast_weight"))
                   and objective["contrast_weight"] == 1.0 and objective.get("same_complete_anchor_target_and_EOS") is True
                   and objective.get("all_FIT_kept_in_CE") is True and objective.get("grid_search") is False,
                   "CE plus unit contrast objective declaration")
    checks.require(isinstance(pairing, dict) and pairing.get("different_cleaned_reference") is True
                   and pairing.get("same_recording_preferred") is True and pairing.get("certified_contradictions") is False
                   and pairing.get("filter_by_score_geometry_or_common_support") is False
                   and pairing.get("distance") == "abs(log(duration_anchor/duration_donor))+abs(log(target_length_anchor/target_length_donor))"
                   and pairing.get("tie_break") == "SHA256(anchor_ID + NUL + donor_ID)", "pair selection declaration")
    checks.require(isinstance(ranking, dict) and ranking.get("after_all12_frozen") is True
                   and ranking.get("tie_tolerance_nll") == RANK_TOLERANCE, "paired CAL freeze declaration")
    tokenizer = protocol.get("tokenizer")
    checks.require(isinstance(tokenizer, dict) and tokenizer.get("vocab") == 1024 and tokenizer.get("type") == "BPE"
                   and tokenizer.get("fit_only") is True and tokenizer.get("character_coverage") == 1.0
                   and tokenizer.get("byte_fallback") is True
                   and tokenizer.get("normalization") == "identity after NFC/casefold/whitespace clean"
                   and tokenizer.get("sha256") == PRIOR_TOKENIZER_SHA, "same FIT-only tokenizer identity")
    helper, _ = _helpers()
    for key, count, total in (("fit_roundtrip", FIT_COUNT, FIT_TOKENS), ("cal_roundtrip_no_refit", CAL_COUNT, CAL_TOKENS)):
        helper._roundtrip_contract(tokenizer.get(key), count, checks)
        checks.require(tokenizer[key]["target_tokens_including_eos"] == total, "pinned FIT CAL target token totals")
    checks.require(tokenizer["fit_roundtrip"]["maximum_target_tokens"] == 123, "pinned FIT maximum target length")


def _audit_training_and_pairs(extract_dir, expected_github_sha):
    checks = _Checks()
    checks.require(_hex(expected_github_sha, 40), "expected commit format")
    root = Path(extract_dir).resolve()
    checks.require(root.is_dir(), "extracted directory")
    raw, docs = {}, {}
    for filename in REQUIRED_FILES:
        raw[filename], docs[filename] = _read(root, filename, checks)
        checks.require(isinstance(docs[filename], list if filename in LIST_FILES else dict), "allowed JSON top-level type")
    if (root / "runtime.json").exists() or (root / "runtime.json").is_symlink():
        raw["runtime.json"], docs["runtime.json"] = _read(root, "runtime.json", checks)
        checks.require(isinstance(docs["runtime.json"], dict), "runtime JSON object")
    manifest = docs["SHA256SUMS.json"]
    for filename, content in raw.items():
        if filename != "SHA256SUMS.json":
            checks.require(manifest.get(filename) == _sha(content), "allowed metadata manifest hashes")
    protocol, frozen, checkpoints = docs["protocol.json"], docs["frozen.json"], docs["checkpoint.json"]
    _check_protocol(protocol, expected_github_sha, checks)
    checks.require(_sha(raw["selection.json"]) == protocol.get("selection_sha256") == PRIOR_SELECTION_SHA,
                   "pinned T51 selection bytes")
    checks.require(_sha(raw["schedules.json"]) == protocol.get("schedule_sha256") == PRIOR_SCHEDULE_SHA,
                   "pinned T51 schedule bytes")
    for name, key in (("fit_pairs.json", "fit_pair_plan_sha256"), ("fit_pair_equality.json", "fit_pair_equality_sha256")):
        checks.require(_sha(raw[name]) == protocol.get(key), "FIT pairs frozen into protocol")
    checks.require(frozen.get("protocol_sha256") == _sha(raw["protocol.json"]), "frozen complete protocol hash")
    checks.require(frozen.get("cal_used_for_nll_selection") is True
                   and frozen.get("cal_paired_ranking_opened") is False and frozen.get("cal_free_generation_opened") is False
                   and frozen.get("dev_opened") is False and frozen.get("test_opened") is False,
                   "pre-ranking freeze receipts")
    status = docs["export_status.json"]
    checks.require(status.get("status") in ("complete", "partial_failure") and status.get("cache_exported") is False,
                   "encrypted export declaration")
    if status["status"] == "complete":
        checks.require("runtime.json" in docs, "complete export runtime metadata")
    if "runtime.json" in docs:
        checks.require(docs["runtime.json"].get("github_sha") == expected_github_sha
                       and docs["runtime.json"].get("implementation_sha256") == IMPLEMENTATION_SHA256,
                       "runtime code identity")
    selection = docs["selection.json"]
    ids, receipts, catalogs, plan_reports, equality_reports = {}, {}, {}, {}, {}
    for stage, count, recordings, tokens, roundtrip in (("fit", FIT_COUNT, 43, FIT_TOKENS, "fit_roundtrip"),
                                                       ("cal", CAL_COUNT, 6, CAL_TOKENS, "cal_roundtrip_no_refit")):
        ids[stage] = selection.get(stage + "_ids")
        checks.require(isinstance(ids[stage], list) and all(isinstance(i, str) and bool(i) for i in ids[stage])
                       and len(ids[stage]) == len(set(ids[stage])) == count, "selected FIT CAL populations")
        if stage == "fit":
            checks.require(ids[stage] == sorted(ids[stage]), "FIT sorted index order")
        receipts[stage] = _receipts(docs[stage + "_acquisition.json"], ids[stage], checks)
        checks.require(len({r["episode"] for r in receipts[stage].values()}) == recordings, "recording count")
        catalogs[stage], plan_reports[stage] = _audit_plan(docs[stage + "_pairs.json"], ids[stage], receipts[stage], checks)
        checks.require(plan_reports[stage]["target_tokens_including_eos"] == tokens
                       and plan_reports[stage]["maximum_target_tokens"] == protocol["tokenizer"][roundtrip]["maximum_target_tokens"],
                       "all exported target lengths match tokenizer aggregates")
        equality_reports[stage] = _audit_equality(docs[stage + "_pair_equality.json"], docs[stage + "_pairs.json"], receipts[stage], checks)
    checks.require(not set(ids["fit"]) & set(ids["cal"])
                   and not ({r["episode"] for r in receipts["fit"].values()} & {r["episode"] for r in receipts["cal"].values()}),
                   "FIT CAL ID and recording separation")
    checks.require(protocol.get("fit_pairs") == FIT_COUNT
                   and protocol.get("fit_same_recording_pairs") == plan_reports["fit"]["same_recording_pairs"]
                   and protocol.get("fit_zero_common_support_pairs") == equality_reports["fit"]["zero_common_support_pairs"]
                   and protocol.get("fit_zero_common_hand_support_pairs") == equality_reports["fit"]["zero_common_hand_support_pairs"],
                   "FIT plan summary frozen before training")
    schedule = _audit_schedules(docs["schedules.json"], ids["fit"], catalogs["fit"], checks)
    models = frozen.get("models")
    checks.require(isinstance(models, dict) and set(models) == set(checkpoints) == set(MODEL_NAMES)
                   and all(isinstance(models[name], dict) for name in MODEL_NAMES), "12 complete model records")
    checks.require(models == checkpoints, "checkpoint and frozen records identical")
    checks.require({p.name for p in root.glob("*.safetensors")} == {n + ".safetensors" for n in MODEL_NAMES},
                   "12 exact model files")
    initial = {}
    for seed in SEEDS:
        values = [models[f"{seed}_{arm}_{mode}"].get("initial_state_sha256") for arm in ARMS for mode in MODES]
        checks.require(all(_hex(v) for v in values) and len(set(values)) == 1, "same recorded initialization within seed across arms modes")
        initial[str(seed)] = values[0]
    checks.require(len(set(initial.values())) == len(SEEDS), "distinct seed initialization receipts")
    model_reports, blobs = {}, {}
    for seed in SEEDS:
        for arm in ARMS:
            for mode in MODES:
                name = f"{seed}_{arm}_{mode}"
                row = _validate_history(models[name], seed, arm, mode, FIT_TOKENS, CAL_TOKENS, checks)
                blobs[name] = _model_blob(root / (name + ".safetensors"), checks)
                weight_report = blobs[name][0]
                checks.require(weight_report["sha256"] == models[name]["sha256"] == manifest.get(name + ".safetensors"),
                               "weights frozen checkpoint manifest identity")
                model_reports[name] = {**weight_report, **row}
    ranking = _audit_rankings(docs["paired_cal.json"], docs["cal_pairs.json"], docs["cal_pair_equality.json"], checks)
    comparisons = {}
    for seed in SEEDS:
        for mode in MODES:
            ce, contrast = f"{seed}_ce_{mode}", f"{seed}_contrast_{mode}"
            comparisons[f"{seed}_{mode}"] = {
                "a_model": ce, "b_model": contrast,
                "a_selected_epoch": models[ce]["selected_epoch"], "b_selected_epoch": models[contrast]["selected_epoch"],
                "same_selected_epoch": models[ce]["selected_epoch"] == models[contrast]["selected_epoch"],
                **_compare_blobs(blobs[ce], blobs[contrast]),
            }
    return {"status": "PASS", "scope": SCOPE, "producer_github_sha": expected_github_sha,
            "producer_export_status": status["status"], "experiment_completion_certified": False,
            "immutable_helper_sha256": dict(HELPER_SHA256), "auditor_numpy_version": np.__version__,
            "inspected_metadata_sha256": {name: _sha(value) for name, value in sorted(raw.items())},
            "models": model_reports, "model_count": len(models), "total_parameters": PARAMETERS * len(models),
            "recorded_initial_sha256_by_seed": initial, "schedules": schedule,
            "pair_plans": plan_reports, "pair_equality_receipts": equality_reports,
            "paired_cal": ranking, "ce_vs_contrast_weights": comparisons,
            "freeze_receipts_consistent": True, "execution_chronology_independently_observed": False,
            "checks": dict(sorted(checks.counts.items())),
            "limitations": [
                "No captions, private_predictions.json, results.json, source coordinates, DEV/TEST receipts, Torch inference or optimization were read or run.",
                "Donors and exact schedules were reconstructed from exported anchor metadata/reference hashes; the captions and tokenization behind those metadata were not recomputed.",
                "Source receipt linkage and clock hashes were checked. Common masks/features and geometry identity remain producer receipts, except hashes of masks whose all-zero/all-visible contents are determined by their counts.",
                "The final freeze flags and audited code guard support the declared evaluation order; files alone do not independently observe runtime chronology.",
                "Paired CAL is teacher-forced discrimination with common masks, using unweighted mean per anchor; it is not the original-source token-weighted NLL used for checkpoint selection or semantic generation accuracy.",
                "Initial hashes, reload_exact and intermediate loss histories are producer receipts. Intermediate checkpoint tensors and optimizer states were not exported for independent reconstruction.",
                "CE/contrast parameter distances are measured, including nuisance. Different selected epochs or accumulated floating-point effects are not automatically attributed to one cause.",
                "A partial_failure export can pass completed training/ranking contracts without certifying a completed experiment or final transfer.",
            ]}


def audit_training_and_pairs(extract_dir, expected_github_sha=PRODUCER_COMMIT):
    """Audit the published T52 implementation; explicit commit override permits a rerun."""
    return _safe_call(_audit_training_and_pairs, extract_dir, expected_github_sha)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extract_dir", type=Path)
    parser.add_argument("--expected-github-sha", default=PRODUCER_COMMIT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output and args.output.resolve().is_relative_to(args.extract_dir.resolve()):
        parser.error("output must stay outside the immutable extracted payload")
    try:
        report = audit_training_and_pairs(args.extract_dir, args.expected_github_sha)
        encoded = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(encoded, encoding="utf-8")
        else:
            sys.stdout.write(encoded)
        return 0
    except Exception as exc:
        result = {"status": "FAIL", "scope": SCOPE, "exception_class": type(exc).__name__}
        if type(exc) is AssertionError:
            result["safe_error"] = str(exc)
        print(json.dumps(result))
        return 1


if __name__ == "__main__":
    sys.exit(main())
