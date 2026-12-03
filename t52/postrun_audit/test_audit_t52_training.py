"""Synthetic tests only: no T52 payload, captions, corpus, or Torch are read.

Run from this directory with: python -m unittest -v test_audit_t52_training
These tests exercise positive contracts and material receipt corruption; they
do not claim to certify an experiment that has not yet been opened.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

import audit_t52_training as audit


def digest(value):
    return hashlib.sha256(value).hexdigest()


def pair_fixture():
    # A has a deliberately poor local donor and a perfect cross-recording one.
    # B has no different-reference local donor and must fall back to the cohort.
    # C exercises exact distance ties between different-reference local donors.
    specs = [
        ("a0", "A", "ref0", 1.0, 1), ("a1", "A", "ref1", 8.0, 8),
        ("b0", "B", "ref2", 1.0, 1), ("b1", "B", "ref2", 2.0, 2),
        ("c0", "C", "ref3", 3.0, 3), ("c1", "C", "ref4", 3.0, 3),
        ("c2", "C", "ref5", 3.0, 3),
    ]
    ids = [v[0] for v in specs]
    metadata = {v[0]: v[1:] for v in specs}
    receipts = {}
    for index, (cid, episode, _reference, _duration, _length) in enumerate(specs):
        source_hash = digest(("source:" + cid).encode())
        receipts[cid] = {"id": cid, "episode": episode, "split": "train", "status": "admitted",
                         "sha256": source_hash, "expected_sha256": source_hash,
                         "cache_sha256": digest(("cache:" + cid).encode()),
                         "frames": 49 + index, "fps": 25.02}
    plan = []
    for cid in ids:
        episode, reference, duration, length = metadata[cid]
        local = [j for j in ids if metadata[j][0] == episode and metadata[j][1] != reference]
        possible = local or [j for j in ids if metadata[j][1] != reference]
        choices = []
        for candidate in possible:
            donor = metadata[candidate]
            dist = abs(math.log(duration / donor[2])) + abs(math.log(length / donor[3]))
            choices.append((dist, digest((cid + "\0" + candidate).encode()), candidate))
        distance, tie_hash, did = sorted(choices)[0]
        de, dr, dd, dl = metadata[did]
        plan.append({"anchor": cid, "donor": did, "same_recording": bool(local),
                     "anchor_recording": episode, "donor_recording": de,
                     "anchor_reference_sha256": digest(reference.encode()),
                     "donor_reference_sha256": digest(dr.encode()),
                     "anchor_duration": duration, "donor_duration": dd,
                     "anchor_target_tokens_including_eos": length, "donor_target_tokens_including_eos": dl,
                     "distance": distance, "tie_break_sha256": tie_hash})
    return ids, receipts, plan


def replace_donor(plan, index, did):
    """Make a self-consistent but potentially nonminimal donor declaration."""
    row = plan[index]
    d = next(r for r in plan if r["anchor"] == did)
    row["donor"] = did
    for suffix in ("recording", "reference_sha256", "duration", "target_tokens_including_eos"):
        row["donor_" + suffix] = d["anchor_" + suffix]
    row["same_recording"] = row["anchor_recording"] == row["donor_recording"]
    row["distance"] = (abs(math.log(row["anchor_duration"] / row["donor_duration"]))
                       + abs(math.log(row["anchor_target_tokens_including_eos"] / row["donor_target_tokens_including_eos"])))
    row["tie_break_sha256"] = digest((row["anchor"] + "\0" + did).encode())


def equality_fixture(plan, receipts):
    rows = []
    for index, pair in enumerate(plan):
        cid, did = pair["anchor"], pair["donor"]
        mask = np.zeros((48, 104), dtype=np.bool_)
        if index:
            mask[:index, :10] = True
            mask[:index, 33:35] = True
        ix = np.rint(np.linspace(0, receipts[cid]["frames"] - 1, 48)).astype(np.int64)
        clock_hash = digest((ix.astype(np.float64) / float(receipts[cid]["fps"])).astype("<f8").tobytes())
        mask_hash = digest(mask.tobytes())
        feature_hash = digest((mask_hash + clock_hash + str(pair["anchor_duration"])).encode())
        rows.append({"anchor": cid, "donor": did,
                     "anchor_source_sha256": receipts[cid]["sha256"], "donor_source_sha256": receipts[did]["sha256"],
                     "common_visible_points": int(mask.sum()), "common_visible_frames": int(mask.any(1).sum()),
                     "common_visible_hand_points": int(mask[:, 33:75].sum()), "common_mask_sha256": mask_hash,
                     "anchor_clock_sha256": clock_hash, "shared_duration": pair["anchor_duration"],
                     "nuisance_positive_sha256": feature_hash, "nuisance_negative_sha256": feature_hash,
                     "nuisance_byte_identical": True, "geometry_identical": index == 0})
    return rows


def independent_aggregate(rows):
    n = len(rows)
    wins, ties, losses = (sum(r["outcome"] == category for r in rows) for category in ("win", "tie", "loss"))
    return {"anchors": n, "wins": wins, "ties": ties, "losses": losses,
            "ranking_half_credit_ties": (wins + ties / 2) / n,
            "positive_mean_nll_macro_anchor": float(np.mean([r["positive_mean_target_nll"] for r in rows])),
            "negative_mean_nll_macro_anchor": float(np.mean([r["negative_mean_target_nll"] for r in rows])),
            "mean_margin": float(np.mean([r["margin_negative_minus_positive"] for r in rows]))}


def ranking_fixture(plan, nuisance=False):
    tol = audit.RANK_TOLERANCE
    # Includes the positive/negative boundaries and the immediately adjacent floats.
    values = [(0.0, 0.0), (0.0, tol), (tol, 0.0),
              (0.0, np.nextafter(tol, math.inf).item()),
              (np.nextafter(tol, math.inf).item(), 0.0), (8.0, 10.0), (9.0, 6.0)]
    rows = []
    for index, pair in enumerate(plan):
        pos, neg = (float(index), float(index)) if nuisance else values[index]
        margin = neg - pos
        outcome = "tie"
        if margin > tol:
            outcome = "win"
        if margin < -tol:
            outcome = "loss"
        rows.append({"anchor": pair["anchor"], "donor": pair["donor"], "recording": pair["anchor_recording"],
                     "positive_mean_target_nll": pos, "negative_mean_target_nll": neg,
                     "margin_negative_minus_positive": margin, "outcome": outcome})
    return {"by_anchor": rows, "summary": independent_aggregate(rows), "tie_tolerance_nll": tol,
            "by_recording": {ep: independent_aggregate([r for r in rows if r["recording"] == ep])
                             for ep in {p["anchor_recording"] for p in plan}},
            "scope": "Synthetic conditional ranking only"}


def history_fixture(arm="ce", mode="relation"):
    losses = [9.0, 8.0, 7.0, 6.0, 6.0, 6.5, 7.0, 7.0, 8.0, 8.0, 9.0, 9.0]
    return {"seed": audit.SEEDS[0], "arm": arm, "mode": mode, "selected_epoch": 4,
            "minimum_cal_nll": 6.0, "parameters": audit.PARAMETERS,
            "initial_state_sha256": "1" * 64, "sha256": "2" * 64,
            "fit_steps": audit.STEPS, "train_seconds": 12.0, "reload_exact": True,
            "selection": audit.SELECTION_RULE,
            "history": [{"epoch": i + 1, "fit_online_token_nll": 5.0, "fit_tokens": audit.FIT_TOKENS,
                         "cal_token_nll": loss, "cal_target_tokens": audit.CAL_TOKENS,
                         "fit_online_contrast_mean": math.log(2) if arm == "contrast" else None,
                         "contrast_anchors": audit.FIT_COUNT if arm == "contrast" else 0}
                        for i, loss in enumerate(losses)]}


def safetensors_fixture(path, edits=None):
    helper, _features = audit._helpers()
    header, body, offset = {}, [], 0
    for name, shape in helper.expected_shapes().items():
        values = np.ones(math.prod(shape), dtype="<f4")
        for index, value in (edits or {}).get(name, []):
            values[index] = value
        data = values.tobytes()
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + len(data)]}
        body.append(data)
        offset += len(data)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(body))


class PairPlanTests(unittest.TestCase):
    def setUp(self):
        self.ids, self.receipts, self.plan = pair_fixture()

    def check(self, plan=None):
        return audit._audit_plan(self.plan if plan is None else plan, self.ids, self.receipts, audit._Checks())

    def test_exact_plan_local_preference_global_fallback_and_ties(self):
        _catalog, result = self.check()
        self.assertEqual(self.plan[0]["donor"], "a1")
        self.assertFalse(self.plan[2]["same_recording"])
        self.assertEqual(result["anchors"], 7)
        self.assertEqual(result["same_recording_pairs"], 5)
        self.assertTrue(result["donor_selection_reconstructed_exactly"])
        candidates = [r for r in self.plan[4:] if r["anchor"] != "c0"]
        self.assertEqual(self.plan[4]["donor"], min(candidates, key=lambda r: digest(("c0\0" + r["anchor"]).encode()))["anchor"])

    def test_closer_global_donor_cannot_replace_available_local(self):
        replace_donor(self.plan, 0, "b0")
        with self.assertRaisesRegex(AssertionError, "same-recording"):
            self.check()

    def test_self_consistent_nonminimum_global_donor_rejected(self):
        replace_donor(self.plan, 2, "a1")
        with self.assertRaisesRegex(AssertionError, "donor minimum"):
            self.check()

    def test_equal_distance_wrong_hash_winner_rejected(self):
        wrong = next(i for i in ("c1", "c2") if i != self.plan[4]["donor"])
        replace_donor(self.plan, 4, wrong)
        with self.assertRaisesRegex(AssertionError, "donor minimum"):
            self.check()

    def test_missing_field_order_reference_and_donor_metadata_corruptions(self):
        mutations = [lambda p: p[0].pop("distance"),
                     lambda p: p.reverse(),
                     lambda p: p[0].__setitem__("anchor_reference_sha256", "invalid"),
                     lambda p: p[0].__setitem__("donor_duration", 77.0),
                     lambda p: p[0].__setitem__("donor_target_tokens_including_eos", True),
                     lambda p: p[0].__setitem__("anchor_duration", float("nan")),
                     lambda p: p[0].__setitem__("distance", p[0]["distance"] + 0.01),
                     lambda p: p[0].__setitem__("tie_break_sha256", "0" * 64)]
        for mutation in mutations:
            with self.subTest(mutation=mutations.index(mutation)):
                plan = copy.deepcopy(self.plan)
                mutation(plan)
                with self.assertRaises(AssertionError):
                    self.check(plan)


class EqualityTests(unittest.TestCase):
    def setUp(self):
        self.ids, self.receipts, self.plan = pair_fixture()
        self.rows = equality_fixture(self.plan, self.receipts)

    def check(self, rows=None):
        return audit._audit_equality(self.rows if rows is None else rows, self.plan, self.receipts, audit._Checks())

    def test_clock_reconstruction_and_annotation_duration_are_distinct(self):
        self.assertNotEqual(self.plan[0]["anchor_duration"], self.receipts["a0"]["frames"] / self.receipts["a0"]["fps"])
        result = self.check()
        self.assertEqual(result["zero_common_support_pairs"], 1)
        self.assertEqual(result["anchor_clock_hashes_reconstructed"], 7)
        self.assertFalse(result["geometry_reextracted"])

    def test_all_visible_known_mask(self):
        row = self.rows[1]
        row.update(common_visible_points=4992, common_visible_frames=48, common_visible_hand_points=2016,
                   common_mask_sha256=digest(np.ones((48, 104), dtype=np.bool_).tobytes()))
        self.check()

    def test_corrupt_visibility_hash_clock_source_and_identity_rejected(self):
        mutations = [lambda r: r[0].__setitem__("geometry_identical", False),
                     lambda r: r[0].__setitem__("common_mask_sha256", "0" * 64),
                     lambda r: r[1].__setitem__("common_visible_points", 105),
                     lambda r: r[1].__setitem__("common_visible_hand_points", 43),
                     lambda r: r[1].__setitem__("anchor_clock_sha256", "0" * 64),
                     lambda r: r[1].__setitem__("anchor_source_sha256", "0" * 64),
                     lambda r: r[1].__setitem__("nuisance_negative_sha256", "0" * 64),
                     lambda r: r[1].__setitem__("nuisance_byte_identical", False),
                     lambda r: r[1].__setitem__("shared_duration", 99.0),
                     lambda r: r[1].__setitem__("common_visible_frames", True)]
        for index, mutate in enumerate(mutations):
            with self.subTest(corruption=index):
                rows = copy.deepcopy(self.rows)
                mutate(rows)
                with self.assertRaises(AssertionError):
                    self.check(rows)

    def test_reused_mask_hash_cannot_claim_different_counts(self):
        self.rows[2]["common_mask_sha256"] = self.rows[1]["common_mask_sha256"]
        with self.assertRaisesRegex(AssertionError, "same common mask"):
            self.check()


class ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = [f"synthetic_{i:04d}" for i in range(audit.FIT_COUNT)]
        cls.catalog = {cid: {"length": 1 + (i * 19) % 123} for i, cid in enumerate(cls.ids)}
        _helper, features = audit._helpers()
        cls.schedules = {str(seed): features.bucket_schedule([cls.catalog[i]["length"] + 1 for i in cls.ids], seed, audit.EPOCHS, audit.BATCH)
                         for seed in audit.SEEDS}

    def check(self, schedules):
        return audit._audit_schedules(schedules, self.ids, self.catalog, audit._Checks())

    def test_4150_indices_130_batches_12_epochs_1560_steps(self):
        report = self.check(self.schedules)
        self.assertEqual(report["FIT_indices_per_epoch"], 4150)
        self.assertEqual(report["batches_per_epoch"], 130)
        self.assertEqual(report["steps_per_model"], 1560)
        self.assertEqual(sorted(map(len, self.schedules[str(audit.SEEDS[0])][0])), [22] + [32] * 129)

    def test_duplicate_membership_rejected(self):
        agenda = copy.deepcopy(self.schedules)
        agenda[str(audit.SEEDS[0])][0][0][0] = agenda[str(audit.SEEDS[0])][0][0][1]
        with self.assertRaisesRegex(AssertionError, "index once"):
            self.check(agenda)

    def test_order_corruption_preserving_membership_rejected(self):
        agenda = copy.deepcopy(self.schedules)
        agenda[str(audit.SEEDS[0])][0][0].reverse()
        with self.assertRaisesRegex(AssertionError, "exact schedule"):
            self.check(agenda)


class RankingTests(unittest.TestCase):
    def setUp(self):
        _ids, receipts, self.plan = pair_fixture()
        self.equality = equality_fixture(self.plan, receipts)

    def check(self, report, name="511203_ce_relation"):
        return audit._audit_rankings({name: report}, self.plan, self.equality, audit._Checks(), (name,))[name]

    def test_inclusive_tolerance_sign_half_credit_and_macro_anchor(self):
        report = ranking_fixture(self.plan)
        result = self.check(report)
        self.assertEqual((result["summary"]["wins"], result["summary"]["ties"], result["summary"]["losses"]), (2, 3, 2))
        self.assertEqual(result["summary"]["ranking_half_credit_ties"], 0.5)
        recording_average = np.mean([r["positive_mean_nll_macro_anchor"] for r in report["by_recording"].values()])
        self.assertNotAlmostEqual(result["summary"]["positive_mean_nll_macro_anchor"], recording_average)

    def test_nuisance_all_ties_without_requiring_zero_margin(self):
        report = ranking_fixture(self.plan, nuisance=True)
        report["by_anchor"][1].update(positive_mean_target_nll=0.0, negative_mean_target_nll=1e-6,
                                      margin_negative_minus_positive=1e-6)
        report["summary"] = independent_aggregate(report["by_anchor"])
        report["by_recording"]["A"] = independent_aggregate(report["by_anchor"][:2])
        result = self.check(report, "511203_contrast_nuisance")
        self.assertEqual(result["summary"]["ties"], 7)
        self.assertEqual(result["maximum_absolute_margin"], 1e-6)

    def test_nuisance_non_tie_rejected(self):
        with self.assertRaisesRegex(AssertionError, "nuisance pairs tie"):
            self.check(ranking_fixture(self.plan), "511204_ce_nuisance")

    def test_identical_geometry_requires_tie(self):
        self.equality[5]["geometry_identical"] = True
        with self.assertRaisesRegex(AssertionError, "identical geometry"):
            self.check(ranking_fixture(self.plan))

    def test_margins_outcomes_denominators_and_missing_rows_rejected(self):
        mutations = [lambda r: r["by_anchor"][1].__setitem__("outcome", "win"),
                     lambda r: r["by_anchor"][3].__setitem__("margin_negative_minus_positive", 0.0),
                     lambda r: r["summary"].__setitem__("anchors", 144),
                     lambda r: r["summary"].__setitem__("ranking_half_credit_ties", 2 / 7),
                     lambda r: r["by_recording"]["C"].__setitem__("mean_margin", 77),
                     lambda r: r["by_anchor"].pop(),
                     lambda r: r.__setitem__("tie_tolerance_nll", 1e-5),
                     lambda r: r["by_anchor"][0].__setitem__("positive_mean_target_nll", float("nan"))]
        for index, mutation in enumerate(mutations):
            with self.subTest(corruption=index):
                report = ranking_fixture(self.plan)
                mutation(report)
                with self.assertRaises(AssertionError):
                    self.check(report)

    def test_all_twelve_ranking_models_required(self):
        with self.assertRaisesRegex(AssertionError, "all model"):
            audit._audit_rankings({}, self.plan, self.equality, audit._Checks())


class HistoryTests(unittest.TestCase):
    def check(self, record):
        return audit._validate_history(record, audit.SEEDS[0], record["arm"], record["mode"],
                                       audit.FIT_TOKENS, audit.CAL_TOKENS, audit._Checks())

    def test_ce_contrast_and_earliest_exact_minimum(self):
        for arm in audit.ARMS:
            report = self.check(history_fixture(arm, "nuisance"))
            self.assertEqual(report["minimum_tie_epochs"], [4, 5])
            self.assertEqual(report["contrast_anchors_per_epoch"], 4150 if arm == "contrast" else 0)
            if arm == "contrast":
                self.assertEqual(report["nuisance_contrast_max_abs_difference_from_log2"], 0)

    def test_late_tie_wrong_denominators_steps_missing_epoch_rejected(self):
        mutations = [lambda r: r.__setitem__("selected_epoch", 5),
                     lambda r: r.__setitem__("fit_steps", 1559),
                     lambda r: r["history"].pop(),
                     lambda r: r["history"][0].__setitem__("fit_tokens", 132972),
                     lambda r: r["history"][0].__setitem__("cal_target_tokens", 4717),
                     lambda r: r["history"][0].__setitem__("contrast_anchors", 4149),
                     lambda r: r["history"][0].__setitem__("fit_online_contrast_mean", None)]
        for index, mutation in enumerate(mutations):
            with self.subTest(corruption=index):
                record = history_fixture("contrast")
                mutation(record)
                with self.assertRaises(AssertionError):
                    self.check(record)

    def test_ce_cannot_claim_contrast_term(self):
        record = history_fixture()
        record["history"][0]["fit_online_contrast_mean"] = 0.1
        with self.assertRaisesRegex(AssertionError, "CE has no contrast"):
            self.check(record)


class WeightsAndPrivacyTests(unittest.TestCase):
    def test_exact_architecture_and_one_ulp_difference(self):
        with tempfile.TemporaryDirectory(prefix="t52_synthetic_") as folder:
            a, b = Path(folder) / "a.safetensors", Path(folder) / "b.safetensors"
            safetensors_fixture(a)
            safetensors_fixture(b, {"src.bias": [(0, np.nextafter(np.float32(1), np.float32(2)))]})
            report = audit.compare_weights(a, b)
            self.assertEqual(report["parameters"], 216144)
            self.assertEqual(report["tensors"], 21)
            self.assertEqual(report["changed_numeric_parameters"], 1)
            self.assertEqual(report["max_abs"], 2 ** -23)
            self.assertEqual(report["l2"], 2 ** -23)
            self.assertFalse(report["all_tensor_payload_bytes_equal"])

    def test_signed_zero_changes_hash_but_has_zero_numeric_distance(self):
        with tempfile.TemporaryDirectory(prefix="t52_synthetic_") as folder:
            a, b = Path(folder) / "a.safetensors", Path(folder) / "b.safetensors"
            safetensors_fixture(a, {"src.bias": [(0, 0.0)]})
            safetensors_fixture(b, {"src.bias": [(0, -0.0)]})
            report = audit.compare_weights(a, b)
            self.assertFalse(report["file_sha256_equal"])
            self.assertFalse(report["all_tensor_payload_bytes_equal"])
            self.assertTrue(report["all_tensor_values_equal"])
            self.assertEqual(report["changed_numeric_parameters"], 0)
            self.assertEqual(report["l2"], 0)

    def test_nonfinite_and_truncated_weights_rejected(self):
        with tempfile.TemporaryDirectory(prefix="t52_synthetic_") as folder:
            a, b = Path(folder) / "a.safetensors", Path(folder) / "b.safetensors"
            safetensors_fixture(a)
            safetensors_fixture(b, {"src.bias": [(0, float("nan"))]})
            with self.assertRaisesRegex(AssertionError, "finite model weights"):
                audit.compare_weights(a, b)
            b.write_bytes(a.read_bytes()[:-1])
            with self.assertRaises(AssertionError):
                audit.compare_weights(a, b)

    def test_helper_hash_checked_before_execution(self):
        with tempfile.TemporaryDirectory(prefix="t52_synthetic_") as folder:
            p = Path(folder) / "bad_helper.py"
            p.write_text("raise RuntimeError('DO_NOT_LEAK_SYNTHETIC_MARKER')\n")
            with self.assertRaisesRegex(AssertionError, "immutable helper hash") as caught:
                audit._safe_call(audit._load_verified, p, "0" * 64, "_synthetic_bad_helper")
            self.assertNotIn("DO_NOT_LEAK", str(caught.exception))

    def test_public_errors_do_not_echo_private_input_values(self):
        marker = "DO_NOT_LEAK_SYNTHETIC_MARKER"
        def fail():
            raise ValueError(marker)
        with self.assertRaises(AssertionError) as caught:
            audit._safe_call(fail)
        self.assertNotIn(marker, str(caught.exception))
        with self.assertRaises(AssertionError) as caught:
            audit.audit_training_and_pairs(marker, expected_github_sha=marker)
        self.assertNotIn(marker, str(caught.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
