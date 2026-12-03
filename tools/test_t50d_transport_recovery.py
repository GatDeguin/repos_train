"""Network-free guard tests using explicit artificial unit fixtures.

These fixtures are not camera/corpus data or training results. Real .pose decode
is exercised only by the separate authorized acquisition run.
"""
import copy
import json
import os
import pathlib
import tempfile
import types
import unittest
from urllib.error import HTTPError

import numpy as np
import t50d_transport_recovery as target


HERE = pathlib.Path(__file__).resolve().parent
CATALOG = pathlib.Path(os.environ.get("T50D_TEST_CATALOG", str(HERE.parent / "docs/catalog/lsat.json")))
PLAN = HERE / "t50d_recovery_plan.json"


def fixture_decoded(frames=3, fps=29.97, hands=True):
    result = {
        "xy": np.zeros((frames, 75, 2), np.float32), "mask": np.ones((frames, 75), np.bool_),
        "confidence": np.ones((frames, 75), np.float32), "z_source": np.zeros((frames, 75), np.float32),
        "z_mask": np.ones((frames, 75), np.bool_), "face_xy": np.zeros((frames, 468, 2), np.float32),
        "face_mask": np.ones((frames, 468), np.bool_), "face_confidence": np.ones((frames, 468), np.float32),
        "face_z_source": np.zeros((frames, 468), np.float32), "face_z_mask": np.ones((frames, 468), np.bool_),
        "source_dimensions": np.array([1920, 1080], np.float32), "fps": fps,
        "components": {"POSE_LANDMARKS": 33, "FACE_LANDMARKS": 468,
                       "LEFT_HAND_LANDMARKS": 21, "RIGHT_HAND_LANDMARKS": 21},
    }
    if not hands:
        for key in ("mask", "z_mask"):
            result[key][:, 33:] = False
    return result


class FixtureDownloader:
    def __init__(self, error=None):
        self.error = error
        self.calls = 0

    def fetch(self, url, limit):
        self.calls += 1
        if not url.startswith(target.SOURCE_BASE + "poses/"):
            raise AssertionError("unpinned request")
        if self.error is not None:
            raise self.error
        return types.SimpleNamespace(body=b"UNIT_FIXTURE_NOT_CORPUS", attempts=1)


def fixture_binary_check(row, kind, raw):
    if row["dataset"] != "lsat" or kind != "pose" or raw != b"UNIT_FIXTURE_NOT_CORPUS":
        raise AssertionError("unit fixture contract")


class PlanGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = target.load_plan(PLAN, CATALOG)
        cls.catalog = json.loads(CATALOG.read_bytes())["rows"]

    def test_exact_frozen_denominator(self):
        self.assertEqual(len(self.plan["rows"]), 233)
        self.assertEqual(sum(int(r["n_frames"]) for r in self.plan["rows"]), 54420)
        self.assertEqual(len({r["video_ref"] for r in self.plan["rows"]}), 3)

    def test_changed_plan_fails_before_transport(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "changed.json"
            path.write_bytes(PLAN.read_bytes() + b" ")
            with self.assertRaisesRegex(target.ContractError, "hash_mismatch"):
                target.load_plan(path, CATALOG)

    def test_TEST_and_DEV_ids_refused(self):
        for split in ("dev", "test"):
            row = next(r for r in self.catalog if r["split"] == split)
            with self.assertRaisesRegex(target.ContractError, "only_official_TRAIN"):
                target.validate_selected_rows([row], self.catalog, set())

    def test_full_calibration_recording_refused(self):
        cal = set(self.plan["historical_calibration_recordings"])
        row = next(r for r in self.catalog if r["video_ref"] in cal)
        with self.assertRaisesRegex(target.ContractError, "CAL_recording_forbidden"):
            target.validate_selected_rows([row], self.catalog, cal)

    def test_metadata_mismatch_and_duplicate_refused(self):
        row = copy.deepcopy(self.plan["rows"][0])
        row["n_frames"] = str(int(row["n_frames"]) + 1)
        with self.assertRaisesRegex(target.ContractError, "differs_from_pinned_catalog"):
            target.validate_selected_rows([row], self.catalog, set())
        row = self.plan["rows"][0]
        with self.assertRaisesRegex(target.ContractError, "duplicate_selected_id"):
            target.validate_selected_rows([row, row], self.catalog, set())


class ReceiptGuards(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.private = pathlib.Path(self.temp.name)
        self.row = {"id": "unit_fixture", "split": "train", "video_ref": "unit_recording",
                    "pose_file": "poses/1/unit.pose", "n_frames": "3", "fps": "29.97"}

    def acquire(self, decoded=None, downloader=None, deadline=10.):
        return target.acquire_one(self.row, downloader or FixtureDownloader(),
                                  lambda _: fixture_decoded() if decoded is None else decoded,
                                  fixture_binary_check, self.private, deadline, now=lambda: 1.)

    def test_no_hands_is_diagnostic_not_quality_rejection(self):
        r = self.acquire(fixture_decoded(hands=False))
        self.assertEqual(r["status"], "decoded_validated")
        self.assertTrue(r["decoded_diagnostics"]["no_hand_observed"])
        self.assertFalse(r["decoded_diagnostics"]["quality_filter_applied"])
        self.assertTrue(r["source_bytes_received"])
        self.assertEqual(r["source_sha256"], target.sha(b"UNIT_FIXTURE_NOT_CORPUS"))

    def test_transport_failure_retains_null_observation_no_fake_zero(self):
        d = FixtureDownloader(HTTPError("https://unit.invalid", 429, "retry", {}, None))
        r = self.acquire(downloader=d)
        self.assertEqual(r["status"], "transport_failed")
        self.assertFalse(r["source_bytes_received"])
        self.assertIsNone(r["observed_frames"])
        self.assertIsNone(r["observed_fps"])
        self.assertIsNone(r["source_sha256"])
        self.assertIsNone(r["attempts"])
        self.assertEqual(r["http_status"], 429)
        self.assertNotIn("decoded_diagnostics", r)
        self.assertEqual(list(self.private.iterdir()), [])

    def test_nonfinite_decoding_rejected_but_source_hash_retained(self):
        x = fixture_decoded()
        x["xy"][0, 0, 0] = np.nan
        r = self.acquire(x)
        self.assertEqual(r["status"], "decode_failed")
        self.assertTrue(r["source_bytes_received"])
        self.assertFalse(r["decoded"])
        self.assertIsNone(r["observed_frames"])
        self.assertIsNotNone(r["source_sha256"])
        self.assertFalse(any(self.private.glob("*.npz")))

    def test_masked_nonzero_and_confidence_mask_inconsistency_refused(self):
        x = fixture_decoded(hands=False)
        x["xy"][0, 33, 0] = 1
        with self.assertRaisesRegex(target.ContractError, "nonzero_masked"):
            target.array_diagnostics(x)
        x = fixture_decoded()
        x["confidence"][0, 0] = 0
        with self.assertRaisesRegex(target.ContractError, "inconsistent_explicit_mask"):
            target.array_diagnostics(x)

    def test_annotation_mismatch_has_real_observation_and_rejection(self):
        r = self.acquire(fixture_decoded(frames=4, fps=30.5))
        self.assertEqual(r["status"], "annotation_validation_failed")
        self.assertEqual(r["observed_frames"], 4)
        self.assertEqual(r["observed_fps"], 30.5)
        self.assertTrue(r["decoded"])
        self.assertFalse(r["frame_count_matches"])
        self.assertFalse(r["fps_matches"])

    def test_exhausted_global_budget_starts_no_download(self):
        d = FixtureDownloader()
        r = self.acquire(downloader=d, deadline=.5)
        self.assertEqual(d.calls, 0)
        self.assertEqual(r["status"], "not_attempted_budget_exhausted")
        self.assertIsNone(r["observed_frames"])

    def test_receipt_export_contains_no_geometry_values(self):
        r = self.acquire()
        payload = target.canonical(r)
        self.assertIn(b"array_sha256", payload)
        self.assertNotIn(b"UNIT_FIXTURE_NOT_CORPUS", payload)
        self.assertNotIn(b'"xy":[', payload)
        self.assertFalse(any(isinstance(v, np.ndarray) for v in r.values()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
