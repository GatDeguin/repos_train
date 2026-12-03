"""Synthetic engineering checks only; no natural LSA data or network acquisition.

The tiny source contract below is deliberately patched in tests, so these
fixtures cannot be confused with evidence from the pinned official corpus.
The real pose-format writer and existing decoder exercise binary round trips.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = pathlib.Path(__file__).resolve().parents[1]
REVISION = "2d50746aac2d6640a5d955e26264424b93401a28"
BASE = "https://huggingface.co/datasets/pedroodb/glosl-lsat/resolve/" + REVISION + "/"
CAPTION = "SYNTHETIC CAPTION; no natural LSA evidence"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class NoNetwork:
    def get(self, url, limit):
        raise AssertionError("synthetic check attempted forbidden network access")


class SyntheticFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.manifest_path = self.root / "manifest.json"
        self.annotations = self.root / "annotations.csv"
        self.catalog = self.root / "catalog.json"
        self.cache = self.root / "private-cache"
        self.out = self.root / "private-results"
        self.rows = []
        for name, split, recording in (
            ("synthetic-train-a", "train", "synthetic-recording-a"),
            ("synthetic-train-b", "train", "synthetic-recording-b"),
            ("synthetic-reserved", "train", "synthetic-recording-reserved"),
            ("synthetic-dev", "dev", "synthetic-recording-dev"),
            ("synthetic-test", "test", "synthetic-recording-test"),
        ):
            self.rows.append(dict(
                id=name, split=split, text=CAPTION, signer="", video_ref=recording,
                start="0", end="0.08", fps="25", n_frames="2",
                pose_file="poses/0000/" + name + ".pose",
                video_file="videos/0000/" + name + ".mp4",
            ))
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=list(self.rows[0]))
        writer.writeheader()
        writer.writerows(self.rows)
        raw = output.getvalue().encode("utf-8")
        self.annotations.write_bytes(raw)
        self.annotation_sha = digest(raw)
        self.catalog_value = dict(
            schema=1, revision=REVISION, source_annotation_sha256=self.annotation_sha,
            rows=[{k: v for k, v in row.items() if k != "text"} for row in self.rows],
        )
        self.catalog.write_text(json.dumps(self.catalog_value), encoding="utf-8")
        fields = ("id", "video_ref", "split", "n_frames", "fps", "pose_file")
        self.manifest = dict(
            schema="t73-train-cache-v1", revision=REVISION,
            annotations_sha256=self.annotation_sha,
            scope="historical_train_fit_only",
            reserved_recordings=["synthetic-recording-reserved"],
            rows=[{k: row[k] for k in fields} for row in reversed(self.rows[:2])],
        )
        try:
            self.pipeline = importlib.import_module("t73_acquire_train_cache")
        except ModuleNotFoundError as error:
            self.fail("T73 private cache acquisition is not implemented: " + str(error))
        for patch in (
            mock.patch.object(self.pipeline, "PINNED_ANNOTATIONS_SHA256", self.annotation_sha),
            mock.patch.object(self.pipeline, "CATALOG_PATH", self.catalog),
            mock.patch.dict(self.pipeline.data.SOURCE["lsat"], {
                "expected": 5, "split": {"train": 3, "dev": 1, "test": 1},
            }),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def write_manifest(self):
        raw = (json.dumps(self.manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
        self.manifest_path.write_bytes(raw)
        return digest(raw)

    def load(self, *, annotations=None, sha=None):
        return self.pipeline.load_manifest(
            self.manifest_path, sha or self.write_manifest(), annotations or self.annotations,
        )

    def acquire(self, *, downloader=None, offline=False, limit=None, annotations=None):
        return self.pipeline.acquire(
            self.manifest_path, self.write_manifest(), annotations or self.annotations,
            self.cache, self.out, limit=limit, offline=offline,
            downloader=downloader or NoNetwork(),
        )

    def assert_no_private_artifacts(self):
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.out.exists())


class SyntheticManifestTests(SyntheticFixture):
    def test_exact_source_rows_are_canonical_and_sorted(self):
        result = self.load()
        self.assertEqual([row["id"] for row in result["rows"]],
                         ["synthetic-train-a", "synthetic-train-b"])
        self.assertEqual(result["rows"][0]["pose_url"],
                         BASE + "poses/0000/synthetic-train-a.pose")
        self.assertEqual(result["rows"][0]["text"], CAPTION)
        self.assertEqual(result["rows"][0]["n_frames"], 2)
        self.assertEqual(result["rows"][0]["fps"], 25.)
        self.assertEqual(result["manifest_sha256"], digest(self.manifest_path.read_bytes()))

    def test_manifest_hash_mismatch_precedes_annotation_read(self):
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "manifest.*SHA256"):
            self.load(sha="0" * 64, annotations=self.root / "not-readable.csv")
        self.assert_no_private_artifacts()

    def test_annotations_bytes_must_match_independent_pin(self):
        self.annotations.write_bytes(self.annotations.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "annotations.*SHA256"):
            self.load()

    def test_empty_manifest_blocks_before_annotations_or_network(self):
        self.manifest["rows"] = []
        with self.assertRaisesRegex(ValueError, "empty.*manifest|manifest.*empty"):
            self.acquire(annotations=self.root / "not-readable.csv")
        self.assert_no_private_artifacts()

    def test_nontrain_split_blocks_before_any_source_or_cache_read(self):
        for split in ("dev", "test"):
            with self.subTest(split=split):
                self.manifest["rows"][0]["split"] = split
                with self.assertRaisesRegex(ValueError, "TRAIN|train"):
                    self.acquire(annotations=self.root / "not-readable.csv")
                self.assert_no_private_artifacts()

    def test_dev_or_test_id_cannot_be_relabelled_as_train(self):
        for source_row in self.rows[3:]:
            with self.subTest(split=source_row["split"]):
                row = {k: source_row[k] for k in self.manifest["rows"][0]}
                row["split"] = "train"
                self.manifest["rows"] = [row]
                with self.assertRaisesRegex(ValueError, "TRAIN|train"):
                    self.acquire()
                self.assert_no_private_artifacts()

    def test_duplicate_ids_are_rejected_before_source_read(self):
        self.manifest["rows"].append(copy.deepcopy(self.manifest["rows"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.acquire(annotations=self.root / "not-readable.csv")
        self.assert_no_private_artifacts()

    def test_reservation_cannot_be_overridden_by_author_prose(self):
        self.manifest["reserved_recordings"].append("synthetic-recording-b")
        self.manifest["author_assertion"] = "This recording is safe and globally blind."
        with self.assertRaises(ValueError):
            self.acquire()
        self.assert_no_private_artifacts()

    def test_reserved_recording_is_rejected_without_author_prose(self):
        self.manifest["reserved_recordings"].append("synthetic-recording-b")
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.acquire()
        self.assert_no_private_artifacts()

    def test_foreign_recording_cannot_borrow_an_admitted_id(self):
        self.manifest["rows"][0]["video_ref"] = "synthetic-recording-a"
        with self.assertRaisesRegex(ValueError, "video_ref|recording"):
            self.acquire()
        self.assert_no_private_artifacts()

    def test_exact_metadata_match_is_required(self):
        original = copy.deepcopy(self.manifest)
        for field, invalid in (
            ("fps", 25.00001), ("n_frames", 3),
            ("pose_file", "poses/0000/synthetic-train-a.pose"),
            ("id", "not-in-pinned-catalog"),
        ):
            with self.subTest(field=field):
                self.manifest = copy.deepcopy(original)
                self.manifest["rows"][0][field] = invalid
                with self.assertRaises(ValueError):
                    self.acquire()
                self.assert_no_private_artifacts()

    def test_wrong_host_revision_or_path_never_reaches_transport(self):
        original = copy.deepcopy(self.manifest)
        for url in (
            "https://foreign.invalid/" + REVISION + "/poses/0000/synthetic-train-b.pose",
            BASE.replace(REVISION, "main") + "poses/0000/synthetic-train-b.pose",
            BASE + "poses/0000/synthetic-train-a.pose",
            BASE + "poses/0000/synthetic-train-b.pose?download=1",
        ):
            with self.subTest(url=url):
                self.manifest = copy.deepcopy(original)
                self.manifest["rows"][0]["pose_url"] = url
                with self.assertRaisesRegex(ValueError, "URL|url"):
                    self.acquire()
                self.assert_no_private_artifacts()

    def test_revision_annotation_pin_and_scope_cannot_be_relabelled(self):
        original = copy.deepcopy(self.manifest)
        for field, invalid in (("revision", "a" * 40),
                               ("annotations_sha256", "0" * 64),
                               ("scope", "globally_blind")):
            with self.subTest(field=field):
                self.manifest = copy.deepcopy(original)
                self.manifest[field] = invalid
                with self.assertRaises(ValueError):
                    self.acquire(annotations=self.root / "not-readable.csv")
                self.assert_no_private_artifacts()

    def test_catalog_tampering_is_detected_against_annotation_bytes(self):
        self.catalog_value["rows"][0]["video_ref"] = "foreign-recording"
        self.catalog.write_text(json.dumps(self.catalog_value), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "catalog"):
            self.acquire()
        self.assert_no_private_artifacts()

    def test_duplicate_json_keys_do_not_override_split(self):
        self.write_manifest()
        raw = self.manifest_path.read_bytes().replace(b'"split": "train"',
                                                     b'"split": "test", "split": "train"', 1)
        self.manifest_path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.load(sha=digest(raw))

    def test_unknown_or_duplicate_reserved_recordings_fail_closed(self):
        for reserved in (["unknown-recording"],
                         ["synthetic-recording-reserved", "synthetic-recording-reserved"]):
            with self.subTest(reserved=reserved):
                self.manifest["reserved_recordings"] = reserved
                with self.assertRaisesRegex(ValueError, "reserved|recording"):
                    self.acquire()
                self.assert_no_private_artifacts()


try:
    import numpy as np
    from pose_format import Pose
    from pose_format.numpy import NumPyPoseBody
    from pose_format.pose_header import PoseHeader, PoseHeaderComponent, PoseHeaderDimensions
except ModuleNotFoundError:
    np = None


def synthetic_pose(*, frames=2, fps=25., width=640, confidence=1., face_points=468):
    layout = (("POSE_LANDMARKS", 33), ("FACE_LANDMARKS", face_points),
              ("LEFT_HAND_LANDMARKS", 21), ("RIGHT_HAND_LANDMARKS", 21))
    components = [PoseHeaderComponent(name, [str(i) for i in range(count)], [], [], "XYZC")
                  for name, count in layout]
    points = sum(count for _, count in layout)
    coordinates = np.full((frames, 1, points, 3), (320., 240., -7.), dtype=np.float32)
    confidence_values = np.full((frames, 1, points), confidence, dtype=np.float32)
    confidence_values[0, 0, 0] = 0.
    confidence_values[0, 0, 33] = 0.
    coordinates[0, 0, 1, 2] = np.nan
    pose = Pose(PoseHeader(0.2, PoseHeaderDimensions(width, 480, 0), components),
                NumPyPoseBody(fps, coordinates, confidence_values))
    output = io.BytesIO()
    pose.write(output)
    return output.getvalue()


@unittest.skipIf(np is None, "synthetic binary round trips require numpy and pose-format")
class SyntheticAcquisitionTests(SyntheticFixture):
    def downloader(self, raw):
        from email.message import Message
        from t41_temporal_downloads import PacedDownloader

        class Response(io.BytesIO):
            status = 200

            def __init__(self, body, url):
                super().__init__(body)
                self.url = url
                self.headers = Message()
                self.headers["Content-Length"] = str(len(body))

            def geturl(self):
                return self.url

        expected_urls = {BASE + "poses/0000/synthetic-train-a.pose",
                         BASE + "poses/0000/synthetic-train-b.pose"}

        def opener(request, timeout):
            if request.full_url not in expected_urls:
                raise AssertionError("transport received a non-admitted source URL")
            return Response(raw, request.full_url)

        return PacedDownloader(opener=opener, requests_per_second=8.)

    def test_original_bytes_and_first_use_pin_survive_offline_resume(self):
        raw = synthetic_pose()
        first = self.acquire(downloader=self.downloader(raw))
        receipt = json.loads((self.out / "private_receipt.json").read_text())
        self.assertEqual(first["acquired_count"], 2)
        self.assertEqual(first["cache_status"], {"downloaded": 2, "hit": 0, "repaired": 0})
        self.assertEqual([row["id"] for row in receipt["rows"]],
                         ["synthetic-train-a", "synthetic-train-b"])
        self.assertEqual(receipt["rows"][0]["text"], CAPTION)
        self.assertEqual(receipt["rows"][0]["cache"]["integrity"], "first_use_pin")
        self.assertEqual(receipt["rows"][0]["cache"]["sha256"], digest(raw))
        self.assertEqual((self.cache / "objects" / digest(raw)).read_bytes(), raw)
        second = self.acquire(offline=True)
        self.assertEqual(second["cache_status"], {"downloaded": 0, "hit": 2, "repaired": 0})
        self.assertEqual(second["decoded_frames"], 4)
        self.assertEqual((self.cache / "objects" / digest(raw)).read_bytes(), raw)
        aggregate_text = (self.out / "aggregate.json").read_text()
        for private in (CAPTION, "synthetic-train", "synthetic-recording", "pose_url", "pose_file"):
            self.assertNotIn(private, aggregate_text)
        self.assertFalse(second["global_blind_evaluation"])
        self.assertEqual(second["evidence_class"], "historical_diagnostic")

    def test_offline_miss_and_corruption_never_fetch_or_repin(self):
        with self.assertRaisesRegex(FileNotFoundError, "offline"):
            self.acquire(offline=True)
        self.assertFalse(list((self.cache / "receipts").glob("*.json")))
        raw = synthetic_pose()
        self.acquire(downloader=self.downloader(raw))
        original_receipts = {p.name: p.read_bytes() for p in (self.cache / "receipts").glob("*.json")}
        (self.cache / "objects" / digest(raw)).write_bytes(b"corrupt")
        with self.assertRaisesRegex(FileNotFoundError, "offline"):
            self.acquire(offline=True)
        self.assertEqual(original_receipts,
                         {p.name: p.read_bytes() for p in (self.cache / "receipts").glob("*.json")})

    def test_changed_download_cannot_repin_an_existing_receipt(self):
        original = synthetic_pose()
        self.acquire(downloader=self.downloader(original))
        (self.cache / "objects" / digest(original)).unlink()
        changed = synthetic_pose(width=800)
        with self.assertRaisesRegex(ValueError, "first-use receipt"):
            self.acquire(downloader=self.downloader(changed))
        self.assertFalse((self.cache / "objects" / digest(changed)).exists())

    def test_limit_is_deterministic_and_default_covers_every_manifest_row(self):
        raw = synthetic_pose()
        limited = self.acquire(downloader=self.downloader(raw), limit=1)
        private = json.loads((self.out / "private_receipt.json").read_text())
        self.assertEqual(limited["selected_count"], 1)
        self.assertEqual(private["rows"][0]["id"], "synthetic-train-a")
        full = self.acquire(downloader=self.downloader(raw))
        self.assertEqual(full["selected_count"], 2)
        self.assertEqual(full["cache_status"], {"downloaded": 1, "hit": 1, "repaired": 0})

    def test_invalid_clock_dimensions_layout_and_confidence_are_not_cached(self):
        for options in (dict(frames=3), dict(fps=30.), dict(width=0),
                        dict(face_points=467), dict(confidence=1.5)):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    self.acquire(downloader=self.downloader(synthetic_pose(**options)), limit=1)
                self.assertFalse(list((self.cache / "receipts").glob("*.json")))
                self.assertFalse(list((self.cache / "objects").iterdir()))

    def test_source_masks_confidence_face_and_z_are_preserved(self):
        row = self.load()["rows"][0]
        decoded, summary = self.pipeline.decode_pose(synthetic_pose(), row)
        self.assertEqual(decoded["xy"].shape, (2, 75, 2))
        self.assertEqual(decoded["face_xy"].shape, (2, 468, 2))
        self.assertFalse(decoded["mask"][0, 0])
        self.assertFalse(decoded["face_mask"][0, 0])
        np.testing.assert_array_equal(decoded["xy"][0, 0], [0., 0.])
        np.testing.assert_array_equal(decoded["xy"][0, 1], [.5, .5])
        self.assertEqual(decoded["confidence"][0, 0], 0.)
        self.assertFalse(decoded["z_mask"][0, 1])
        self.assertEqual(decoded["z_source"][1, 1], -7.)
        self.assertEqual(decoded["face_z_source"][1, 1], -7.)
        self.assertEqual(summary["body_hand_xy_valid"], 149)
        self.assertEqual(summary["body_hand_z_valid"], 148)
        self.assertEqual(summary["face_xy_valid"], 935)
        self.assertEqual(summary["source_dimensions"], [640., 480.])

    def test_fps_is_compared_at_exact_pose_float32_storage_precision(self):
        row = self.load()["rows"][0]
        row["fps"] = 29.97
        _, summary = self.pipeline.decode_pose(synthetic_pose(fps=29.97), row)
        self.assertEqual(summary["fps"], float(np.float32(29.97)))
        with self.assertRaisesRegex(ValueError, "fps"):
            self.pipeline.decode_pose(synthetic_pose(fps=29.971), row)

    def test_cache_and_private_receipt_directory_must_stay_outside_git(self):
        repo = self.root / "repo"
        repo.mkdir()
        (repo / ".git").mkdir()
        for which in ("cache", "out"):
            with self.subTest(which=which):
                old = getattr(self, which)
                setattr(self, which, repo / which)
                try:
                    with self.assertRaisesRegex(ValueError, "outside Git"):
                        self.acquire(downloader=self.downloader(synthetic_pose()))
                finally:
                    setattr(self, which, old)

    def test_invalid_limit_does_not_initialize_cache_or_transport(self):
        for limit in (0, -1, True, 1.5):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    self.acquire(limit=limit)
                self.assert_no_private_artifacts()


class SyntheticCliTests(unittest.TestCase):
    def test_empty_pinned_manifest_stops_cli_before_read_or_network(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            raw = json.dumps(dict(
                schema="t73-train-cache-v1", revision=REVISION,
                annotations_sha256="4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb",
                scope="historical_train_fit_only", reserved_recordings=[], rows=[],
            )).encode()
            manifest = root / "empty.json"
            manifest.write_bytes(raw)
            result = subprocess.run([
                sys.executable, str(ROOT / "tools" / "t73_acquire_train_cache.py"),
                "--manifest", str(manifest), "--manifest-sha256", digest(raw),
                "--annotations", str(root / "forbidden-annotations.csv"),
                "--cache", str(root / "cache"), "--out", str(root / "out"),
            ], capture_output=True, text=True, timeout=20.)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("empty", result.stderr.lower())
            self.assertNotIn("forbidden-annotations", result.stderr)
            self.assertFalse((root / "cache").exists())
            self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
