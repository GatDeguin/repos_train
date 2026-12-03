"""Synthetic provenance/gate tests only; no real corpus or network acquisition.

Hashes below are patched solely to authenticate synthetic local fixtures. The
fixed 352-clip/24-recording gate, ancestry checks, and production parser run as-is.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import pathlib
import tempfile
import types
import unittest
import zipfile
from unittest import mock

import t73_lineage_fit_manifest as lineage


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


class SyntheticLineageGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.args = types.SimpleNamespace(
            annotations=self.root / "annotations.csv",
            cohort=self.root / "cohort.json",
            parent=self.root / "source-only-parent",
            roles=self.root / "historical-roles.json",
            receipts_archive=self.root / "prior-receipts.zip",
        )
        self.args.parent.mkdir()
        self.rows = []
        for index in range(352):
            self.rows.append(self.row(f"synthetic-fit-{index:03d}", "train",
                                      f"synthetic-recording-{index % 24:02d}"))
        for clip_id, split in (("synthetic-cal", "train"),
                               ("synthetic-validation", "train"),
                               ("synthetic-official-dev", "dev"),
                               ("synthetic-official-test", "test")):
            self.rows.append(self.row(clip_id, split, clip_id + "-recording"))
        self.write_annotations()
        self.cohort = {"ids": {
            "fit": [{"id": row["id"]} for row in self.rows[:352]],
            "cal": [{"id": "synthetic-cal"}],
            "dev": [{"id": "synthetic-validation"}],
        }}
        self.args.cohort.write_bytes(encode(self.cohort))
        (self.args.parent / "protocol.json").write_bytes(encode({
            "stage": "T68-P", "fit_signers": [1, 2, 3, 4],
            "synthetic_fixture": True, "datasets": ["lsa64"],
        }))
        frozen = {"models": {}}
        for seed in (681203, 681204):
            raw = ("synthetic source-only weights " + str(seed)).encode()
            name = f"cross_{seed}"
            (self.args.parent / (name + ".safetensors")).write_bytes(raw)
            frozen["models"][name] = {"weights_sha256": digest(raw)}
        (self.args.parent / "frozen.json").write_bytes(encode(frozen))
        self.history = dict(
            source_annotation_sha256=digest(self.args.annotations.read_bytes()),
            counts={"reserved_recordings": 51},
            recording_roles={f"synthetic-recording-{index:02d}":
                             {"historical_exposure": ["reserved"], "T69": ["fit"]}
                             for index in range(24)},
        )
        self.args.roles.write_bytes(encode(self.history))
        prior = [{"files": [{"id": "synthetic-fit-000", "split": "train", "frames": 2,
                             "fps": 25., "bytes": 100, "sha256": "a" * 64}]}]
        with zipfile.ZipFile(self.args.receipts_archive, "w") as archive:
            archive.writestr("T30/ci/fit_acquisition.json", encode(prior))
        pins = {
            "ANNOT": digest(self.args.annotations.read_bytes()),
            "COHORT": digest(self.args.cohort.read_bytes()),
            "PARENT": digest((self.args.parent / "protocol.json").read_bytes()),
            "FROZEN": digest((self.args.parent / "frozen.json").read_bytes()),
            "FIT_IDS": digest(json.dumps(sorted(row["id"] for row in self.rows[:352]),
                                         separators=(",", ":")).encode()),
        }
        for name, value in pins.items():
            patch = mock.patch.object(lineage, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        source_patch = mock.patch.dict(lineage.data.SOURCE["lsat"], {
            "expected": 356, "split": {"train": 354, "dev": 1, "test": 1},
        })
        source_patch.start()
        self.addCleanup(source_patch.stop)
        self.frozen_manifest = self.build()
        self.manifest_path = self.root / "frozen-manifest.json"
        self.manifest_path.write_bytes(encode(self.frozen_manifest))
        self.expected = digest(self.manifest_path.read_bytes())
        self.cache = self.root / "cache"
        self.out = self.root / "private-out"

    @staticmethod
    def row(clip_id, split, recording):
        return dict(id=clip_id, split=split, text="SYNTHETIC CAPTION", signer="",
                    video_ref=recording, start="0", end="0.08", fps="25", n_frames="2",
                    pose_file=f"poses/0000/{clip_id}.pose",
                    video_file=f"videos/0000/{clip_id}.mp4")

    def write_annotations(self):
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=list(self.rows[0]))
        writer.writeheader()
        writer.writerows(self.rows)
        self.args.annotations.write_bytes(output.getvalue().encode())

    def build(self):
        return lineage.build(self.args.annotations, self.args.cohort, self.args.parent,
                             self.args.roles, self.args.receipts_archive)

    def acquire(self, expected=None):
        return lineage.acquire(self.manifest_path, expected or self.expected, self.args,
                               self.cache, self.out, offline=True)

    def assert_admission_blocks_without_cache(self, expected=None):
        # Cache construction is the boundary before any cached pose read. A
        # malformed manifest must not reach that boundary or a network client.
        with mock.patch.object(lineage, "Cache", side_effect=AssertionError("forbidden cache read")):
            with self.assertRaises(ValueError):
                self.acquire(expected)
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.out.exists())

    def test_authentication_reproduces_exact_fit_and_source_only_weights(self):
        result = lineage.authenticate(self.manifest_path, self.expected, self.args)
        ids = [row["id"] for row in result["rows"]]
        self.assertEqual(ids, [f"synthetic-fit-{index:03d}" for index in range(352)])
        self.assertEqual(len({row["video_ref"] for row in result["rows"]}), 24)
        self.assertTrue(all(row["split"] == "train" for row in result["rows"]))
        self.assertEqual(result["counts"]["predeclared_source_sha256"], 1)
        self.assertEqual(set(result["source_parent_weights"]), {"681203", "681204"})
        self.assertFalse(result["blind_validation"])
        self.assertFalse(result["promotion"])
        self.assertFalse(result["test_access"])
        self.assertTrue(result["global_reservations_are_not_released"])
        self.assertEqual(set(result["current_lineage_reserved_recordings"]), {
            "synthetic-cal-recording", "synthetic-validation-recording",
            "synthetic-official-dev-recording", "synthetic-official-test-recording",
        })

    def test_wrong_manifest_hash_blocks_before_provenance_or_pose_read(self):
        self.args.annotations.unlink()
        self.assert_admission_blocks_without_cache(expected="0" * 64)

    def test_newly_hashed_manifest_cannot_add_cal_dev_test_or_foreign_rows(self):
        for wrong_id, split in (("synthetic-cal", "train"),
                                ("synthetic-validation", "train"),
                                ("synthetic-official-dev", "train"),
                                ("synthetic-official-test", "train"),
                                ("synthetic-fit-000", "test")):
            with self.subTest(id=wrong_id, split=split):
                changed = copy.deepcopy(self.frozen_manifest)
                changed["rows"][0].update(id=wrong_id, split=split)
                raw = encode(changed)
                self.manifest_path.write_bytes(raw)
                self.assert_admission_blocks_without_cache(expected=digest(raw))

    def test_newly_hashed_manifest_cannot_change_url_or_empty_the_cohort(self):
        for kind in ("url", "empty", "frames", "scope", "promotion", "parent_hash"):
            with self.subTest(kind=kind):
                changed = copy.deepcopy(self.frozen_manifest)
                if kind == "url":
                    changed["rows"][0]["pose_url"] = "https://foreign.invalid/" + lineage.REV + "/x.pose"
                elif kind == "empty":
                    changed["rows"] = []
                elif kind == "frames":
                    changed["rows"][0]["n_frames"] = 999
                elif kind == "scope":
                    changed["scope"] = "globally_blind"
                elif kind == "promotion":
                    changed["promotion"] = True
                else:
                    changed["source_parent_weights"]["681203"]["sha256"] = "b" * 64
                raw = encode(changed)
                self.manifest_path.write_bytes(raw)
                self.assert_admission_blocks_without_cache(expected=digest(raw))

    def test_changed_parent_weights_or_parent_protocol_fail_before_cache(self):
        for name in ("cross_681203.safetensors", "protocol.json", "frozen.json"):
            with self.subTest(name=name):
                path = self.args.parent / name
                original = path.read_bytes()
                path.write_bytes(original + b"changed")
                try:
                    self.assert_admission_blocks_without_cache()
                finally:
                    path.write_bytes(original)

    def test_changed_cohort_cannot_gain_access_with_unchanged_manifest(self):
        self.cohort["ids"]["fit"][0]["id"] = "synthetic-cal"
        self.args.cohort.write_bytes(encode(self.cohort))
        self.assert_admission_blocks_without_cache()

    def test_fit_id_pin_detects_a_different_same_size_cohort(self):
        self.cohort["ids"]["fit"][0]["id"] = "synthetic-cal"
        raw = encode(self.cohort)
        self.args.cohort.write_bytes(raw)
        with mock.patch.object(lineage, "COHORT", digest(raw)):
            with self.assertRaisesRegex(ValueError, "FIT cohort"):
                self.build()

    def test_current_lineage_recording_overlap_is_rejected(self):
        self.rows[352]["video_ref"] = "synthetic-recording-00"
        self.write_annotations()
        with mock.patch.object(lineage, "ANNOT", digest(self.args.annotations.read_bytes())):
            with self.assertRaisesRegex(ValueError, "overlap"):
                self.build()

    def test_changed_roles_and_prior_receipts_cannot_reproduce_frozen_manifest(self):
        original_roles = self.args.roles.read_bytes()
        self.history["recording_roles"]["synthetic-recording-00"] = {"author": "newly blind"}
        self.args.roles.write_bytes(encode(self.history))
        self.assert_admission_blocks_without_cache()
        self.args.roles.write_bytes(original_roles)
        with zipfile.ZipFile(self.args.receipts_archive, "a") as archive:
            archive.writestr("synthetic-new-metadata.txt", "changed artifact bytes")
        self.assert_admission_blocks_without_cache()

    def test_valid_offline_miss_never_calls_network(self):
        with mock.patch.object(lineage.PacedDownloader, "fetch",
                               side_effect=AssertionError("offline attempted network")):
            with self.assertRaisesRegex((RuntimeError, FileNotFoundError), "offline"):
                self.acquire()
        self.assertFalse(list((self.cache / "objects").iterdir()))
        self.assertFalse(list((self.cache / "receipts").iterdir()))
        self.assertFalse((self.out / "private_receipts.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
