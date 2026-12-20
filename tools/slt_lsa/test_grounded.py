"""No network or dataset downloads in these regression tests."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from .assessment import lexical_f1, order_by_duration, presence
from .corpus import sha
from .evidence import assign, difference
from .grounded import STEPS, agreement, fit, targets, visual_data
from .language import REV
from .model import WIDTH, Predictor
from .trajectory import summarize


class GroundedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_duplicates_soft_positive(self):
        z = torch.eye(4)
        self.assertLess(agreement(z, z).item(), agreement(z, z.flip(0)).item())
        xx = torch.ones(3, 10)
        self.assertAlmostEqual(agreement(xx, xx).item(), np.log(3), places=5)

    def test_cache_reconstructs_motion(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "safe.npz"
            z = np.zeros((5, 101, 2), "f")
            z[:, 2, 0] = np.arange(5)
            mask = np.ones((5, 101), bool)
            mask[2, 2] = False
            z[2, 2] = 0
            np.savez(p, key="safe", pose_sha="source", mask=mask, pos=z)
            x, ph = visual_data(p)
            self.assertEqual(x.shape, (5, WIDTH))
            self.assertEqual(ph, "source")
            np.testing.assert_array_equal(x[:, 206], [0, 2, 0, 0, 2])
            self.assertFalse(x[:, 505:].any())
            with self.assertRaises(ValueError):
                visual_data(p.rename(Path(d) / "bad.npz"))

    def test_teacher_correspondence(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "teacher.npz"
            np.savez(
                p,
                keys=["a", "b"],
                texts=[sha(b"uno"), sha(b"dos")],
                revision=REV,
                z=np.eye(2),
            )
            key = [{"key": "b"}]
            self.assertEqual(targets(p, key, ["dos"]).tolist(), [[0, 1]])
            with self.assertRaises(ValueError):
                targets(p, key, ["uno"])

    def test_order_and_unknown_language(self):
        seq = [
            {"id": str(i), "video_ref": str(i % 2), "n_frames": i + 10, "fps": 2}
            for i in range(4)
        ]
        self.assertEqual(
            [r["id"] for r in order_by_duration(seq)], ["0", "2", "1", "3"]
        )
        with self.assertRaises(ValueError):
            order_by_duration(seq[:3])
        self.assertEqual(lexical_f1("de la playa", "de la costa", {"de", "la"}), 0)
        self.assertEqual(lexical_f1("de la playa", "playa", {"de", "la"}), 1)

    def test_contrasts(self):
        z = np.eye(4)
        self.assertEqual(assign(z, z)["wins"], 2)
        self.assertEqual(assign(z[[1, 0, 3, 2]], z)["losses"], 2)
        self.assertEqual(assign(np.zeros_like(z), z)["ties"], 2)
        d = difference({i: 1 for i in range(5)}, {i: 0 for i in range(5)})
        self.assertEqual(d["two_sided_fraction"], 2 / 32)
        self.assertEqual(d["positive"], 5)
        with self.assertRaises(ValueError):
            difference({"a": 1}, {"b": 0})

    def test_order_after_length_sorted_generation(self):
        from .evidence import align_rows

        z = [{"key": "b"}, {"key": "a"}]
        self.assertEqual(align_rows(z, ["a", "b"]), z[::-1])
        with self.assertRaises(ValueError):
            align_rows(z * 2, ["a", "b"])
        with self.assertRaises(ValueError):
            align_rows(z, ["a", "c"])

    def test_occurrence(self):
        result = presence(
            np.eye(2), ["uno", "dos"], [{"text": "uno"}, {"text": "dos"}], set()
        )
        self.assertEqual(result["per_pair"]["wins"], 1)
        self.assertEqual(result["comparisons"]["wins"], 2)

    def test_end_to_end_without_language_files(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "tiny"
            x = torch.rand(19, WIDTH)
            xx = torch.stack([summarize(x, STEPS)] * 10)
            original = [{"video": "", "episode": "e"} for _ in range(10)]
            fit(
                xx,
                original,
                ["uno y dos", "uno y tres"] * 5,
                torch.randn(10, 384),
                folder,
                1,
            )
            p = Predictor(folder)
            one = p.infer([x])[0]
            batch = p.infer([torch.zeros_like(x), x])[1]
            self.assertEqual(one["text"], batch["text"])
            self.assertAlmostEqual(one["mean_logp"], batch["mean_logp"], places=4)
            self.assertEqual(p.info["teacher"], REV)
