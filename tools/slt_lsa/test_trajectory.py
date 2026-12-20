"""Regression checks for the second family of SLT-LSA translators."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from .model import WIDTH, Predictor
from .paircheck import pairing, summary
from .reserve import disjoint
from .trajectory import Trajectory, fit, negatives, summarize


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.x = np.zeros((41, WIDTH), dtype="f")
        self.x[:, 404:505] = 1
        self.x[:, 34] = np.linspace(-1, 1, len(self.x))

    def test_order(self):
        z = summarize(self.x)
        self.assertEqual(z.shape, (20, 1496))
        self.assertFalse(torch.equal(z, summarize(self.x[::-1].copy())))
        self.assertTrue(torch.isfinite(summarize(self.x[:1])).all())

    def test_camera_shape(self):
        for x in (self.x[:0], self.x[:, :-1], self.x * np.nan):
            with self.assertRaises(ValueError):
                summarize(x)

    def test_rgb_independence(self):
        z = summarize(self.x)
        t = self.x.copy()
        t[:, 508:] = np.random.default_rng(23).normal(size=(len(t), 768))
        u = summarize(t)
        model = Trajectory(15, "trajectory_pose").eval()
        torch.testing.assert_close(model.encode(z[None])[0], model.encode(u[None])[0])
        model = Trajectory(15).eval()
        self.assertFalse(
            torch.equal(model.encode(z[None])[0], model.encode(u[None])[0])
        )

    def test_batch_independent(self):
        net = Trajectory(20).eval()
        z = summarize(self.x)
        single = net.encode(z[None])[1][0]
        batch = net.encode(torch.stack([z, torch.zeros_like(z)]))[1][0]
        torch.testing.assert_close(single, batch, atol=1e-5, rtol=1e-4)

    def test_negatives(self):
        rows = [
            {"x": self.x, "episode": e, "video": v}
            for e, v in zip(["A", "A", "A", "B", "A"], [1, 1, 1, 1, 0])
        ]
        self.assertEqual(
            negatives(rows, ["a", "b", "b", "c", "d"]), [[1, 2], [0], [0], [], []]
        )

    def test_rank_reload(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "tiny"
            examples = [
                {"x": self.x, "episode": "A", "video": "rgb", "text": t}
                for t in ["ayer fuimos", "mañana vamos"]
            ]
            fit(
                examples,
                torch.stack([summarize(self.x), summarize(self.x * 0)]),
                p,
                8,
                1,
                "trajectory_rank",
                "cpu",
            )
            first = Predictor(p).infer([self.x])
            self.assertEqual(first, Predictor(p).infer([self.x]))

    def test_overlap(self):
        aa = {"episode": "a", "key": "k", "video": "v", "pose": "p"}
        bb = {"episode": "b", "key": "j", "video": "w", "pose": "q"}
        disjoint([aa], [bb])
        for field, value in aa.items():
            with self.assertRaises(ValueError):
                disjoint([aa], [{**bb, field: value}])
        with self.assertRaises(ValueError):
            disjoint([aa], [{**bb, "pose": aa["video"]}])

    def test_pairing_short_last_batch(self):
        from .corpus import key

        rows = [{"id": str(i), "text": str(i)} for i in range(12)]
        x = {key(r): r["id"] for r in rows}
        preds = {key(r): {"text": r["id"]} for r in rows}
        with patch(
            "slt_lsa.paircheck.nll",
            side_effect=lambda m, z, t: [
                int(a != b) for a, b in zip(z, t, strict=True)
            ],
        ):
            results = pairing(None, x, rows, preds)
        self.assertEqual(results["teacher_forced"]["wins"], 6)
        self.assertEqual(results["free_word_f1"]["wins"], 6)
        self.assertEqual(summary([0.0, 1.0, -1.0, 0.00000001])["ties"], 2)
