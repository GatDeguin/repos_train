"""Contract tests for the paired-reading experiment."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .test_v14 import clip
from .v17_features import features
from .v21_data import change
from .v22_align import compare, metric, predict, projection
from .v22_check import passes
from .v22_data import native
from .v22_direction import coefficients, kernel
from .v22_features import BLOCKS, describe, embed, normalize, scaled, starts
from .v22_loop import route


class VisualTest(unittest.TestCase):
    def test_prior(self):
        x = clip(75)[:, :505]
        x[9:16, 404:] = 0
        np.testing.assert_array_equal(describe(x, step=8)["v17"], features(x))
        self.assertEqual(starts(25).tolist(), [0, 1])
        self.assertEqual(starts(24).tolist(), [0])
        with self.assertRaises(ValueError):
            starts(23)

    def test_no_outside_frame_or_derivative(self):
        x = clip()[:, :505]
        y = x.copy()
        y[24:] = 0
        y[:, 202:404] = 37
        for warp in [True, False]:
            a, b = describe(x, warp=warp), describe(y, warp=warp)
            for k in a:
                np.testing.assert_array_equal(a[k][0], b[k][0])

    def test_missing(self):
        x = clip()[:, :505]
        for k, v in describe(change(x, "blank")).items():
            self.assertTrue(np.all(v == 0), k)
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            describe(x)

    def test_learn_and_blind(self):
        x = clip()[:, :505]
        a, b = describe(x), describe(x, step=1)
        stats = normalize([a])
        a, b = scaled(a, stats), scaled(b, stats)
        w, rec = metric([(0, starts(len(x)), a, b)])
        self.assertLessEqual(rec["after"], rec["before"])
        self.assertEqual(predict(a, b, w)["v22"], starts(len(x)).tolist())
        self.assertEqual((embed(a, w) @ projection()).shape, (len(starts(len(x))), 160))
        with self.assertRaises(ValueError):
            embed(a, np.zeros(len(BLOCKS)))

    def test_penalty_and_group_weight(self):
        methods = [
            "v22",
            "v17",
            "equal",
            "energy",
            "posture",
            "masks",
            "reverse",
            "shuffle",
        ]
        rows = [{"group": i // 2} for i in range(3)]
        records = {
            i: {
                "i": i,
                "starts": [0],
                "warning": i == 0,
                "predictions": {k: [0] for k in methods},
            }
            for i in range(3)
        }
        summary = compare(rows, records)
        self.assertEqual(summary["exact"]["v22"], 0.75)
        self.assertFalse(summary["eligible"])

    def test_corrupted_native(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            (p / "x").mkdir()
            np.savez(p / "x/a.npz", x=clip(40)[:, :505])
            with self.assertRaises(ValueError):
                native(p, "a", {"origin": ".", "samples": 40, "pose": "bad"})

    def test_ranker_held_invariance(self):
        values = [(np.array([x]),) for x in [2.0, 5.0, 6.0, 7.0]]
        a = kernel(values, [0, 1], [2])
        values[3] = (np.array([1e8]),)
        np.testing.assert_array_equal(a, kernel(values, [0, 1], [2]))
        c = coefficients(np.eye(3), [(0, 1)])
        self.assertTrue(c[0] > c[1] and c[2] == 0)
        np.testing.assert_array_equal(c, -coefficients(np.eye(3), [(1, 0)]))

    def test_stop(self):
        s = {"bilateral": {"neg": [0], "question": [2]}, "abstentions": 0}
        self.assertTrue(passes(4, s))
        self.assertFalse(passes(3, s))
        self.assertFalse(passes(5, {**s, "abstentions": 1}))
        s["bilateral"]["question"] = []
        self.assertFalse(passes(5, s))
        self.assertEqual(route(False), "inspect_alignment")
        with self.assertRaises(ValueError):
            route(True, {"piece": False})
        self.assertEqual(
            route(
                True, {"word": False, "piece": False}, {"neg": False, "question": False}
            ),
            "seek_matched_examples",
        )
