"""Regression tests for V20. No video or external resources needed."""

import unittest

import numpy as np

from .test_v14 import clip
from .v20_complement import evaluate, train, weights
from .v20_data import features, train_only
from .v20_model import (
    control,
    fit,
    interpolate,
    learn,
    predict,
    score,
    shuffled,
    similarity,
    templates,
    windows,
)
from .v20_pairs import PARTITIONS, edges, pair, parts, training, win
from .v20_time import jobs, overlap


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(123)
        self.z = self.rng.normal(size=(64, 14))
        self.bank = {
            i: {
                "z": self.z * (0.1 + i),
                "posture": self.z.mean(0) * i,
                "coverage": np.ones(3),
                "duration": np.array([1.0]),
            }
            for i in range(4)
        }
        self.ids = list(range(4))
        self.labels = [0, 0, 1, 1]

    def test_window_shape(self):
        self.assertEqual(windows(self.z).shape, (49, 112))

    def test_window_invariant_to_shift(self):
        np.testing.assert_allclose(windows(self.z), windows(self.z + 3), atol=1e-12)

    def test_window_order(self):
        self.assertGreater(
            np.linalg.norm(windows(self.z) - windows(shuffled(self.z))), 1.0
        )

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            windows(self.z[:-1])
        self.z[0, 1] = np.inf
        with self.assertRaises(ValueError):
            windows(self.z)

    def test_bandwidth(self):
        with self.assertRaises(ValueError):
            similarity(self.z, self.z, 0)

    def test_single_class(self):
        with self.assertRaises(ValueError):
            learn(self.z, np.zeros(64))

    def test_control(self):
        for i in range(49):
            self.assertGreaterEqual(abs(control(self.z, i) - i), 16)

    def test_intervention(self):
        for i in (0, 4, 48):
            v = interpolate(self.z, i)
            self.assertEqual(np.count_nonzero(np.any(v != self.z, axis=1)), 16)
            np.testing.assert_array_equal(v[:i], self.z[:i])
            np.testing.assert_array_equal(v[i + 16 :], self.z[i + 16 :])
        with self.assertRaises(ValueError):
            interpolate(self.z, 49)

    def test_no_finger_shortcut(self):
        x = clip()
        y = x.copy()
        y[:, 421:463] = 0
        np.testing.assert_array_equal(features(x)["z"], features(y)["z"])

    def test_missing_wrist(self):
        x = clip()
        x[:, 415] = 0
        with self.assertRaises(ValueError):
            features(x)

    def test_fail_closed(self):
        self.assertIsNone(predict(None, None, None))
        self.assertIsNone(pair(None, self.bank[1], {}))

    def test_margin(self):
        card = fit(self.bank, self.ids, self.labels)
        a = templates(self.bank, self.ids)
        p = score(self.z, a, card)
        self.assertAlmostEqual(sum(p["curve"]), p["margin"])
        self.assertIn(p["peak"], range(49))
        m = predict(self.bank[0], a, card, [1, 32])
        self.assertEqual(m["positions"], [1, 32])

    def test_mixed(self):
        a, card = train(self.bank, self.ids, self.labels)
        p = evaluate(self.z, a, card)
        self.assertAlmostEqual(sum(p["curve"]), p["margin"])
        self.assertTrue(np.isfinite(p["position"]))

    def test_overlap(self):
        self.assertEqual(overlap(2, 2), 1.0)
        self.assertEqual(overlap(3, 19), 0.0)
        self.assertGreater(overlap(0, 5), 0.5)
        self.assertLess(overlap(0, 6), 0.5)

    def test_symmetric(self):
        x = self.z
        y = x[::-1].copy()
        np.testing.assert_array_equal(parts(x, y), parts(y, x))
        np.testing.assert_array_equal(parts(x, x), np.zeros(28))

    def test_fail_ties(self):
        self.assertFalse(win([1.0, 1.0, 2.0]))
        self.assertFalse(win([None, 2.0, 3.0]))
        self.assertFalse(win([1.0, np.nan, 3.0]))
        self.assertTrue(win([1.0, 2.0, 3.0]))

    def test_three_assignments(self):
        self.assertEqual(len({p for choice in PARTITIONS for p in choice}), 6)
        self.assertEqual(sum(s for _, _, s in edges([1, 2, 3, 4])), 2)

    def test_no_dev_or_linked(self):
        rows = {
            i: {"episode": i // 2, "split": "train" if i < 5 else "dev"}
            for i in range(6)
        }
        self.assertEqual(train_only(rows, range(6), [0, 3]), [4])

    def test_joint(self):
        rows = {
            i: {"episode": str(i // 2), "split": "train", "cue": i % 2}
            for i in range(10)
        }
        plan = {"topics": [[0, 2], [3, 5], [4, 6]]}
        d = list(jobs(rows, plan))
        self.assertEqual(d[3][2], [8, 9])
        for _, q, ids in d:
            self.assertFalse(
                {rows[i]["episode"] for i in q} & {rows[i]["episode"] for i in ids}
            )

    def test_pair_exclusion(self):
        rows = {
            i: {"episode": i // 4, "split": "train" if i < 8 else "dev"}
            for i in range(12)
        }
        plan = {"formula": {}, "quartets": [list(range(i, i + 4)) for i in [0, 4, 8]]}
        pairs = training(rows, plan, [1])
        self.assertEqual(pairs, list(edges([4, 5, 6, 7])))

    def test_domain_mass(self):
        tr = [
            (1, 2, True),
            (2, 3, False),
            (1, 3, False),
            (5, 6, True),
            (6, 7, False),
            (5, 7, True),
        ]
        w = weights(tr, {1, 2, 3}, "balanced")
        self.assertEqual(w[0], w[3] + w[5])
        self.assertEqual(w[1] + w[2], w[4])
        self.assertEqual(weights(tr, {1, 2, 3}, "quartets"), [0, 0, 0, 1, 1, 1])
