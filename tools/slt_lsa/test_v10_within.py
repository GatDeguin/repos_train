"""Synthetic checks for the independent TRAIN-only experiment."""

import unittest

import numpy as np

from .v10_within import (
    MODELS,
    contrasts,
    features,
    metrics,
    operators,
    pair_indices,
    partition,
    predict,
)


class WithinTests(unittest.TestCase):
    def test_split_by_recording_and_disjoint_duration_matching(self):
        ep = np.repeat(list("abcdefghij"), 5)
        f = partition(ep)
        np.testing.assert_array_equal(partition(ep[::-1]), f[::-1])
        self.assertEqual(set(f), set(range(5)))
        for fold in range(5):
            self.assertFalse(set(ep[f == fold]) & set(ep[f != fold]))
        d = np.tile([2.2, 1, 2, 2.7, 2.7], 10)
        k = np.arange(len(ep))
        pair = pair_indices(ep, d, k)
        self.assertEqual(len(pair), 20)
        self.assertEqual(len(set(pair.flat)), 40)
        np.testing.assert_array_equal(pair[:2], [[2, 0], [3, 4]])
        np.testing.assert_array_equal(
            pair, k[::-1][pair_indices(ep[::-1], d[::-1], k[::-1])]
        )
        self.assertFalse(pair_indices(["a", "b"], [1, 1], [1, 2]).size)
        with self.assertRaises(ValueError):
            pair_indices(["a", "a"], [1, 1], [1, 1])

    def test_masked_features_and_dimensions(self):
        x = np.zeros((3, 508), dtype=np.float16)
        x[:, :34] = 9
        x[:2, 404 + 17] = 1
        x[:2, 34] = [1, 3]
        x[1, 236] = 4
        f, c = features(x, 2.0)
        self.assertEqual(f.shape, (504,))
        self.assertEqual(c.shape, (102,))
        np.testing.assert_allclose(f[::168], [2, 1, 2])
        self.assertEqual(np.count_nonzero(f), 3)
        self.assertAlmostEqual(c[18], 2 / 3)
        self.assertAlmostEqual(c[0], np.log(2))

    def test_centering_removes_source_only_targets_and_batch_effect(self):
        x = np.arange(20, dtype=float).reshape(10, 2)
        ep = np.repeat(["a", "b"], 5)
        y = np.repeat(np.eye(2), 5, axis=0)
        model = predict(x, x, y, ep, 2)
        z = model(x, x)
        self.assertEqual(set(z), set(MODELS))
        self.assertGreater(np.ptp(z["base"]), 0)
        for name in ("within", "shuffle", "availability"):
            np.testing.assert_allclose(z[name], 0.5)
        for m, one in model(x[:1], x[:1]).items():
            np.testing.assert_allclose(one, z[m][:1])

    def test_within_predictable_signal_and_reproducible_shuffle(self):
        x = np.tile([[1.0], [-1.0]], (25, 1))
        ep = np.repeat(list("abcde"), 10)
        y = (x + 1) / 2
        c = np.ones_like(x)
        a = predict(x, c, y, ep, 1)(x, c)
        b = predict(x, c, y, ep, 1)(x, c)
        np.testing.assert_allclose(a["shuffle"], b["shuffle"])
        self.assertLess(np.ptp(a["shuffle"]), np.ptp(a["within"]))
        np.testing.assert_allclose(a["availability"], 0.5)
        np.testing.assert_allclose(a["within"], 0.5 + x / 2.2)

    def test_bootstrap_contrast_and_weak_target_ties(self):
        ep = np.repeat(list("abcde"), 10)
        y = np.tile([[0.0, 1, 0, 1], [1, 1, 1, 0]], (25, 1))
        z = {m: (y if m == "within" else y * 1e-6) for m in MODELS}
        s = metrics(y, z, ep, np.arange(50).reshape(-1, 2))
        self.assertEqual(s["base"]["neg"]["tolerant"], 0.5)
        self.assertTrue(s["within"]["neg"]["sufficient"])
        self.assertEqual(operators(y.astype(np.uint8), y, ep), operators(y, y, ep))
        self.assertIsNone(s["within"]["q"]["tolerant"])
        self.assertFalse(operators(y[:4], y[:4], ep[:4])["neg"]["sufficient"])
        result = contrasts(s, [s] * 5)
        self.assertTrue(result["consistent"])
        self.assertEqual(result["within_minus"]["base"]["percentiles"], [0.5, 0.5])
