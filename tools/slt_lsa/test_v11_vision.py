"""Synthetic invariants for visual event extraction."""

import unittest

import numpy as np

from .v11_vision import SIZE, decode, fit, labels, matrix, observations, permutation


class TestVision(unittest.TestCase):
    def test_temporal_signal_with_static_control(self):
        v = np.zeros((12, 505))
        v[:, 404:] = 1
        v[:, 34] = np.arange(12) / 8
        t = matrix([v, v[::-1]])
        for mode, size in SIZE.items():
            self.assertEqual(t[mode].shape, (2, size))
        np.testing.assert_allclose(*t["global"])
        np.testing.assert_array_equal(*t["availability"])
        self.assertFalse(np.allclose(*t["real"]))
        for n in (1, 2, 3):
            self.assertTrue(np.isfinite(observations(v[:n])[0]).all())

    def test_ignore_invalid_and_cached_motion(self):
        v = np.zeros((8, 1276))
        v[:, 404:] = 1
        v[3, 421] = 0
        before = observations(v)[0]
        v[3, 34] = np.nan
        v[:, 202:404] = np.nan
        v[:, 505:] = np.nan
        np.testing.assert_array_equal(before, observations(v)[0])
        v[4, 34] = np.nan
        with self.assertRaises(ValueError):
            observations(v)
        with self.assertRaises(ValueError):
            observations(v[:0])
        with self.assertRaises(ValueError):
            observations(v[:, :473])

    def test_event_frequency_and_multiplicity(self):
        events = [
            sorted(
                [["casa", "subject", "va"]] * 2
                + [["va", "root", ""]]
                + ([["sol", "object", "va"]] if i < 6 else [])
                + ([["nube", "object", "va"]] if i % 2 else [])
            )
            for i in range(8)
        ]
        lex, y = labels(events, ["a"] * 6 + ["b"] * 2)
        self.assertEqual(
            [row[:3] for row in lex],
            [["casa", "subject", 1], ["casa", "subject", 2], ["va", "root", 1]],
        )
        self.assertTrue(np.all(y[:, :-1] == 1))
        self.assertEqual(
            decode(y[0], lex, y.mean(0)),
            [["casa", "subject", "va"], ["casa", "subject", "va"], ["va", "root", ""]],
        )

    def test_heads_restricted_to_predictions_and_budget(self):
        lex = [
            ["a", "object", 1, ["c", "a", "b"]],
            ["b", "verb", 1, [""]],
            ["c", "verb", 1, [""]],
        ]
        z = np.array([0.7, 0.5, -3.0, np.log(3.0)])
        prior = np.array([0.3, 0.3, 0.3, 1.0])
        self.assertEqual(
            decode(z, lex, prior), [["a", "object", "b"], ["b", "verb", ""]]
        )
        z[-1] = -100
        self.assertEqual(decode(z, lex, prior), [["a", "object", ""]])
        z[0] = np.inf
        with self.assertRaises(ValueError):
            decode(z, lex, prior)

    def test_shuffle_preserves_group(self):
        labels = np.array(["b", "a"] * 24)
        order = permutation(labels)
        np.testing.assert_array_equal(order, permutation(labels))
        np.testing.assert_array_equal(labels, labels[order])
        np.testing.assert_array_equal(np.sort(order), np.arange(len(labels)))
        self.assertGreater(np.sum(order != np.arange(len(labels))), 0)

    def test_ridge_matches_normal_equations(self):
        rng = np.random.default_rng(711)
        x = {name: rng.normal(size=(24, 6)) for name in SIZE}
        y = rng.normal(size=(24, 5))
        e = np.array(["a", "b"] * 12)
        params = fit(x, y, e)
        for mode in ("real", "permuted", "availability", "global"):
            base = "real" if mode == "permuted" else mode
            u = (x[base] - x[base].mean(0)) / x[base].std(0)
            target = y - y.mean(0)
            if mode == "permuted":
                target = target[permutation(e)]
            pred = params[mode]
            np.testing.assert_allclose(
                u.T @ (u @ pred - target) + 2.4 * pred, 0, atol=1e-12
            )
