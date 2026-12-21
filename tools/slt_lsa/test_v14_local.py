"""V14-L. Window boundaries, signed loss and independence of localization."""

import unittest

import numpy as np

from .test_v14 import clip
from .v14_local import fit, normalize, view, windows
from .v14_local_score import award, peak_credit


class LocalTest(unittest.TestCase):
    def test_timebase(self):
        self.assertEqual(windows(24), [0])
        self.assertEqual(windows(40), [0, 8, 16])
        self.assertEqual(windows(41), [0, 8, 16, 17])
        with self.assertRaises(ValueError):
            windows(23)

    def test_tied_peaks(self):
        self.assertEqual(peak_credit(0.75, 1.25, [0, 8, 16], [3, 3, 0]), 0.5)
        self.assertEqual(peak_credit(0.75, 1.25, [0, 8, 16], [0, 3, 0]), 0)
        self.assertAlmostEqual(peak_credit(0.75, 1.25, [0, 8, 16], [2, 2, 2]), 1 / 3)
        self.assertEqual(award([2, 2 + 1e-12]), 0.5)

    def test_flip(self):
        x = np.array([[[1.0, 2.0], [-1.0, 2.0]], [[3.0, 2.0], [-4.0, 2.0]]])
        net = fit(x, np.ones(2), -np.ones(2))
        z = normalize(net, x)
        self.assertTrue(np.all((z[:, 0] - z[:, 1]) @ net["local"] > 0))
        np.testing.assert_allclose(net["local"], -net["random"])
        with self.assertRaises(ValueError):
            fit(x, np.ones(2), np.zeros(2))

    def test_window_has_no_boundary_velocity(self):
        x = clip(40)
        original = view(x[8:32], "local")
        x[:8] = 0
        x[32:] = 0
        x[:, 202:404] = 17
        np.testing.assert_array_equal(original, view(x[8:32], "local"))
        for mode in ("blank", "static"):
            self.assertFalse(view(x[8:32], mode).any())
