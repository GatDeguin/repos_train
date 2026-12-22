"""Regression tests for the diagnostics added after V31 was scored."""

import unittest

import numpy as np

from .matched_v31 import match
from .modality_v31 import apply, auc, features, label, ridge
from .regions_v31 import COLS, D, isolate


class Tests(unittest.TestCase):
    def test_channel_partition(self):
        a = np.ones((2, 55, D * 2))
        self.assertTrue(np.array_equal(sum(isolate(a, k) for k in COLS), a))

    def test_face_observable(self):
        a = np.ones((2, 55, D * 2))
        z = isolate(a, "head_face")
        self.assertTrue(z[:, :, 16:30].all() and z[:, :, D + 16 : D + 30].all())
        self.assertEqual(z.sum(), 28 * 55 * 2)

    def test_no_cross_episode(self):
        self.assertEqual(
            match(
                np.array([1, 2, 3]),
                np.array([True, False, False]),
                np.array([20, 20, 20]),
            ),
            [],
        )

    def test_no_reuse(self):
        self.assertEqual(
            match(
                np.array([1] * 4),
                np.array([True, True, False, False]),
                np.array([21, 20, 20, 28]),
            ),
            [(1, 2)],
        )

    def test_unavailable(self):
        self.assertIsNone(auc(np.zeros(4, dtype=bool), np.arange(4)))

    def test_tie(self):
        self.assertEqual(auc(np.array([True, False]), np.ones(2)), 0.5)

    def test_weak_labels(self):
        self.assertEqual(label("¿No venís?"), [True, True])
        self.assertEqual(label("Noche."), [False, False])

    def test_motion(self):
        x = np.arange(120).reshape(60, 2).astype(float)
        self.assertTrue(
            np.array_equal(features(x, "posture"), features(x[::-1], "posture"))
        )
        self.assertFalse(np.array_equal(features(x, "dynamic"), features(x, "reverse")))

    def test_missing(self):
        self.assertTrue(
            np.isfinite(features(np.full((12, 14), np.nan), "dynamic")).all()
        )

    def test_constant(self):
        x = np.ones((6, 2))
        y = np.array([[0, 1], [1, 0]] * 3)
        self.assertTrue(np.allclose(apply(ridge(x, y), x), 0.5))
