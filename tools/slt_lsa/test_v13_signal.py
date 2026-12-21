"""Independent checks of V13 on synthetic body, face and hand tracks."""

import unittest

import numpy as np

from .v13_signal import DIMS, signal
from .visual import geometry


def sample(scale=1.0, shift=0.0):
    n = 7
    xy = np.full((n, 75, 2), 0.5)
    xy[:, 11, 0] = 0.75
    xy[:, 12, 0] = 0.25
    xy[:, 0, 0] += [0, 0.04, 0.08, 0.12, 0.08, 0.04, 0]
    xy[:, 2] = [0.565, 0.38]
    xy[:, 5] = [0.435, 0.38]
    xy[:, 33, 0] += 0.015 * np.arange(n)
    xy[:, 33 + 8] = xy[:, 33] + [0.06, -0.05]
    face = np.full((n, 468, 2), 0.5)
    face[:, 33] = [0.45, 0.455]
    face[:, 263] = [0.55, 0.455]
    face[:, 105, 1] = 0.432
    face[:, 159, 1] = 0.45
    face[:, 13, 1] = 0.526
    face[:, 14, 1] = 0.546
    d = {
        "xy": xy * scale + shift,
        "mask": np.ones((n, 75), bool),
        "face_xy": face * scale + shift,
        "face_mask": np.ones((n, 468), bool),
        "fps": 16,
        "source_dimensions": np.array([640, 640]),
    }
    z = geometry(d, np.arange(n))
    x = np.zeros((n, 508), np.float32)
    x[:, :202] = z["pos"].reshape(n, -1)
    x[:, 404:505] = z["mask"]
    return x


class SignalTests(unittest.TestCase):
    def test_projection(self):
        features = signal(sample())
        self.assertEqual(list(features), list(DIMS))
        for k, d in DIMS.items():
            self.assertEqual(features[k].shape, (7, d))
            self.assertEqual(features[k].dtype, np.float32)
            np.testing.assert_allclose(
                features[k], signal(sample(0.7, 0.1))[k], atol=1e-6
            )
        self.assertAlmostEqual(float(features["head"][3, 0]), 0.24)
        self.assertAlmostEqual(float(features["head"][3, 6]), 0.26)
        self.assertAlmostEqual(float(features["face"][3, 3]), 0.18)
        self.assertAlmostEqual(float(features["face"][3, 9]), 0.2)
        np.testing.assert_allclose(features["hands"][3, 6:8], [0.12, -0.10], atol=1e-6)
        np.testing.assert_allclose(features["hands"][3, 30:32], [0.03, 0], atol=1e-6)
        np.testing.assert_array_equal(features["quality"], 1)

    def test_prefix_and_cached_differences(self):
        x = sample()
        x[:, 202:404] = np.nan
        x[:, 505:] = np.inf
        whole = signal(x)
        for i in (1, 5, 6, 7):
            cropped = signal(sample()[:i, :505])
            for k in DIMS:
                np.testing.assert_array_equal(whole[k][:i], cropped[k])

    def test_motion_and_dropout(self):
        x = sample()
        self.assertAlmostEqual(float(signal(x)["head"][6, 20]), 0.24)
        x[1, 404] = 0
        x[1, :2] = np.nan
        x[3, 404 + 17] = 0
        x[3, 404 + 59 + 4] = 0
        a = signal(x)
        np.testing.assert_array_equal(a["head"][1:3, 10], 0)
        self.assertEqual(a["head"][6, 20], 0)
        np.testing.assert_array_equal(a["hands"][3, :14], 0)
        np.testing.assert_array_equal(a["hands"][3:5, 30:36], 0)
        np.testing.assert_array_equal(a["face"][3, :], 0)
        np.testing.assert_array_equal(a["face"][4, 16:], 0)

    def test_ablation_isolation(self):
        base = signal(sample())
        for start, end, body in ((0, 7, "head"), (17, 59, "hands"), (59, 101, "face")):
            x = sample()
            x[:, 404 + start : 404 + end] = 0
            a = signal(x)
            np.testing.assert_array_equal(a[body], 0)
            for k in set(DIMS) - {body, "quality"}:
                np.testing.assert_array_equal(a[k], base[k])
        x = sample()
        x[:, :202] = 0
        q = signal(x)
        np.testing.assert_array_equal(q["quality"], base["quality"])
        for k in ("head", "face", "hands"):
            np.testing.assert_array_equal(q[k], 0)
        for v in signal(np.zeros((1, 505), np.float16)).values():
            np.testing.assert_array_equal(v, 0)

    def test_bad_input(self):
        for n, d in ((0, 505), (1, 504)):
            with self.assertRaises(ValueError):
                signal(np.zeros((n, d)))
        for col, value in [(404, 0.5), (404, np.nan), (0, np.inf)]:
            x = sample()
            x[2, col] = value
            with self.assertRaises(ValueError):
                signal(x)
