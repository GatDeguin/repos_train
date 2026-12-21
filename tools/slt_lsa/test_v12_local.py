"""Synthetic checks. No signer, video, transcript or pretrained dictionary."""

import unittest

import numpy as np
from safetensors.numpy import load, save

from .v12_local import CENTERS, FEATURES, SIZE, Dictionary, starts, windows


def sample(n=9):
    x = np.zeros((n, 1276), np.float32)
    x[:, 404:505] = 1
    return x


class TestWindows(unittest.TestCase):
    def test_cover_last_and_short_streams(self):
        for n, indices in (
            (1, [0]),
            (8, [0]),
            (9, [0]),
            (10, [0, 1]),
            (13, [0, 4]),
            (18, [0, 4, 8, 9]),
        ):
            np.testing.assert_array_equal(starts(n), indices)
            result = windows(sample(n))
            self.assertEqual(result.shape, (len(indices), FEATURES))
            self.assertTrue(np.isfinite(result).all())
            np.testing.assert_array_equal(result[:, 6::7], 1)
        x = sample(14)
        x[-1, 34] = 1
        self.assertAlmostEqual(float(windows(x)[-1, 0]), 1 / 9)

    def test_trajectory_direction_handshape_and_face(self):
        x = sample()
        x[:, 34] = np.arange(9) / 8
        x[:, 42] = 1.5
        x[:, 2 * (59 + 7) + 1] = np.arange(9) / 16
        forward = windows(x).reshape(30, 7)
        backward = windows(x[::-1]).reshape(30, 7)
        np.testing.assert_allclose(forward[0], [0.5, 0, 0.125, 0, 0.125, 0, 1])
        np.testing.assert_allclose(forward[2], [1, 0, 0.125, 0, 0.125, 0, 1])
        np.testing.assert_allclose(forward[12], [1.5, 0, 0, 0, 0, 0, 1])
        np.testing.assert_allclose(forward[22], [0, 0.25, 0, 0.0625, 0, 0.0625, 1])
        np.testing.assert_allclose(forward[:, 2:4], -backward[:, 2:4])
        np.testing.assert_allclose(forward[:, 4:], backward[:, 4:])

    def test_gaps_never_produce_motion(self):
        x = sample()
        x[5:, 34] = 2
        x[4, 404 + 17] = 0
        x[4, 34] = np.nan
        x[:, 202:404] = np.nan
        x[:, 505:] = np.nan
        f = windows(x).reshape(30, 7)
        np.testing.assert_array_equal(f[:, 2:6], 0)
        np.testing.assert_allclose(f[[0, 2, 12], 6], 8 / 9)
        self.assertEqual(float(f[0, 0]), 1)
        x[:, 404:505] = 0
        np.testing.assert_array_equal(windows(x), 0)

    def test_reject_invalid(self):
        x = sample()
        x[0, 404] = 0.5
        y = sample()
        y[-1, 34] = np.inf
        for bad in (x, y, x[:0], x[:, :504], x.ravel()):
            with self.assertRaises(ValueError):
                windows(bad)


class TestDictionary(unittest.TestCase):
    def test_fit_roundtrip_and_pooling(self):
        rng = np.random.default_rng(1)
        rows = [
            rng.standard_normal((n, FEATURES), dtype=np.float32)
            for n in (4, 1, 25, 109, 19, 52)
        ]
        a = Dictionary().fit(rows, 7)
        b = Dictionary.from_state(load(save(a.state())))
        c = Dictionary().fit(rows, 7)
        for k, v in a.state().items():
            np.testing.assert_array_equal(v, b.state()[k])
            np.testing.assert_array_equal(v, c.state()[k])
        z = a.transform(rows)
        self.assertEqual(z.shape, (len(rows), SIZE))
        np.testing.assert_array_equal(b.transform(rows[::-1])[::-1], z)
        self.assertEqual(a.transform([]).shape, (0, SIZE))
        for j, row in enumerate(rows):
            act = b.activation(row)
            self.assertEqual(act.shape, (len(row), CENTERS))
            np.testing.assert_allclose(act.sum(1), 1, atol=1e-6)
            expected = np.concatenate(
                [
                    part.mean(0) if len(part) else np.zeros(CENTERS)
                    for part in np.array_split(act, 3)
                ]
            )
            np.testing.assert_allclose(z[j], expected, atol=1e-7)
        first = z[0].copy()
        rows[1][:] = 1e6
        np.testing.assert_array_equal(a.transform(rows[:2])[0], first)

    def test_constant_signal_and_invalid_state(self):
        row = windows(sample(1))
        a = Dictionary().fit([row], 1)
        np.testing.assert_array_equal(a.activation(row), 1 / CENTERS)
        np.testing.assert_array_equal(a.transform([row])[0, CENTERS:], 0)
        state = a.state()
        state["scale"][0] = 0
        with self.assertRaises(ValueError):
            Dictionary.from_state(state)
        self.assertGreater(a.state()["scale"][0], 0)
        with self.assertRaises(ValueError):
            Dictionary().fit([], 1)
        for bad in (row[:0], row[:, :-1], row * np.nan):
            with self.assertRaises(ValueError):
                a.transform([bad])


if __name__ == "__main__":
    unittest.main()
