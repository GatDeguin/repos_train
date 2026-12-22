"""Synthetic checks for V22-E independent of any archived tracking."""

import unittest

import numpy as np

from . import v22_elastic as elastic


class TestElastic(unittest.TestCase):
    def test_endpoints_ties_and_limits(self):
        cost = np.zeros((2, 24, 30))
        cost[0, 0, 0] = 3
        cost[0, -1, 23] = 2
        result = elastic.scores(cost, 0.1)
        self.assertEqual(result.shape, (2, 7))
        self.assertEqual(result[0, 0], 10)
        self.assertEqual(result.argmin(1).tolist(), [1, 0])
        with self.assertRaises(ValueError):
            elastic.scores(cost[:, :, :23], 0.1)
        with self.assertRaises(ValueError):
            elastic.scores(cost, -0.1)
        cost[1, 3, 5] = np.nan
        with self.assertRaises(ValueError):
            elastic.scores(cost, 0.1)

    def test_dynamic_program_against_independent_recurrence(self):
        rng = np.random.default_rng(2204)
        x = rng.uniform(size=(2, 24, 30))
        expected = np.empty((2, 7))
        for q in range(len(x)):
            for start in range(7):
                v = x[q, :, start : start + 24]
                dp = np.full((24, 24), np.inf)
                dp[0, 0] = 2 * v[0, 0]
                for i in range(1, 24):
                    for j in range(24):
                        if abs(j - i) > 4:
                            continue
                        best = min(
                            dp[i - 1, k] + 0.3 * abs(j - k - 1)
                            for k in range(max(0, j - 2), j + 1)
                        )
                        dp[i, j] = best + (2 if i == 23 else 1) * v[i, j]
                expected[q, start] = dp[-1, -1]
        np.testing.assert_allclose(elastic.scores(x, 0.3), expected, rtol=1e-12)

    def test_local_speed_change_and_missing(self):
        rng = np.random.default_rng(507)
        x = rng.normal(size=(70, 12))
        x[:, 7] = np.nan
        model = elastic.fit([(x, x + rng.normal(0, 0.01, x.shape))])
        self.assertEqual(model["weight"][7], 0)
        y = rng.normal(size=(53, 12))
        clock = np.arange(24)
        clock[4:9] += 1
        clock[15:21] -= 1
        queries = np.stack([y[clock + 10], y[:24], y[-24:]])
        self.assertEqual(elastic.predict(queries, y, model), [10, 0, 29])
        self.assertEqual(elastic.predict(queries[::-1], y, model), [29, 0, 10])
        bad = np.full_like(y, np.nan)
        self.assertTrue(np.isfinite(elastic.distances(y, bad, model)).all())
        with self.assertRaises(ValueError):
            elastic.fit([(bad, bad)])
        with self.assertRaises(ValueError):
            elastic.fit([(x, y)])


if __name__ == "__main__":
    unittest.main()
