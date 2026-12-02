"""Synthetic software checks only; none are evidence about natural LSA."""
import unittest

import numpy as np

from t41_temporal_views import K, FEATURE_DIM, features, sample_indices, sampling_receipt


class TemporalViewsTest(unittest.TestCase):
    def sample(self, n=91):
        rng = np.random.default_rng(4101)
        return rng.normal(size=(n, K, 2)).astype(np.float32), np.ones((n, K), bool)

    def test_fixed48_is_exact_historical_sampler(self):
        for n in (1, 5, 47, 48, 83, 300, 1001):
            got = sample_indices(n, 29.97, "fixed48")
            np.testing.assert_array_equal(got, np.rint(np.linspace(0, n-1, 48)).astype(int))
            self.assertEqual(got[0], 0)
            self.assertEqual(got[-1], n-1)
            self.assertTrue(np.all(np.diff(got) >= 0))

    def test_physical16_nearest_clock_and_endpoint(self):
        got = sample_indices(61, 30, "physical16")
        expected = np.rint(np.arange(33) / 16 * 30).astype(int)
        np.testing.assert_array_equal(got, expected)
        got = sample_indices(66, 30, "physical16")
        self.assertEqual(got[0], 0)
        self.assertEqual(got[-1], 65)
        self.assertTrue(np.all(np.diff(got) > 0))
        self.assertTrue(np.all((got >= 0) & (got < 66)))

    def test_physical16_deduplicates_slow_source_and_does_not_cap(self):
        np.testing.assert_array_equal(sample_indices(7, 10, "physical16"), np.arange(7))
        got = sample_indices(1801, 60, "physical16")
        self.assertEqual(len(got), 481)
        self.assertEqual(got[-1], 1800)
        self.assertTrue(np.all(np.diff(got) > 0))

    def test_invalid_clock_and_view_are_rejected(self):
        for n, fps in ((0, 30), (-1, 30), (2.5, 30), (True, 30), (3, 0), (3, -1), (3, np.nan)):
            with self.assertRaises(ValueError):
                sample_indices(n, fps, "physical16")
        with self.assertRaises(ValueError):
            sample_indices(5, 30, "unknown")

    def test_feature_layout_and_linear_velocity_are_physical(self):
        for fps in (16, 24, 25, 29.97, 30, 60):
            n = int(3 * fps) + 1
            times = np.arange(n, dtype=np.float64) / fps
            velocity = np.array([0.7, -0.2], np.float32)
            x = np.broadcast_to(velocity[None, None] * times[:, None, None], (n, K, 2)).astype(np.float32).copy()
            x += np.linspace(-.4, .4, K, dtype=np.float32)[None, :, None]
            m = np.ones((n, K), bool)
            f = features(x, m, fps, n/fps)
            self.assertEqual(f.shape, (n, FEATURE_DIM))
            self.assertEqual(f.dtype, np.float32)
            for start, mask_start in ((4*K, 10*K), (6*K, 11*K)):
                delta = f[:, start:start+2*K].reshape(n, K, 2)
                valid = f[:, mask_start:mask_start+K].astype(bool)
                expected = np.broadcast_to(velocity, delta[valid].shape)
                np.testing.assert_allclose(delta[valid], expected, atol=8e-6, rtol=8e-6)
                np.testing.assert_array_equal(delta[~valid], 0)

    def test_zero_control_recomputes_every_geometry_channel(self):
        x, m = self.sample()
        m[::4, 50:65] = False
        original = features(x, m, 30, len(x)/30)
        zero = features(x, m, 30, len(x)/30, "zero")
        another = features(x * 11 + 3, m, 30, len(x)/30, "zero")
        np.testing.assert_array_equal(zero, another)
        np.testing.assert_array_equal(zero[:, :8*K], 0)
        np.testing.assert_array_equal(zero[:, 8*K:], original[:, 8*K:])

    def test_missing_nonfinite_coordinates_are_ignored(self):
        x, m = self.sample()
        m[::3, 30:40] = False
        good = features(x, m, 30, len(x)/30)
        x[m == False] = np.nan
        changed = features(x, m, 30, len(x)/30)
        np.testing.assert_array_equal(changed, good)
        self.assertTrue(np.isfinite(changed).all())
        x[0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            features(x, m, 30, len(x)/30)

    def test_static_has_no_velocity_even_with_missing_landmarks(self):
        x, m = self.sample()
        m[::3, 0:35] = False
        m[1::4, 45:70] = False
        f = features(x, m, 30, len(x)/30, "static")
        np.testing.assert_array_equal(f[:, 4*K:8*K], 0)
        np.testing.assert_array_equal(f[:, 8*K:9*K].astype(bool), m)

    def test_reverse_moves_geometry_and_masks_before_differences(self):
        x, m = self.sample()
        m[::3, 35:42] = False
        got = features(x, m, 30, len(x)/30, "reverse")
        expected = features(x[::-1], m[::-1], 30, len(x)/30)
        np.testing.assert_array_equal(got, expected)

    def test_shuffle_is_repeatable_and_keeps_exact_mask_groups(self):
        x, m = self.sample(20)
        # Unique frame IDs in every point make group membership observable.
        x[:] = np.arange(20)[:, None, None]
        m[::2, 34] = False
        got = features(x, m, 30, len(x)/30, "shuffle", seed=5)
        repeated = features(x, m, 30, len(x)/30, "shuffle", seed=5)
        np.testing.assert_array_equal(got, repeated)
        np.testing.assert_array_equal(got[:, 8*K:9*K].astype(bool), m)
        frame_ids = got[:, 0].astype(int)
        np.testing.assert_array_equal(np.sort(frame_ids[::2]), np.arange(0, 20, 2))
        np.testing.assert_array_equal(np.sort(frame_ids[1::2]), np.arange(1, 20, 2))
        shuffled_xy = got[:, :2*K].reshape(20, K, 2)
        rebuilt = features(shuffled_xy, m, 30, len(x)/30)
        np.testing.assert_array_equal(got, rebuilt)

    def test_one_native_frame_has_no_velocities(self):
        x, m = self.sample(1)
        f = features(x, m, 30, 1/30)
        np.testing.assert_array_equal(f[:, 4*K:8*K], 0)
        np.testing.assert_array_equal(f[:, 10*K:12*K], 0)
        np.testing.assert_array_equal(sample_indices(1, 30, "physical16"), [0])
        np.testing.assert_allclose(f[:, -1], np.log(1/30), rtol=1e-7)
        for duration in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                features(x, m, 30, duration)

    def test_sampling_receipt_counts_duplicates_and_real_steps(self):
        fixed = sampling_receipt(5, 30, "fixed48")
        self.assertEqual(fixed["duplicate_samples"], 43)
        self.assertEqual(fixed["distinct_sampled_frames"], 5)
        self.assertTrue(fixed["first_and_last_retained"])
        physical = sampling_receipt(61, 30, "physical16")
        self.assertEqual(physical["sampled_frames"], 33)
        self.assertEqual(physical["duplicate_samples"], 0)
        self.assertEqual(physical["effective_hz"], 16.0)


if __name__ == "__main__":
    unittest.main()
