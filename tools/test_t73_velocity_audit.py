"""Artificial motion fixtures only; no source poses, network or training."""
import importlib
import unittest

try:
    import numpy as np
    import torch
    import safetensors.torch
except ModuleNotFoundError:
    np = torch = None


@unittest.skipIf(torch is None, "velocity audit checks require the training runtime")
class ConstantVelocityTests(unittest.TestCase):
    def setUp(self):
        try:
            self.p = importlib.import_module("t73_velocity_audit")
        except ModuleNotFoundError:
            self.fail("constant-velocity diagnostic is not implemented")
        self.times = np.array([list(np.arange(14) / 32.) + [.5, .625]])
        self.future = np.array([[.6875, .8125, 1.0625]])
        self.speed = np.array([2., -4.])
        self.x = np.broadcast_to(self.times[:, :, None, None] * self.speed, (1, 16, 42, 2)).copy().astype(np.float32)
        self.mask = np.ones((1, 16, 42), bool)

    def test_irregular_clock_linear_motion_has_exactly_zero_prediction_error(self):
        prediction, valid = self.p.constant_velocity(self.x, self.mask, self.times, self.future)
        expected = np.broadcast_to(np.array([[[.125, -.25], [.375, -.75], [.875, -1.75]]])[:, :, None], (1, 3, 42, 2))
        np.testing.assert_array_equal(prediction, expected)
        self.assertTrue(valid.all())

    def test_occlusion_falls_back_to_zero_without_searching_back_or_filling(self):
        self.mask[:, -2, 0] = False
        self.mask[:, -1, 1] = False
        self.x[:, -2, 0] = np.nan
        prediction, valid = self.p.constant_velocity(self.x, self.mask, self.times, self.future)
        np.testing.assert_array_equal(prediction[:, :, :2], 0.)
        self.assertFalse(valid[:, :2].any())
        self.assertTrue(valid[:, 2:].all())
        self.assertTrue(np.isfinite(prediction).all())

    def test_large_or_zero_gap_falls_back_to_persistence(self):
        for previous in (.484, .625):
            self.times[:, -2] = previous
            prediction, valid = self.p.constant_velocity(self.x, self.mask, self.times, self.future)
            self.assertFalse(valid.any())
            self.assertFalse(prediction.any())

    def test_only_last_two_observations_are_used_and_extrapolation_is_not_clipped(self):
        original, _ = self.p.constant_velocity(self.x, self.mask, self.times, self.future)
        self.x[:, :-2] += 1000.
        same, _ = self.p.constant_velocity(self.x, self.mask, self.times, self.future)
        np.testing.assert_array_equal(same, original)
        self.x[:, -2] = -8.
        self.x[:, -1] = 8.
        extended, _ = self.p.constant_velocity(self.x, self.mask, self.times, self.future)
        np.testing.assert_array_equal(extended[:, -1], 56.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
