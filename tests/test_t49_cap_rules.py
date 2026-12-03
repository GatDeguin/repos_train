"""Regression contracts for the production cap/empty-source boundary."""
import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
from t49_cap_rules import capped_delta, require_nonempty_lengths


class CapContracts(unittest.TestCase):
    def test_cap2_preserves_the_original_residual(self):
        for raw in (-3.0, -0.2, 0.0, 0.7, 3.0):
            self.assertEqual(capped_delta(raw, 2.0, math.tanh), 2 * math.tanh(raw))

    def test_cap8_can_correct_a_margin_that_cap2_cannot(self):
        # Prior target=0, rival=6. One finite raw output, same in both arms.
        low_target = capped_delta(2.0, 2.0, math.tanh)
        low_rival = 6.0 + capped_delta(-2.0, 2.0, math.tanh)
        high_target = capped_delta(2.0, 8.0, math.tanh)
        high_rival = 6.0 + capped_delta(-2.0, 8.0, math.tanh)
        self.assertLess(low_target, low_rival)
        self.assertGreater(high_target, high_rival)

    def test_both_caps_have_initial_derivative_two(self):
        for cap in (2.0, 8.0):
            derivative = capped_delta(1e-6, cap, math.tanh) / 1e-6
            self.assertAlmostEqual(derivative, 2.0, places=10)

    def test_finite_inputs_produce_finite_bounded_corrections(self):
        for cap in (2.0, 8.0):
            for raw in (-1e100, -5.0, 0.0, 5.0, 1e100):
                value = capped_delta(raw, cap, math.tanh)
                self.assertTrue(math.isfinite(value))
                self.assertLessEqual(abs(value), cap)

    def test_invalid_caps_are_rejected(self):
        for cap in (0.0, -2.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                capped_delta(1.0, cap, math.tanh)

    def test_blank_source_is_rejected_before_language_generation(self):
        for lengths in ([], [0], [2, 0], [-1, 3]):
            with self.assertRaises(ValueError):
                require_nonempty_lengths(lengths)

    def test_observed_zero_geometry_still_has_valid_source_frames(self):
        # The geometry-free comparator retains masks and duration. It is not
        # the all-padding/empty stream and must pass the same temporal guard.
        require_nonempty_lengths([1, 4, 9])


if __name__ == "__main__":
    unittest.main()
