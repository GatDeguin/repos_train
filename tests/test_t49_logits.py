"""Regression: a learned visual score must be able to overturn a strong prior."""
import pathlib
import sys
import unittest
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
from t49_logits import combine_logits


class LogitReachability(unittest.TestCase):
    def test_visual_evidence_can_overturn_twenty_point_prior_margin(self):
        prior = np.array([[20.0, 0.0, -2.0]])
        visual = np.array([[0.0, 21.0, 0.0]])
        actual = combine_logits(prior, visual, 1.0)
        self.assertEqual(int(actual.argmax(-1)[0]), 1)

    def test_prior_can_be_suppressed_without_erasing_visual_evidence(self):
        visual = np.array([[0.0, 3.0]])
        first = combine_logits(np.array([[50.0, 0.0]]), visual, 0.0)
        second = combine_logits(np.array([[-90.0, 80.0]]), visual, 0.0)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(int(first.argmax(-1)[0]), 1)


if __name__ == "__main__":
    unittest.main()
