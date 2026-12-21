"""Only synthetic examples for the post-generation lexical control."""

import json
import unittest
from hashlib import sha256

import numpy as np
import torch

from .v10_specific import TOLERANCE, specific


class SpecificTests(unittest.TestCase):
    def test_uniform_clip_gain_cannot_identify_three_words_against_one(self):
        y = torch.tensor([[1, 0, 1, 1, 1, 0], [0, 1, 0, 0, 0, 1]])
        z = torch.tensor(
            [[200.0, -150.0, 1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
        )
        s = specific(y, z, ["episode"] * 2)
        self.assertEqual(s["n"], 1)
        self.assertEqual(s["comparisons"], 3)
        self.assertEqual(s["score"], 0.5)
        self.assertEqual(s["tolerant"], 0.5)
        self.assertIsNone(s["without_largest"])

    def test_offsets_cancel_and_swap_reverses_score(self):
        y = np.array([[1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 1, 0]])
        z = np.array([[-10, 10, 3, 2, -100, 80], [20, -20, 1, 4, 100, -80]])
        ep = ["x", "x"]
        self.assertEqual(specific(y, z, ep)["score"], 1)
        add = np.arange(6)[None, :] + np.array([[40], [-83]])
        self.assertEqual(specific(y, z, ep), specific(y, z + add, ep))
        self.assertEqual(specific(y, z[::-1], ep)["score"], 0)
        self.assertEqual(specific(y[::-1], z[::-1], ep), specific(y, z, ep))

    def test_pair_weights_not_vote_counts_and_leave_one_source_out(self):
        y = np.array(
            [
                [0, 0, 1, 1, 0, 0],
                [0, 0, 0, 0, 1, 1],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 0, 1, 0, 0],
            ]
        )
        z = y.copy()
        z[2:] = 1 - z[2:]
        r = specific(y, z, ["s1"] * 2 + ["s2"] * 4)
        self.assertEqual((r["n"], r["comparisons"]), (3, 6))
        self.assertAlmostEqual(r["score"], 1 / 3)
        self.assertEqual(r["episode_macro"], 0.5)
        self.assertEqual(r["without_largest"], 1)
        self.assertEqual(r["without_largest_tolerant"], 1)
        self.assertEqual(r["largest_episode"], sha256(b"s2").hexdigest())
        self.assertEqual(r["by_episode"][sha256(b"s1").hexdigest()]["leave_one_out"], 0)
        self.assertNotIn("s1", json.dumps(r, allow_nan=False))

    def test_one_sided_and_shared_labels_excluded(self):
        y = np.array([[1, 0, 1, 1], [0, 1, 1, 0], [0, 0, 0, 1], [0, 1, 0, 1]])
        r = specific(y, y, ["same"] * 4)
        self.assertEqual(r["n"], 0)
        self.assertEqual(r["pairs"], 2)
        for field in (
            "score",
            "tolerant",
            "largest_episode",
            "without_largest",
            "episode_macro",
        ):
            self.assertIsNone(r[field])

    def test_ties_near_threshold_are_symmetric(self):
        y = np.array([[0, 0, 1, 0], [0, 0, 0, 1]])
        for v, expected, tolerant in [
            (0, 0.5, 0.5),
            (TOLERANCE, 1, 0.5),
            (-TOLERANCE, 0, 0.5),
            (2 * TOLERANCE, 1, 1),
        ]:
            z = np.zeros_like(y, dtype=float)
            z[0, 2] = v
            r = specific(y, z, ["e"] * 2)
            self.assertEqual((r["score"], r["tolerant"]), (expected, tolerant))

    def test_unpaired_uses_all_within_source_only(self):
        y = np.column_stack((np.zeros((5, 2)), np.eye(5)))
        ep = ["a", "b", "a", "c", "a"]
        r = specific(y, y, ep, paired=False)
        self.assertEqual(r["n"], 3)
        self.assertEqual(r["pairs"], 3)
        self.assertEqual(r["episodes"], 1)
        self.assertEqual(len(r["by_episode"]), 3)
        self.assertIsNone(r["without_largest"])

    def test_malformed(self):
        y = np.array([[0, 0, 1, 0], [0, 0, 0, 1]])
        with self.assertRaises(ValueError):
            specific(y, y, ["a", "b"])
        with self.assertRaises(ValueError):
            specific(y[:1], y[:1], ["a"])
        with self.assertRaises(ValueError):
            specific(y, np.full_like(y, np.nan, dtype=float), ["a"] * 2)
        with self.assertRaises(ValueError):
            specific(y * 2, y, ["a"] * 2)
        with self.assertRaises(ValueError):
            specific(y[:, :2], y[:, :2], ["a"] * 2)


if __name__ == "__main__":
    unittest.main()
