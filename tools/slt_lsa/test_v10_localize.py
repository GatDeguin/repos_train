"""Synthetic tests for held-out cross-seed temporal controls."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from .v6 import SEEDS
from .v9_data import save
from .v10 import ensemble
from .v10_localize import SPAN, check, choose, effect, erase, probe, summarize
from .v10_mil import Detector


def moving(n):
    x = np.zeros((n, 505), dtype="f")
    x[:, 404:] = 1
    x[:, :202] = np.arange(n)[:, None] / 64
    return x


class MatchingTests(unittest.TestCase):
    def test_disjoint_phase_and_partial_end(self):
        for n in (60, 61, 62, 63):
            for peak in range((n + 3) // 4):
                pair = choose(moving(n), peak)
                self.assertEqual(pair["status"], "matched")
                a, b = pair["target"]["start"], pair["control"]["start"]
                self.assertGreaterEqual(abs(a - b), SPAN)
                self.assertEqual(a % 4, b % 4)
                self.assertLessEqual(a, 4 * peak)
                self.assertGreaterEqual(a + SPAN, min(n, 4 * peak + 4))
                self.assertLessEqual(b + SPAN, n)
                self.assertEqual(
                    pair["target"]["activity"], pair["control"]["activity"]
                )

    def test_exclusions_and_no_padding_peak(self):
        self.assertEqual(choose(moving(23), 0)["status"], "too_short")
        self.assertEqual(choose(moving(40) * 0, 0)["status"], "inactive")
        x = moving(24)
        x[12:, 421:463] = 0
        self.assertEqual(choose(x, 0)["status"], "unmatched")
        x = moving(24)
        x[12:, :202] *= 1.8
        self.assertEqual(choose(x, 0)["status"], "unmatched")
        with self.assertRaises(ValueError):
            choose(x, 6)

    def test_masking_preserves_length_and_unrelated_points(self):
        x = moving(33)
        x[:, 202:404] = 7
        y = erase(x, 6)
        self.assertTrue((x[:, 404:] == 1).all())
        self.assertTrue((y[6:18] == 0).all())
        self.assertTrue((y[:, 202:404] == 0).all())
        np.testing.assert_array_equal(y[18:, :202], x[18:, :202])
        np.testing.assert_array_equal(y[:6, 404:], x[:6, 404:])
        with self.assertRaises(ValueError):
            erase(x, 25)

    def test_drop_specificity(self):
        before = torch.zeros(8)
        proposal = torch.tensor([-999.0, -999.0, -5.0, -2.0, -2.0, -2.0, -2.0, 0.0])
        control = torch.tensor([999.0, 999.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        out = effect(before, proposal, control, [2, 3, 4, 5, 6])
        self.assertEqual(out["drop"], 5.0)
        self.assertEqual(out["control_drop"], 1.0)
        self.assertEqual(out["gain"], 4.0)
        self.assertEqual(out["specificity"], 2.0)
        self.assertAlmostEqual(out["rest_specificity"], 2.4)
        with self.assertRaises(ValueError):
            effect(before, proposal, control, [1, 2, 3, 4, 5])

    def test_probe_held_out_seed_order_and_lexical_selection(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(341)
            models = [(Detector(10).eval(), torch.zeros(10)) for _ in SEEDS]
        # The highest two raw logits are operators. Force a known lexical
        # winner in seed one only. The other two seeds favor another form.
        with torch.no_grad():
            for j, (net, _) in enumerate(models):
                net.lex.bias[:2].fill_(200)
                net.lex.bias[2 + j] = 100
        xs = [moving(i) for i in range(60, 95)]
        scores = ensemble(models, xs)
        all_rows = probe(models, xs, scores)
        self.assertEqual(len(all_rows), 35)
        for row in all_rows:
            self.assertEqual(row["classes"][0], 2)
            self.assertEqual(set(row["effects"]), set(map(str, SEEDS[1:])))
        scores[2, 34, 7] += 1
        with self.assertRaises(ValueError):
            probe(models, xs, scores)

    def test_coverage_prevalence_and_idempotence(self):
        rows = [
            {"key": str(i), "episode": e, "classes": [k], "status": "unmatched"}
            for i, (e, k) in enumerate([("a", 2), ("a", 3), ("b", 2)])
        ]
        summary = summarize(
            rows, ["AGUA,", "pez", "tren"], ["@neg", "@q", "agua", "pez"]
        )
        self.assertEqual(summary["present"], 2)
        self.assertAlmostEqual(summary["prevalence"], 2 / 3)
        self.assertAlmostEqual(summary["within_episode_expected"], 1 / 3)
        self.assertEqual(summary["present_matched"], 0)
        self.assertIsNone(summary["hit"])
        self.assertEqual(summary, json.loads(json.dumps(summary)))
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            save(path / "summary.json", summary)
            save(path / "summary.json", summary)
            save(path / "seals.json", {})
            with self.assertRaises(ValueError):
                check(path)


if __name__ == "__main__":
    unittest.main()
