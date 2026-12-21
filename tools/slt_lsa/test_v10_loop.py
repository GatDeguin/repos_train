"""Bounded loop, numerical and non-release safeguards."""

import unittest

import numpy as np
import torch

from .v10 import nuisance, nuisance_scores, ridge, transform
from .v10_diagnose import replacements
from .v10_loop import accept, concepts, ranks
from .v10_recount import self_test
from .v10_rsi import next_step
from .v10_score import unit_stats, verdict


def criteria(w, n, q):
    return {
        k: {"score": s} for k, s in (("words", w), ("negative", n), ("question", q))
    }


class CycleTests(unittest.TestCase):
    def test_rollback(self):
        old = criteria(0.53, 0.5, 0.5)
        self.assertTrue(accept(None, old))
        self.assertFalse(accept(old, criteria(0.539, 0.59, 0.6)))
        self.assertFalse(accept(old, criteria(0.6, 0.43, 0.5)))
        self.assertTrue(accept(old, criteria(0.55, 0.45, 0.5)))
        with self.assertRaises(ValueError):
            concepts([{"split": "test", "text": "oculto"}])

    def test_near_tie_and_exclusive(self):
        y = torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
        z = y * 1e-7
        q = unit_stats(y, z, ["x", "x"])
        self.assertEqual(q["words"]["score"], 1.0)
        self.assertEqual(q["words"]["tolerant"], 0.5)
        self.assertEqual(q["specific"]["tolerant"], 0.5)
        self.assertIsNone(q["question"]["score"])
        with self.assertRaises(ValueError):
            unit_stats(y, z, ["x", "y"])
        with self.assertRaises(ValueError):
            ranks(y, z * float("inf"))

    def test_source_weight_and_order(self):
        y = torch.eye(2).repeat(3, 1)
        z = y.clone()
        z[-2:] = -z[-2:]
        q = unit_stats(y, z, ["x"] * 4 + ["y"] * 2)
        self.assertEqual(q["negative"]["score"], 2 / 3)
        self.assertEqual(q["negative"]["episode_macro"], 0.5)
        self.assertEqual(q["negative"]["episodes"], 2)
        self.assertEqual(q["negative"]["source_flip_tail"], 0.5)

    def test_controls(self):
        x = np.random.default_rng(8907).normal(size=(32, 1276)).astype("f")
        x[:, 404:505] = 1
        blank = transform(x, "blank")
        self.assertFalse(blank.any())
        self.assertTrue(
            np.array_equal(transform(x, "static")[:, 202:404], blank[:, 202:404])
        )
        self.assertEqual(len(transform(x, "trim")), 18)
        self.assertTrue(np.array_equal(transform(x, "reverse")[:, :202], x[::-1, :202]))
        self.assertTrue(
            np.array_equal(transform(x, "shuffle"), transform(x, "shuffle"))
        )
        self.assertFalse(transform(x, "no_face")[:, 463:505].any())
        self.assertFalse(transform(x, "no_hands")[:, 421:463].any())
        with self.assertRaises(ValueError):
            transform(x, "caption")

    def test_availability_blind_to_values(self):
        samples = [np.ones((n, 505), dtype="f") for n in (9, 32, 47, 51)]
        y = torch.eye(len(samples))
        baseline = ridge(samples, y)
        before = nuisance_scores(baseline, samples)
        samples[1][:, :404] = -42
        self.assertTrue(torch.equal(before, nuisance_scores(baseline, samples)))
        with self.assertRaises(ValueError):
            nuisance(np.ones((0, 505)))

    def test_reference_replacement_does_not_mutate_input(self):
        z = torch.arange(12).view(3, 4).float()
        initial = z.clone()
        y = torch.eye(3, 4)
        q = replacements(z, y)
        self.assertTrue(torch.equal(z, initial))
        self.assertTrue(torch.equal(q["reference_words"][:, :2], z[:, :2]))
        self.assertTrue(torch.equal(q["reference_operators"][:, 2:], z[:, 2:]))
        self.assertTrue(torch.equal(q["reference_all"], 20 * y - 10))

    def test_empty_output_cannot_release(self):
        r = {
            "semantic": {"successes": 0},
            "content": 0.0,
            "wer": 1.0,
            "rank": {"words": {"score": 0.5}, "specific": {"tolerant": 0.5}},
        }
        for k in ("neg", "neg_head", "q_topic", "complete_question"):
            r[k] = {"f1": 0}
        cond = {
            k: r
            for k in ("real", "availability", "permuted", "shuffle", "reverse", "swap")
        }
        summary = {p: {"conditions": cond} for p in ("fresh_dev", "test", "unseen")}
        history = {p: {"arms": {"C": {"real": r}}} for p in ("test_filtered", "unseen")}
        d = verdict(summary, history)
        self.assertFalse(d["release"] or d["lexical_transfer"] or d["semantic_screen"])
        diag = {p: {"reference_all": r} for p in summary}
        state = next_step(d, summary, diag)
        self.assertEqual(state["first_unresolved"], "visual_transfer")
        self.assertFalse(state["human_validation"])
        self.assertFalse(state["refit_on_exposed_test"])

    def test_independent_recount(self):
        self.assertEqual(self_test()["synthetic"], "passed")
