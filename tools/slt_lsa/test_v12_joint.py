"""Invariants for the V12 lexical diagnostics."""

import unittest
from itertools import product

import numpy as np

from .v12_agreement import votes
from .v12_compose import best, endpoint_fit
from .v12_joint import Decoder, lengths
from .v12_score import counts, decision


class JointTests(unittest.TestCase):
    def test_agreement_and_budget(self):
        table = {
            "lex": [
                ["si", "other", 1, []],
                ["es", "root", 1, []],
                ["no", "neg", 1, []],
            ],
            "pairs": [["no", "neg", "es"]],
        }
        d = Decoder(table, np.zeros(5))
        z = np.array([[3.0, 2.0, 1.0, np.log(3), 5.0]])
        n = lengths(z, 3)
        self.assertEqual(n.tolist(), [2])
        self.assertEqual(d.choose(z, n, support=np.array([[1]])), d.choose(z, n, "v11"))
        self.assertEqual(
            d.choose(z, n, support=np.array([[2]])),
            [[["es", "root", ""], ["no", "neg", "es"]]],
        )
        self.assertEqual(d.choose(z, n - 1), [[["si", "other", ""]]])
        with self.assertRaises(ValueError):
            d.choose(z, n + 2)

    def test_support_must_cross_broadcasts(self):
        ids = np.array([[0, 1, 1], [1, 2, 0]])
        ep = np.array(["a", "a", "b"])
        positive = np.array([[1, 1], [1, 0], [1, 0]])
        self.assertEqual(votes(ids, ep, positive).tolist(), [[1, 1], [2, 1]])
        tags, known, y = endpoint_fit(
            [[["no", "neg", "va"]], [["no", "neg", "va"]], [["no", "neg", "es"]]], ep
        )
        self.assertEqual(tags, [("neg", 0, "no")])
        self.assertEqual(y.sum(), 3)
        self.assertEqual(len(known), 2)

    def test_new_pairs_match_exhaustive_search(self):
        rng = np.random.default_rng(47)
        labels = list("abcdef")
        grid = [(l, "subject", r) for l, r in product(labels, repeat=2)]
        for p in [0.0, 0.2, 0.8, 1.0]:
            for _ in range(30):
                seen = {e for e in grid if rng.random() < p}
                a, b = rng.integers(-2, 3, (2, len(labels)))
                candidates = [
                    (-a[labels.index(l)] - b[labels.index(r)], (l, t, r))
                    for l, t, r in grid
                    if l != r and (l, t, r) not in seen
                ]
                expected = list(min(candidates)[1]) if candidates else None
                self.assertEqual(best(labels, labels, a, b, "subject", seen), expected)

    def test_multiplicity_and_questions(self):
        s = ["x", "subject", "x"]
        self.assertEqual(counts([s], [s])["both"], 0)
        self.assertEqual(counts([s], [s, s])["hits"], 1)
        self.assertEqual(
            counts([], [["x", "question_root", ""]])["question_role_fp"], 1
        )

    def test_more_false_questions_blocks_promotion(self):
        ref = {
            "f1": 0.01,
            "word_precision": 0.3,
            "precision": 0.02,
            "neg_role_fp": 2,
            "question_role_fp": 1,
        }
        x = dict(ref, f1=0.05, targets=1000, question_role_fp=2)
        stats = {
            "modes": {"real": x, "v11": ref, "availability": ref, "permuted": ref},
            "episodes": 25,
            "clean": {"real": x, "v11": ref},
            "vs": {"v11": {"gain": 0.04, "interval": [0.01, 0.06]}},
        }
        r = decision(stats, "agreement")
        self.assertFalse(r["passed"])
        self.assertFalse(r["checks"]["question"])
        x["question_role_fp"] = 1
        r = decision(stats, "agreement")
        self.assertTrue(r["passed"])
        self.assertFalse(r["release"] or r["human_evaluation"])
