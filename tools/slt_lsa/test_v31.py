"""V31 mechanics only; nothing in this module counts as a video or benchmark result."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .v21_data import save
from .v31_blind import get_pair
from .v31_effect import flip, interval
from .v31_fit import D, Local, bags, normalize, vocabulary
from .v31_open import KEYS, candidate_pairs
from .v31_reader import anchors, supported, suppress
from .v31_score import evaluate, scalar


class TestV31(unittest.TestCase):
    def test_tied_profiles(self):
        words, amb = vocabulary(
            [["rojo", "lago", "cielo"]] * 3 + [["rojo"]], ["a", "b", "c", "c"]
        )
        self.assertEqual(words, ["rojo"])
        self.assertEqual(amb, [["cielo", "lago"]])

    def test_groups(self):
        self.assertEqual(vocabulary([["cielo"]] * 4, ["a"] * 4), ([], []))

    def test_rank_not_tie(self):
        z = np.array([[1.0, 2.0, 2.0], [0.1, 0.0, 0.0]])
        _, rank, valid = anchors(z)
        self.assertEqual(rank[0], 3)
        self.assertTrue(valid[0])
        self.assertFalse(valid[1])

    def test_static(self):
        _, _, valid = anchors(np.ones((50, 3)))
        self.assertFalse(valid.any())

    def test_no_credit_without_text(self):
        self.assertFalse(supported([], {}))
        self.assertFalse(supported(["el", "de"], {}))
        self.assertFalse(supported(["no", "come"], {"come": True}))
        self.assertTrue(supported(["no", "come"], {"come": True, "no": True}))
        r = scalar("El tren. No sale. Fin.", [{"text": ""}], set())
        self.assertFalse(r["complete"])
        self.assertEqual(r["wer"], 1)

    def test_insertions(self):
        r = scalar("Llegan.", [{"text": "No llegan 3."}], set())
        self.assertEqual(r["markers"]["digits"]["extra"], 1)
        self.assertEqual(r["markers"]["neg"]["extra"], 1)

    def test_false_anchors(self):
        a = [(0, 2, {"luz", "mar"}), (2, 4, {"sol"})]
        z = np.array([[1.0, 2.0], [0.0, 0.5], [-1.0, 0.0], [0.0, 0.2]])
        r = evaluate(a, np.arange(4), z, ["luz", "mar"])
        self.assertEqual((r["hit"], r["first"], r["auc"]), (2, 1, 1))
        self.assertEqual(evaluate(a, np.arange(4), z[::-1], ["luz", "mar"])["hit"], 0)

    def test_same_term_everywhere(self):
        q = [(0, 2, {"mar"}), (2, 4, {"mar"})]
        self.assertEqual(evaluate(q, np.arange(4), np.ones((4, 1)), ["mar"])["n"], 0)

    def test_pool_padding(self):
        x = torch.ones(2, 5, 3)
        x[0, 2:] = 1000
        a, _b = bags(x, torch.tensor([2, 5]))
        torch.testing.assert_close(a, torch.ones(2, 3))

    def test_missing(self):
        x = np.array([[np.nan, 1.0], [3.0, np.nan], [5.0, np.nan]])
        self.assertTrue(np.isfinite(normalize(x, [0.0, 1.0])).all())
        self.assertEqual(normalize(x, [0.0, 1.0])[1, 2], 0)

    def test_local_receptive_field(self):
        net = Local(3).eval()
        x = torch.zeros(1, 100, D * 2)
        y = net(x)
        x[:, 40] = 1
        torch.testing.assert_close(y[:, :34], net(x)[:, :34])
        torch.testing.assert_close(y[:, 47:], net(x)[:, 47:])

    def test_swap(self):
        p = np.arange(100)
        for t in [0, 27, 99]:
            a, b = interval(t, len(p))
            self.assertEqual(b - a, 18)
            q = flip([p], a, b, "reverse")[0]
            self.assertTrue(np.array_equal(p, flip([q], a, b, "reverse")[0]))
            self.assertTrue(np.array_equal(p[b:], q[b:]))
        with self.assertRaises(ValueError):
            flip([p], -1, 18, "reverse")

    def test_no_cross_sample(self):
        x = np.ones((45, 505))
        q = suppress([x], "face_only")[0]
        self.assertTrue(x.all())
        self.assertTrue(q[:, 404 + 59 :].all())
        self.assertFalse(q[:, 404 + 7 : 404 + 59].any())

    def test_one_axis_screen(self):
        r = {k: "" for k in KEYS}
        r[KEYS[0]] = "Mi gato come pescado."
        r[KEYS[1]] = "Mi gato no come pescado."
        self.assertEqual(len(candidate_pairs(r)), 1)
        r[KEYS[1]] = "Mi gato no come chocolate."
        self.assertEqual(len(candidate_pairs(r)), 0)

    def test_hash_guard(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tracks31").mkdir()
            z = np.ones((40, 505))
            np.savez(root / "tracks31/a.npz", even=z, odd=z)
            h = save(
                root / "tracks31/a.json",
                {"streams": [{"length": 40, "sha": "changed"}] * 2},
            )
            with self.assertRaises(ValueError):
                get_pair(root, "a", h)
