"""Offline regression tests for temporal localization and paired interventions."""

import unittest

import numpy as np
import torch

from .erase import erase, intervals
from .localization import analyze, debias, queries, specific, window_scores
from .substitute import marker, replace_window, score_pairs
from .temporal import TimedTranslator, ctc, sequence_ids, vocabulary


def data(n, v):
    return {
        "pos": np.full((n, 101, 2), v, "f"),
        "mask": np.ones((n, 101), bool),
        "body": np.full((n, 14), v, "f"),
        "motion": np.zeros((n, 101, 2), "f"),
        "rgb": np.full(((n + 3) // 4, 3, 384), v, "f"),
    }


class TestTemporal(unittest.TestCase):
    def test_steps(self):
        for n in range(16, 530):
            windows = intervals(n)
            self.assertEqual(len({b - a for a, b in windows}), 1)
            self.assertTrue(
                all(0 <= a < b <= n and a % 4 == b % 4 == 0 for a, b in windows)
            )
            self.assertTrue(all(windows[i][1] <= windows[i + 1][0] for i in range(3)))
            self.assertEqual(window_scores(np.ones((32, 4)), n).shape, (4, 4))
        with self.assertRaises(ValueError):
            intervals(15)

    def test_sync(self):
        d = data(67, 1)
        d["motion"].fill(1)
        z = erase(d, 1)
        self.assertFalse(z["mask"][16:32].any())
        self.assertFalse(z["motion"][16:33].any())
        self.assertTrue(z["motion"][33].all())
        self.assertFalse(z["rgb"][4:8].any())
        self.assertEqual(z["rgb"].sum(), 13 * 3 * 384)
        self.assertTrue(d["pos"].all())

    def test_splice(self):
        a, b = data(64, 1), data(32, 2)
        b["pos"][24:28] = 3
        b["mask"][26] = False
        out = replace_window(a, b, 1, 3)
        self.assertTrue((out["pos"][16] == 3).all())
        self.assertTrue((out["pos"][31] == 2).all())
        self.assertTrue((out["rgb"][4:8] == 2).all())
        self.assertTrue((out["rgb"][8:] == 1).all())
        self.assertFalse(out["motion"][[16, 32]].any())
        self.assertFalse(out["motion"][~out["mask"]].any())
        self.assertTrue((a["pos"] == 1).all())

    def test_no_reference_order_in_centering(self):
        x = np.random.default_rng(3).normal(size=(5, 4, 7))
        y = x + np.arange(4)[None, :, None] * 25
        np.testing.assert_allclose(debias(x), debias(y), atol=1e-12)
        self.assertFalse(np.array_equal(x.argmax(1), y.argmax(1)))

    def test_word_selection(self):
        self.assertEqual(
            queries("El agua, el mar", {"el", "agua", "mar"}), [(1, "agua"), (3, "mar")]
        )
        words = {"agua": 2, "aire": 2, "luna": 1}
        self.assertEqual(marker("agua aire luna", "luna", words, words), "agua")
        self.assertIsNone(marker("agua agua luna", "luna", words, words))
        self.assertEqual(vocabulary(["aire sol sol"] * 8 + ["de sol"] * 92), ["aire"])
        self.assertEqual(
            sequence_ids(["aire de aire sol"], ["aire", "sol"])[0].tolist(), [1, 1, 2]
        )

    def test_ctc_repeats(self):
        a = torch.zeros(3, 2, 5, requires_grad=True)
        loss = ctc(
            a,
            [
                torch.tensor([1, 1]),
                torch.tensor([], dtype=torch.long),
                torch.tensor([1, 2]),
            ],
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(a.grad[:2].abs().sum().item(), 0)
        self.assertGreater(a.grad[2].abs().sum().item(), 0)

    def test_ctc_only_empty(self):
        x = torch.randn(1, 1, 4, requires_grad=True)
        loss = ctc(x, [torch.tensor([2, 2])])
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertEqual(x.grad.abs().sum().item(), 0)

    def test_local_receives_translation_gradient(self):
        m = TimedTranslator(16, 3)
        x = torch.randn(2, 32, 1496)
        logits, _, scores, _ = m.losses(x, torch.ones((2, 3), dtype=torch.long))
        self.assertEqual(scores.shape, (2, 32, 4))
        logits.square().mean().backward()
        self.assertGreater(m.local[1].weight.grad.abs().sum().item(), 0)

    def test_common_shift(self):
        a = np.array([[0.0, 1.0, 2.0, 3.0]] * 3)
        self.assertEqual(specific(a, 3, 1), 0)
        self.assertIsNone(specific(a[:1], 3, 0))
        a[1, 3] += 1
        self.assertAlmostEqual(specific(a, 3, 1), 1)

    def test_strict_erasure(self):
        p = {"words": ["aire"], "scores": np.array([[[0], [3], [0], [0]]])}
        modes = ["real"] + ["erase" + str(j) for j in range(4)]
        preds = {m: [{"hypothesis": "" if m == "erase1" else "aire"}] for m in modes}
        costs = {m: [[1.0]] for m in modes}

        def query():
            return analyze([{"id": "x", "text": "aire"}], p, costs, preds)[0]

        self.assertTrue(query()["strict"])
        preds["erase0"][0]["hypothesis"] = ""
        self.assertFalse(query()["strict"])
        preds["erase1"][0]["hypothesis"] = "aire"
        self.assertTrue(query()["other_only"])
        preds["real"][0]["hypothesis"] = ""
        self.assertFalse(query()["other_only"])

    def test_both_directions_required(self):
        pairs = [[{"key": "1", "word": "agua"}, {"key": "2", "word": "aire"}]]
        p = {
            "1": {"real": "agua", "target": "aire", "opposite": "agua"},
            "2": {"real": "aire", "target": "agua aire", "opposite": "aire"},
        }

        def q():
            return score_pairs(pairs, p)["summary"]

        self.assertEqual(q()["target_strict"], 0)
        p["2"]["target"] = "agua"
        self.assertEqual(q()["target_strict"], 1)
        p["2"]["real"] = ""
        self.assertEqual(q()["target_both"], 1)
        self.assertEqual(q()["target_strict"], 0)
