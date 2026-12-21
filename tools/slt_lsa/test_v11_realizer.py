"""Invariants independent of checkpoints or the original media."""

import unittest

import numpy as np
import torch

from .v11 import decode, sentence, stable_pointer
from .v11_face import motion, predict, score
from .v11_realizer import Realizer, collate, example, observation
from .v11_roles import intervene
from .v11_score import accuracy, decision


class TestPointer(unittest.TestCase):
    def test_ties_masked_and_finished(self):
        scores = torch.tensor(
            [[0.0, 1e-11, 0.0], [0.0, 1e-7, -2.0], [10.0, -4.0, -4.0], [2.0, 2.0, 2.0]],
            dtype=torch.double,
        )
        mask = torch.tensor(
            [[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 1, 1]], dtype=torch.bool
        )
        self.assertEqual(stable_pointer(scores, mask).tolist(), [0, 1, 1, 0])

    def test_copy_unknown_and_question(self):
        e = [
            ["dos", "quantity", "vasos"],
            ["vasos", "object", ""],
            ["dos", "quantity", "vasos"],
        ]
        a, b = example(e, {}, "¿dos vasos dos?")
        np.testing.assert_array_equal(a, observation(e[::-1], {}))
        self.assertEqual(b[:, 0].tolist(), [0, 2, 1])
        self.assertEqual(
            sentence(sorted(e), b[:, 0].tolist(), b[:, 1:].tolist()), "¿dos vasos dos?"
        )
        with self.assertRaises(ValueError):
            sentence(e, [0, 0, 1], b[:, 1:])
        with self.assertRaises(ValueError):
            example(e, {}, "dos vasos")

    def test_bag_keeps_multiplicities_and_erases_edges(self):
        e = [["voy", "root", ""], ["no", "neg", "voy"], ["no", "other", ""]]
        b = intervene(e, "bag")
        self.assertEqual([w for w, _, _ in b], ["no", "no", "voy"])
        x = observation(b, {})
        self.assertFalse(x[:, [1, 2, 4]].any())

    def test_batch_padding_no_extra_outputs(self):
        net = Realizer(2).double().eval()
        events = [[["ir", "root", ""]], [["no", "neg", "ir"], ["ir", "root", ""]]]
        m, _ = collate([(observation(row, {}), None) for row in events])
        seq, marks = decode([net], m)
        self.assertEqual(seq[0][0], 0)
        self.assertEqual(sorted(seq[1]), [0, 1])
        self.assertEqual(len(sentence(events[0], seq[0], marks[0]).split()), 1)


class TestV11Gate(unittest.TestCase):
    def test_no_credit_across_clips_or_duplicates(self):
        x = ["no", "neg", "corre"]
        d = accuracy([[x, x], []], [[x], [x]], {("no", "neg", 1)})
        self.assertEqual(d["linked"]["tp"], 1)
        self.assertEqual(d["neg_head"]["fp"], 1)
        self.assertEqual(d["neg_head"]["fn"], 1)

    def test_all_internal_pass_still_not_release(self):
        real = {
            "semantic": {"successes": 1},
            "content": 0.4,
            "wer": 0.3,
            "surface": {"bigram": 0.3},
            "neg": {"fp": 0},
            "complete_question": {"fp": 0},
            "neg_head": {"tp": 1},
            "q_topic": {"tp": 1},
        }
        old = {
            "semantic": {"successes": 0},
            "content": 0.3,
            "wer": 0.4,
            "surface": {"bigram": 0.2},
            "neg": {"fp": 0},
            "complete_question": {"fp": 0},
        }
        modes = dict.fromkeys(
            ["swap", "shuffle", "availability", "permuted", "bag"], old
        )
        s = {
            key: {"modes": dict(modes, real=real), "v10": old}
            for key in ["test", "unseen"]
        }
        d = decision(s)
        self.assertTrue(d["historical_pass"])
        self.assertFalse(d["release"] or d["human_evaluation"])
        old["semantic"]["successes"] = 1
        self.assertFalse(decision(s)["historical_pass"])
        real["semantic"]["successes"] = old["semantic"]["successes"] = 0
        self.assertFalse(decision(s)["historical_pass"])


class TestFace(unittest.TestCase):
    def test_no_motion_through_gaps(self):
        a = np.array([[0.0], [0.0], [1.0], [2.0], [2.0]])
        self.assertFalse(motion(a, np.array([1, 1, 0, 1, 1], dtype=bool)).any())
        self.assertTrue(motion(a, np.ones(5, dtype=bool)).any())
        self.assertFalse(motion(a[:1], np.zeros(1, dtype=bool)).any())

    def test_labels_hidden_for_all_branches(self):
        ep = np.repeat(np.arange(5), 4)
        x = {
            k: np.arange(40).reshape(20, 2)
            for k in ("base", "local", "availability", "shuffled")
        }
        y = np.array([[1, 0], [0, 1]] * 10, dtype=float)
        v = predict(x, y, ep, ep)
        y[:4] = 1 - y[:4]
        w = predict(x, y, ep, ep)
        for k in w:
            np.testing.assert_array_equal(v[k][:4], w[k][:4])
        ties = {k: np.zeros_like(y) for k in w}
        result = score(np.arange(20).reshape(-1, 2), y, ties, ep, ep, 0)
        self.assertEqual(result["score"]["extended"], 0.5)
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
