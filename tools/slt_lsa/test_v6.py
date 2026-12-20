import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .camera import glr_sequence
from .model import WIDTH
from .units import FEATURES, UnitTranslator, bins
from .v6 import DENSE, TOTAL, V6Translator, assemble, dense, ordered
from .v6_data import labels
from .v6_gnm import GLR
from .v6_inputs import check_groups
from .v6_predict import intervene
from .v6_score import indicators, summary
from .v6_train import rank_loss


class FaceTests(unittest.TestCase):
    def test_direction_survives(self):
        def input_for(seq):
            x = torch.zeros(4, WIDTH)
            x[:, 118 + 19] = torch.tensor(seq) / 32
            x[1:, 320 + 19] = 2 * x[:, 118 + 19].diff()
            x[:, 404:505] = 1
            return x

        a = input_for([0, 1, -1, 0])
        b = input_for([0, -1, 1, 0])
        torch.testing.assert_close(bins(a), bins(b))
        self.assertFalse(torch.equal(ordered(a), ordered(b)))

    def test_tail_gaps(self):
        for n in [1, 2, 3, 4, 5, 26]:
            x = torch.zeros(n, WIDTH)
            m = (n + 1) // 2
            features = assemble(x, np.ones((m, 729, 3)), np.zeros((m, 3)))
            self.assertEqual(features.shape, ((n + 3) // 4, TOTAL))
            self.assertEqual(features.count_nonzero(), 0)

    def test_uncertainty_and_missing(self):
        p = torch.ones(4, 729, 3)
        box = torch.ones(4, 3)
        p[2, 1, 1] = 10
        before = dense(p, box, 8)
        self.assertGreater(before.abs().sum(), 0)
        p[2, 1, 2] = 100
        self.assertLess(dense(p, box, 8).abs().sum(), before.abs().sum())
        box[2] = 0
        self.assertEqual(dense(p, box, 8).count_nonzero(), 0)

    def test_malformed_glr(self):
        for p in [
            np.zeros((3, 729, 3)),
            np.full((2, 729, 3), np.nan),
            np.full((2, 729, 3), -1),
        ]:
            with self.assertRaises(ValueError):
                dense(p, np.ones((2, 3)), 4)

    def test_clock(self):
        g = (np.ones((729, 3)), np.ones(3))
        frame = lambda t: (None, None, None, None, t)
        seq = [frame(g), frame(None), frame(g)]
        self.assertEqual(glr_sequence(seq)[0].shape, (2, 729, 3))
        with self.assertRaises(ValueError):
            glr_sequence(seq[1:])

    def test_glr_metadata_and_weights(self):
        # No real checkpoint is needed for the negative test.
        with TemporaryDirectory() as d:
            dest = Path(d)
            (dest / "model.tflite").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                GLR(dest)

    def test_feature_isolation(self):
        control = UnitTranslator(21, [4, 5, 6])
        x = torch.randn(2, 4, TOTAL)
        for arm in "ABC":
            net = V6Translator(23, [4, 5, 6], arm)
            net.initialize(control.state_dict())
            net.eval()
            with torch.no_grad():
                a = net.visual_stream(x)
                if arm == "A":
                    torch.testing.assert_close(
                        a, control.eval().visual_stream(x[:, :, :FEATURES])
                    )
                y = x.clone()
                y[:, :, -DENSE:] = 0
                self.assertEqual(torch.equal(net.visual_stream(y), a), arm != "C")
                y = x.clone()
                y[:, :, FEATURES:-DENSE] = 0
                self.assertEqual(torch.equal(net.visual_stream(y), a), arm == "A")

    def test_channel_cross_and_zero(self):
        x = torch.ones(2, TOTAL)
        y = torch.full((4, TOTAL), 7.0)
        cross = intervene([x, y], "C", "cross")
        self.assertTrue((cross[0][:, -DENSE:] == 7).all())
        torch.testing.assert_close(cross[0][:, :-DENSE], x[:, :-DENSE])
        self.assertTrue((cross[1][:, -DENSE:] == 1).all())
        self.assertEqual(
            intervene([x, y], "C", "without")[0][:, -DENSE:].count_nonzero(), 0
        )
        self.assertTrue((x == 1).all())
        with self.assertRaises(ValueError):
            intervene([x], "C", "cross")


class MarkerTests(unittest.TestCase):
    def test_negative_does_not_match_substring(self):
        self.assertEqual(labels("Noticias del sindicato"), [0, 0])
        self.assertEqual(labels("¿No?"), [1, 1])
        self.assertEqual(labels("JAMÁS"), [1, 0])

    def test_incomplete_question(self):
        self.assertEqual(indicators("¿quién"), [0, 1, 0])
        self.assertEqual(indicators("¿?"), [0, 1, 0])
        self.assertEqual(indicators("¿Quién?"), [0, 1, 1])

    def test_pair_strict(self):
        ref = ["No llueve", "sale sol", "¿Qué hora es?", "llegó ayer"]
        preds = [{"text": t} for t in ref]
        s = summary(ref, preds)
        self.assertEqual(
            (s["neg"]["strict"], s["question"]["strict"], s["exact"], s["wer"]),
            (1, 1, 4, 0),
        )
        preds[0]["text"] = "no"
        preds[2]["text"] = "¿Qué?"
        s = summary(ref, preds)
        self.assertEqual(
            (s["neg"]["both"], s["neg"]["strict"], s["question"]["strict"]), (1, 0, 0)
        )
        preds[1]["text"] = "nunca"
        self.assertEqual(summary(ref, preds)["neg"]["fp"], 1)
        self.assertEqual(summary(ref, preds)["neg"]["both"], 0)

    def test_no_double_count(self):
        ref = ["¿hora?", "tarde"]
        h = [
            {"text": "¿¿hora??", "prob": [0.1, 0.1]},
            {"text": "tarde", "prob": [0.1, 0.1]},
        ]
        m = summary(ref, h)
        self.assertEqual(m["question"]["tp"], 1)
        self.assertEqual(m["question"]["ties"], 1)

    def test_contrast_both_orientations(self):
        truth = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        self.assertLess(rank_loss(truth, truth), rank_loss(-truth, truth))
        with self.assertRaises(ValueError):
            rank_loss(truth, truth * 0)

    def test_overlap(self):
        def sample(t):
            return {"key": t, "episode": t, "video": t, "pose": t}

        check_groups([[sample("a")], [sample("b")]])
        for field in sample("a"):
            with self.assertRaises(ValueError):
                check_groups([[sample("a")], [{**sample("b"), field: "a"}]])


class PunctuationTests(unittest.TestCase):
    def test_output_rows_learn_both_symbols(self):
        from .v6_marks import adjust

        x = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]] * 4, dtype=torch.float64
        )
        scores = torch.tensor([[0.0, -6.0, -6.0]] * 12, dtype=torch.float64)
        labels = torch.tensor([1, 2, 0] * 4)
        w, b = adjust(x, scores, labels)
        after = scores.clone()
        after[:, 1:] += x @ w.double().T + b
        torch.testing.assert_close(after.argmax(1), labels)
        torch.testing.assert_close(after[:, 0], scores[:, 0])

    def test_signs_are_not_added_during_decoding(self):
        from .v6 import Vocabulary

        vocab = Vocabulary.__new__(Vocabulary)
        vocab.table = ["", "", "", "", "por", "qué", "¿", "?"]
        self.assertEqual(vocab.decode([4, 5, 2]), "por qué")
        self.assertEqual(vocab.decode([6, 4, 5, 7, 2]), "¿por qué?")
        self.assertEqual(vocab.decode([6, 4, 5, 2]), "¿por qué")
