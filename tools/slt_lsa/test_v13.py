"""Regression checks for the weak operator experiment."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from .v13 import Predictor, halves
from .v13_data import matches, question
from .v13_extract import DEPTH, blocks, hide
from .v13_infer import windows
from .v13_model import Detector, calibrate, objective, permute, predict
from .v13_score import CONTROLS, binary, both, checks, win
from .v13_train import split


class V13Test(unittest.TestCase):
    def test_uncertain_questions(self):
        for t in (
            "¿todavía",
            "mañana?",
            "quiero saber dónde queda",
            "¿por qué? ?",
            "¿¿otra vez??",
        ):
            self.assertEqual(question(t), -1)
        self.assertEqual(question("¿Viene? ¿Y si viene?"), 1)
        self.assertEqual(question("Dice que viene."), 0)

    def test_disjoint_within_episode(self):
        rows = [
            {"n_frames": n, "fps": 20, "start": t, "end": t + 2}
            for t, n in [
                (0, 40),
                (0, 40),
                (2, 44),
                (6, 41),
                (12, 44),
                (20, 80),
                (30, 40),
            ]
        ]
        labels = [[1, 0], [0, 0], [0, 0], [0, 0], [1, 0], [0, 0], [1, -1]]
        self.assertEqual(
            matches(list("abcdefg"), list("aaaaaba"), labels, [True] * 7, rows, 0),
            [[4, 2], [0, 3]],
        )
        self.assertEqual(
            matches(list("abcdefg"), list("aaaaaba"), labels, [False] * 7, rows, 0), []
        )

    def test_split_group_leak(self):
        data = {"fold": [0, 1, 2, 3, 4], "groups": [0, 1, 2, 3, 4]}
        t, c, v = split(data, 4)
        self.assertEqual([t.tolist(), c.tolist(), v.tolist()], [[1, 2, 3], [0], [4]])
        data["groups"][2] = 4
        with self.assertRaises(ValueError):
            split(data, 4)

    def test_no_signal_or_padding_leak(self):
        torch.manual_seed(98)
        net = Detector().eval()
        x = torch.zeros(4, 12, DEPTH)
        n = torch.tensor([1, 4, 7, 12])
        x[0, 1:] = 123
        x[1, 4:] = -999
        x[3] = 1
        z, _ = predict(net, x, n, np.arange(4))
        np.testing.assert_allclose(z[:3], np.repeat(z[:1], 3, axis=0), atol=1e-6)
        rev, _ = predict(net, x, n, np.arange(4)[::-1].copy(), step=1)
        np.testing.assert_allclose(z, rev[::-1], atol=1e-6)
        with self.assertRaises(ValueError):
            predict(net.train(), x, n, [0])

    def test_unknown_label_has_zero_gradient(self):
        z = torch.tensor([[0.0, -30.0], [1.0, 2.0]], requires_grad=True)
        err = objective(
            z,
            torch.tensor([[1.0, -1.0], [0.0, 1.0]]),
            torch.tensor([0, 0]),
            torch.ones(2),
        )
        err.backward()
        self.assertEqual(z.grad[0, 1].item(), 0)
        self.assertLess(z.grad[0, 0].item(), 0)

    def test_no_cross_episode_permutation(self):
        y = np.arange(18).reshape((9, 2))
        g = np.repeat([0, 1, 2], 3)
        r = permute(y, g, 1301)
        for j in (0, 1, 2):
            self.assertCountEqual(map(tuple, y[g == j]), map(tuple, r[g == j]))

    def test_calibration_only_negatives(self):
        t = calibrate(
            np.array([[1.0, 1.0], [2.0, 2.0], [100.0, 90.0]]),
            np.array([[0, 0], [0, 0], [1, -1]]),
        )
        np.testing.assert_allclose(t, [1.75, 1.89])

    def test_regions_and_partial_block(self):
        x = np.zeros((9, 505), dtype=np.float32)
        self.assertEqual(blocks(x).shape, (2, DEPTH))
        z = np.ones((2, DEPTH))
        a = hide(z, "no_face")
        self.assertTrue(np.all(a[:, 24:60] == 0))
        self.assertTrue(np.all(a[:, 140:176] == 0))
        self.assertTrue(np.all(a[:, 108:116] == 1))
        self.assertTrue(np.all(z == 1))

    def test_peak_and_control_disjoint(self):
        x = np.zeros((8, DEPTH))
        c = np.zeros((8, 2))
        c[1, 0] = 13
        pair = windows(x, 63, c, 0)
        self.assertEqual(pair[:2], [1, 4])
        self.assertIsNone(windows(x, 47, c, 0))
        x[3:, 108:116] = 1.0
        self.assertIsNone(windows(x, 64, c, 0))

    def test_decisions_are_not_ranking(self):
        p = np.array([[0, 1], [2, 3], [4, 5]])
        z = np.array([0.4, 0.2, -0.5, -0.7, 0.0, 0.0])
        self.assertEqual(win(z, p).tolist(), [1.0, 1.0, 0.5])
        self.assertEqual(both(z > 0, p)["both"], 0)
        m = binary(np.array([1, 0, -1]), np.array([1, 1, 1]))
        self.assertEqual([m["n"], m["unknown"], m["fp"]], [2, 1, 1])

    def test_blank_and_permutation_block_gate(self):
        r = {k: {"rate": 0.5} for k in CONTROLS}
        r.update({k: {"rate": 0.75} for k in ("real", "seed1301", "seed1302")})
        r["blank"] = {"rate": 0.51}
        r["permuted"]["rate"] = 0.71
        unc = {k: {"interval": [0.01, 0.4]} for k in CONTROLS}
        unc["real"] = {"min_leave_one": 0.65}
        gate = checks(
            r, {"real": {"ba": 0.85, "fp": 4}, "v11": {"ba": 0.73, "fp": 4}}, unc
        )
        self.assertFalse(gate["blank"])
        self.assertFalse(gate["margin"])

    def test_full_height_sides(self):
        frame = np.arange(9 * 11).reshape(9, 11)
        a, b = halves(frame)
        self.assertEqual(a.shape, (9, 5))
        np.testing.assert_array_equal(np.concatenate((a, b), axis=1), frame)

    def test_camera_screen(self):
        x = np.zeros((18, 505))
        t = np.arange(18) / 16
        p = SimpleNamespace(cut=np.array([0.0, 0.0]))
        pred = Predictor.infer(p, x, t)
        self.assertEqual(pred["status"], "abstencion")
        self.assertIsNone(pred["text"])
        self.assertFalse(pred["release"])
        x[:, 404:505] = 1
        p.raw = lambda _: (np.array([[1.0, 0.0]]), [np.ones((3, 2))])
        out = Predictor.infer(p, x, t)
        self.assertIsNone(out["text"])
        self.assertFalse(out["operators"]["question"]["marked"])
        with self.assertRaises(ValueError):
            Predictor.infer(p, x, t[::-1])
