"""Small deterministic checks of the preregistered contrasts and fail-closed CLI."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from .test_v14 import clip
from .v17_features import track
from .v18 import inspect, run
from .v18_infer import attenuate, probe, propose
from .v18_motion import LABELS, evidence, positive_weights, select
from .v18_score import fixed, inside, one, stats
from .v18_train import pairs, posture, specificity
from .v18_transfer import amounts, cross_axis, panel


def sample():
    rows = [
        {
            "key": k,
            "group": 7,
            "fold": 3,
            "episode": "a",
            "samples": 48,
            "y": [int(k == "a"), 0],
        }
        for k in ("a", "b")
    ]
    plan = [
        {"key": "a", "target": [0, 32], "placebo": {"key": "b", "target": [24, 48]}}
    ]
    return rows, plan


class FakeDetector:
    def score(self, items, folds, mode):
        n = sum(map(len, items))
        z = np.zeros((2, n, 2))
        z[1, len(items[0]) - 1, 0] = 3.0
        h = np.zeros((2, len(items), 2))
        h[0, 0, 0] = 1.0
        h[1, 0, 0] = 2.0
        return z, z.mean(0), h, h.mean(0)


class Training(unittest.TestCase):
    def test_posture(self):
        a = torch.randn(4, 432)
        y = posture(a)
        self.assertTrue(torch.equal(y[:, :72], a[:, :72]))
        self.assertTrue((y[:, 72:] == 0).all() and a[:, 72:].abs().sum() > 0)
        with self.assertRaises(ValueError):
            posture(a[:, :300])

    def test_top_absolute(self):
        x = torch.tensor([1.0, 4.0, -3.0, 2.0, -5.0], requires_grad=True)
        w = torch.tensor([[1.0, 0, 0, 0, 0]])
        v = specificity(x, w, torch.arange(1, 5), torch.tensor([4]))
        self.assertAlmostEqual(v.item(), np.logaddexp(0, 5) + 4.5, places=5)
        v.backward()
        self.assertLess(x.grad[0], 0)
        self.assertLess(x.grad[4], 0)
        self.assertEqual(x.grad[1], 0)

    def test_weak_target_averaged(self):
        ix, w, b, l, swaps = pairs(*sample(), "v18")
        self.assertEqual(ix.tolist(), [0, 1, 4, 5, 6, 7])
        self.assertEqual(w.tolist(), [[0.5, 0.5, 0.0, 0.0, 0.0, 0.0]])
        self.assertEqual(ix[b].tolist(), [4, 5, 6, 7])
        self.assertEqual(l.tolist(), [4])
        self.assertEqual(swaps, 0)

    def test_no_unmatched(self):
        rows, p = sample()
        with self.assertRaises(ValueError):
            pairs(rows[:1], p, "v18")

    def test_excludes_crossing(self):
        for field in ("episode", "fold", "group", "y"):
            rows, p = sample()
            rows[1][field] = [1, 1] if field == "y" else -1
            with self.assertRaises(ValueError):
                pairs(rows, p, "v18")

    def test_sham_same_draw(self):
        self.assertEqual(
            pairs(*sample(), "sham")[0].tolist(), pairs(*sample(), "sham")[0].tolist()
        )


class Inference(unittest.TestCase):
    def test_taper(self):
        a = track(clip())
        a[14, 2] = np.nan
        b = attenuate(a, 8)
        np.testing.assert_array_equal(a[:9], b[:9])
        np.testing.assert_array_equal(a[31:], b[31:])
        np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
        self.assertGreater(np.nansum(abs(a - b)), 0.0)

    def test_reverse(self):
        a = track(clip(64))
        m = FakeDetector()
        d = propose(m, a, [1], ("v18",))
        row = probe(m, a, [1], d)["v18"]
        self.assertEqual(row["start"], 0)
        self.assertEqual(row["reverse_seeds"]["start"], 40)
        self.assertEqual(row["effect"]["all"], [2, 2])
        self.assertEqual(row["reverse_seeds"]["soft"], [1, 1])

    def test_missing_control(self):
        a = track(clip(40))
        m = FakeDetector()
        d = probe(m, a, [2], propose(m, a, [2]))
        self.assertIsNone(d["v18"]["control"])
        self.assertEqual(d["v18"]["effect"], {})

    def test_no_release(self):
        result = inspect(FakeDetector(), clip(64), [0], True)
        self.assertFalse(result["release"])
        self.assertIsNone(result["text"])
        self.assertFalse(result["selective_movement_verified"])
        self.assertEqual(len(result["replicas"]), 2)

    def test_static(self):
        self.assertEqual(
            inspect(None, np.zeros((60, 505)), [1])["status"], "abstencion"
        )

    def test_registry(self):
        with patch("slt_lsa.v18.lookup", return_value=None):
            self.assertEqual(
                run(Path("."), pose=Path("unknown.npz"))["status"], "abstencion"
            )
        with self.assertRaises(ValueError):
            run(Path("."), pose=Path("unknown.npz"), native=True)

    def test_matched_direction(self):
        r = {"key": "a", "target": [0, 24], "control": [24, 48], "target_span": [0, 24]}
        p = {
            "start": 0,
            "control": 24,
            "base": 1,
            "ensemble": [4.0, 2.0],
            "shuffle": [2.0, 3.0],
            "effect": {"face": [2, 1], "hands": [1, 1], "all": [1.5, 0.4]},
            "soft": [0.3, 0.1],
        }
        out = one(
            {"a": {"starts": [0, 24], "archive": {"v18": p}}},
            r,
            "archive",
            "v18",
            False,
        )
        self.assertEqual(out["located_switch"], 1)
        self.assertAlmostEqual(out["all"], 1.1)
        self.assertEqual(out["shuffle"], -1)

    def test_clock(self):
        self.assertTrue(inside(0, [12, 24]))
        self.assertFalse(inside(0, [0, 12]))
        self.assertEqual(
            fixed([0, 8, 24], [1, 3, 8], {"target": [0, 32], "control": [24, 48]}), -6
        )

    def test_cluster(self):
        s = stats([1, 1, -1], [2, 2, 3])
        self.assertEqual(s["mean"], 1 / 3)
        self.assertEqual(s["group_mean"], 0.0)
        self.assertEqual(s["ci"], [-1.0, 1.0])
        self.assertIsNone(stats([1], [2])["ci"])
        with self.assertRaises(ValueError):
            stats([np.nan], [2])


class Motion(unittest.TestCase):
    def test_side_max(self):
        x = np.zeros((1, 432))
        x[0, 288 + 14] = 2
        x[0, 288 + 43] = 3
        x[0, 288 + 4] = 5
        a = select(x, "reversal")
        self.assertEqual(a[0, 8], 3)
        self.assertEqual(a[0, 1], 5)
        self.assertEqual(select(x, "speed").sum(), 0)

    def test_equal_groups(self):
        x = positive_weights({2: [[1, 0]] * 8, 3: [[0, 1]]})
        np.testing.assert_array_equal(x, [0.5, 0.5])
        np.testing.assert_array_equal(positive_weights({1: [[-2, 0]]}), [0, 0])

    def test_one_channel(self):
        c = {"weights": [1] + [0] * 15, "center": np.zeros(16), "scale": np.ones(16)}
        d = evidence(np.ones((3, 432)), [c], "reversal")
        self.assertEqual(d["without"], [0] * 3)
        self.assertEqual(d["individual"], d["total"])
        self.assertEqual(len(d["contributions"][0]), len(LABELS))

    def test_order_absent(self):
        a = track(clip())
        np.testing.assert_array_equal(
            amounts(np.repeat(a[:1], len(a), 0)), np.zeros((2, 3))
        )

    def test_disjoint(self):
        r, q = sample()
        d = {"clips": r, "pairs": {"neg": [[0, 1]], "question": []}}
        self.assertEqual(panel(d, q)["neg"], [])
        self.assertEqual(len(panel(d, [])["neg"]), 1)
        r[0]["y"][1] = -1
        self.assertEqual(panel(d, [])["neg"], [])

    def test_same_groups(self):
        a = ([0, 1, 0], [1, 2, 3])
        self.assertEqual(cross_axis(a, a)["ci"], [0, 0])
