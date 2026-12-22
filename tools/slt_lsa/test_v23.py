"""Regression checks for timing, discharge of controls and group isolation."""

import unittest

import numpy as np
import torch

from . import v23_motion as m
from .test_v14 import clip
from .v21_data import separated
from .v23 import control_fit, control_predict
from .v23_score import check_location, iou
from .v23_sensitivity import partial, perturbations
from .v23_transfer import versions


class MotionTest(unittest.TestCase):
    def test_blank(self):
        x = np.zeros((29, 505), "f2")
        for z in m.cues(x).values():
            self.assertTrue(np.isfinite(z).all())
        with self.assertRaises(ValueError):
            m.sample(x[:10])

    def test_no_derivatives(self):
        x = clip()[:, :505]
        before = m.cues(x)
        x[:, 202:404] = 99.0
        for k, z in m.cues(x).items():
            np.testing.assert_array_equal(z, before[k])

    def test_direction_only(self):
        x = clip()[:, :505]
        y = m.intervene(x, [8, 24])
        self.assertEqual(sorted(a.tobytes() for a in x), sorted(a.tobytes() for a in y))
        np.testing.assert_array_equal(m.intervene(y, [8, 24]), x)
        np.testing.assert_allclose(
            m.cues(x)["posture"], m.cues(y)["posture"], atol=1.0e-6
        )
        self.assertFalse(np.allclose(m.cues(x)["v23"], m.cues(y)["v23"]))

    def test_matched(self):
        for n in [22, 27, 48, 63, 87, 186]:
            x = clip(n)[:, :505]
            local = np.zeros((25, 3))
            local[12, 0] = 1
            a, b, e = m.locate(x, local, 0)
            self.assertEqual(iou(a, b), 0.0)
            self.assertEqual(a[1] - a[0], b[1] - b[0])
            self.assertTrue(np.isfinite(e).all())

    def test_frozen_clock(self):
        x = clip()[:, :505]
        row = {
            "start": 4,
            "end": 52,
            "archive": {"window": [34, 46], "control": [0, 12]},
            "native": {"window": [3, 15]},
        }
        results = versions(x, row)
        np.testing.assert_array_equal(results["selected"], m.intervene(x, [38, 50]))
        np.testing.assert_array_equal(results["matched"], m.intervene(x, [4, 16]))
        for y in results.values():
            np.testing.assert_array_equal(x[:4], y[:4])
            np.testing.assert_array_equal(x[52:], y[52:])
        row["archive"]["window"] = [1, 49]
        with self.assertRaises(ValueError):
            versions(x, row)

    def test_parts(self):
        x = clip(63)[:, :505]
        y = partial(x, [41, 57], "hands")
        np.testing.assert_array_equal(y[:, :34], x[:, :34])
        np.testing.assert_array_equal(y[:, 118:404], x[:, 118:404])
        self.assertEqual(
            len(
                [
                    k
                    for k in perturbations(x, [41, 57], [0, 16])
                    if k.startswith("other_")
                ]
            ),
            26,
        )

    def test_fits(self):
        x = [np.eye(3, dtype="f")[[k]] for k in range(3)]
        model = control_fit(x, [0, 1, 2])
        self.assertEqual([control_predict(model, t) for t in x], [0, 1, 2])
        torch.set_num_threads(1)
        self.assertEqual(m.fit(x, [0, 1, 2], 2301)[1], m.fit(x, [0, 1, 2], 2301)[1])

    def test_no_confirm_with_transition(self):
        def val(score):
            return {"logits": [[score, 0, 0]] * 2}

        row = {
            "window": [3, 7],
            "locations": [[3, 7]] * 2,
            "real": val(3),
            "selected": val(-2),
            "matched": val(2),
            "selected_bridge": val(-1),
            "matched_bridge": val(3),
        }
        d = {"archive": row, "native": row, "alert": True}
        self.assertTrue(check_location(d, 0)["passes_numerical"])
        self.assertFalse(check_location(d, 0)["admissible"])
        d["alert"] = False
        row["real"]["logits"][1] = [-1, 0, 0]
        self.assertFalse(check_location(d, 0)["admissible"])

    def test_group(self):
        a = {"key": 1, "episode": "a", "video": "b", "pose": "p", "group": 0}
        b = {"key": 2, "episode": "c", "video": "d", "pose": "q", "group": 0}
        with self.assertRaises(ValueError):
            separated([a], [b])


class DecisionTest(unittest.TestCase):
    def test_fail_closed(self):
        from .v23_guard import decide

        checks = dict.fromkeys(
            [
                "pair",
                "intent",
                "local",
                "object",
                "transfer",
                "beats_controls",
                "replication",
            ],
            True,
        )
        self.assertEqual(decide(checks), "independent_review")
        for name in checks:
            self.assertNotEqual(decide({**checks, name: False}), "independent_review")
        self.assertEqual(
            decide({**checks, "pair": False, "intent": False}),
            "collect_continuous_pairs",
        )
        self.assertEqual(
            decide({**checks, "transfer": None}), "repair_spanish_transfer"
        )
        with self.assertRaises(KeyError):
            decide({})
