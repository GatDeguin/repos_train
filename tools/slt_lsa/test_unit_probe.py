import unittest

import numpy as np

from .unit_probe import describe


class ProbeTests(unittest.TestCase):
    def test_times_and_controls(self):
        times = 0.125 + np.arange(33) / 16
        s = np.zeros((9, 3))
        s[5, 0] = 3
        s[8, 1] = 4
        result = describe(
            "agua y tierra tierra",
            ["agua", "tierra", "aire"],
            s,
            times,
            ["agua tierra", "agua tierra", "tierra", "agua"],
        )
        a, b = result["words"]
        self.assertFalse(result["validated"])
        self.assertEqual(a["pose_span_seconds"], [times[16], times[27]])
        self.assertEqual(a["proposed_interval"], 2)
        self.assertTrue(a["only_proposed"])
        self.assertEqual(b["count"], 2)
        self.assertEqual(b["pose_span_seconds"][-1], times[-1])
        self.assertEqual(len(result["interventions"]), 4)

    def test_invalid(self):
        for ts in [np.arange(3), np.ones(15), np.full(14, np.nan)]:
            with self.assertRaises(ValueError):
                describe("sol", ["sol"], np.ones((4, 1)), ts)
        with self.assertRaises(ValueError):
            describe("sol", ["sol"], np.ones((4, 1)), np.arange(13), ["sol"] * 4)

    def test_does_not_invent_words(self):
        self.assertEqual(
            describe("agua", ["sol"], np.zeros((2, 1)), np.arange(7))["words"], []
        )


class AuditTests(unittest.TestCase):
    def test_ablated_predictions_keep_the_same_pairs(self):
        from .unit_ablation import contrast

        rows = [
            {"episode": "a", "reference": "el " + w, "hypothesis": w}
            for w in ["sol", "mar"]
        ]
        m = contrast(rows, {"el"})
        self.assertEqual((m["f1"], m["exchanged"], m["clips_with_hits"]), (1, 0, 2))
        self.assertEqual(m["pairs"]["wins"], 1)
        rows[0]["hypothesis"], rows[1]["hypothesis"] = "mar", "sol"
        m = contrast(rows, {"el"})
        self.assertEqual((m["f1"], m["exchanged"], m["clips_with_hits"]), (0, 1, 0))
        self.assertEqual(m["pairs"]["losses"], 1)
        rows[1]["episode"] = "b"
        for invalid in [rows, rows[:1], []]:
            with self.assertRaises(ValueError):
                contrast(invalid, {"el"})

    def test_text_assignment(self):
        from .unit_audit import semantic

        refs = np.eye(4)
        eps = ["one", "one", "two", "two"]
        for hyp, count in [(refs, 2), (refs[[1, 0, 3, 2]], 0)]:
            self.assertEqual(semantic(refs, hyp, eps)["paired"]["wins"], count)
        self.assertEqual(semantic(refs, np.zeros_like(refs), eps)["paired"]["ties"], 2)
        with self.assertRaises(ValueError):
            semantic(refs, refs, ["one", "two", "one", "two"])

    def test_duration_alone(self):
        from .unit_audit import duration_scores

        train = [
            {"text": t, "n_frames": n, "fps": 25}
            for t, n in [("agua", 25), ("aire", 200)]
        ]
        panel = [{"n_frames": n, "fps": 25} for n in [27, 175, 27]]
        z = duration_scores(train, panel, ["agua", "aire"])
        self.assertTrue(z[0, 0] > z[0, 1] and z[1, 0] < z[1, 1])
        np.testing.assert_array_equal(z[0], z[2])
