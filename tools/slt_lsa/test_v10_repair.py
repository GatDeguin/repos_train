"""Synthetic checks of calibration, contrastive conditioning, and DEV selection."""

import tempfile
import unittest
from pathlib import Path

import torch

from .v10_repair import (
    GRID,
    TEXT,
    Repair,
    calibrate,
    create,
    decide,
    generate,
    measure,
    ranking,
    register,
    verify_plan,
)
from .v10_spanish import RESERVED, Decoder, Spanish


def fixture():
    trial = []
    for i, config in enumerate(GRID):
        modes = {}
        for name in ("real", "swap", "blank", "static"):
            modes[name] = {
                "content": 0.05 if name == "real" else 0.01,
                "wer": 1.0,
                "fp": {"neg": 1, "question": 2, "complete_question": 1},
                "coverage": 10,
            }
        trial.append({"id": i, "config": config, "results": modes})
    return trial


class RepairTests(unittest.TestCase):
    def setUp(self):
        lm = Spanish.__new__(Spanish)
        lm.device = "cpu"
        lm.vocab = RESERVED + ["agua", "casa", "no", "¿", "?"]
        lm.concepts = ["@neg", "@q", "agua", "casa"]
        lm.config = {"weights": TEXT}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(61101)
            lm.net = Decoder(lm.vocab, lm.concepts, torch.full((4,), -2.0)).eval()
            self.z = torch.randn(4, 4)
            self.b = torch.randn(4, 4)
        self.lm = lm

    def test_prefix_conditioned_null(self):
        z, b = self.z, self.b
        self.assertEqual(self.lm.generate(z), generate(self.lm, z, b, GRID[0]))
        self.assertEqual(self.lm.generate(z), generate(self.lm, z, z, GRID[2]))
        r = generate(self.lm, z, b, GRID[7])
        self.assertEqual(r[::-1], generate(self.lm, z.flip(0), b.flip(0), GRID[7]))
        self.assertEqual(
            r,
            [
                generate(self.lm, a[None], n[None], GRID[7])[0]
                for a, n in zip(z, b, strict=True)
            ],
        )

    def test_calibration_and_invalid_shapes(self):
        p = self.lm.net.prior
        q = calibrate(self.z, self.b, p, {"gain": 2.0, "caution": 1.0})
        torch.testing.assert_close(
            q, p + 2 * (self.z - self.b) - torch.tensor([1.0, 1.0, 0.0, 0.0])
        )
        original = self.z.clone()
        calibrate(self.z, self.b, p, GRID[4])
        torch.testing.assert_close(self.z, original)
        for wrong in (self.b[0], self.b[:1], self.b.new_full((4, 4), torch.nan)):
            with self.assertRaises(ValueError):
                generate(self.lm, self.z, wrong, GRID[7])

    def test_rejection_and_tie_break(self):
        trials = fixture()
        self.assertFalse(decide(trials)["accepted_dev"])
        trials[3]["results"]["real"]["content"] = 0.08
        trials[4]["results"]["real"]["content"] = 0.08
        d = decide(trials)
        self.assertEqual(d["id"], 3)
        self.assertTrue(d["accepted_dev"])
        self.assertEqual(d["passing"], 2)
        r = trials[3]["results"]
        base = trials[0]["results"]["real"]
        for field, delta in (("wer", 0.1), ("coverage", -1)):
            r["real"][field] += delta
            self.assertFalse(ranking(r, base, 3)[0])
            r["real"][field] -= delta
        r["real"]["fp"]["neg"] += 1
        self.assertFalse(ranking(r, base, 3)[0])
        r["real"]["fp"]["neg"] -= 1
        for mode in ("static", "swap"):
            r[mode]["content"] = 0.08
            self.assertFalse(ranking(r, base, 3)[0])
            r[mode]["content"] = 0.01
        with self.assertRaises(ValueError):
            decide(trials[:-1])

    def test_no_hidden_abstention(self):
        result = measure(
            ["agua", "¿casa?"],
            [
                {"text": "no ¿agua?", "terminated": True},
                {"text": "", "terminated": True},
            ],
        )
        self.assertEqual(
            result["fp"], {"neg": 1, "question": 1, "complete_question": 1}
        )
        self.assertEqual(result["positive"]["question"], 1)
        self.assertEqual(result["coverage"], 1)

    def test_frozen_plan_and_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            register(root)
            with self.assertRaises(FileExistsError):
                register(root)
            trials = fixture()
            d = decide(trials)
            record = {"plan": verify_plan(root), "trials": trials, "decision": d}
            path = root / "selection.json"
            create(path, record)
            frozen = Repair(root, self.lm)
            self.assertEqual(frozen.decision, d)
            self.assertEqual(
                frozen.generate(self.z, self.b),
                generate(self.lm, self.z, self.b, frozen.config),
            )
            record["decision"]["accepted_dev"] = True
            path.unlink()
            create(path, record)
            with self.assertRaises(ValueError):
                Repair(root, self.lm)


if __name__ == "__main__":
    unittest.main()
