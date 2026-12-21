"""Synthetic V12-A API checks. No media, catalog or archived outputs required."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

from .transfer import digest
from .v11_vision import SIZE
from .v12 import TRAINING, Predictor, diagnostic, main
from .v12_joint import DIRECT
from .v12_train import CAPTURE, contract


def fake_checkpoint(root):
    lex = [
        ["agua", "object", 1, ["tomar"]],
        ["no", "neg", 1, ["tomar"]],
        ["tomar", "verb", 1, [""]],
    ]
    pairs = [["agua", "object", "tomar"], ["no", "neg", "tomar"]]
    (root / "table.json").write_text(
        json.dumps({"lex": lex, "pairs": pairs}), encoding="utf8"
    )
    values = np.array([0.1, 0.5, 0.25, np.log(3.0), 0.1, 0.9])
    state = {}
    for prefix, dim in (("", SIZE["real"]), ("availability_", SIZE["availability"])):
        state[prefix + "mean"] = np.zeros(dim)
        state[prefix + "scale"] = np.ones(dim)
        state[prefix + "prior"] = values.copy()
        state[prefix + "weight"] = np.zeros((dim, len(values)))
    state["perm"] = state["weight"].copy()
    save_file(state, str(root / "ridge.safetensors"))
    return {
        "version": 12,
        "release": False,
        "table": digest(root / "table.json"),
        "weights": digest(root / "ridge.safetensors"),
        "training": TRAINING,
        "protocol": contract("main"),
        "capture": CAPTURE,
    }


def sample():
    return {
        "mask": np.ones((16, 101), dtype=bool),
        "pos": np.zeros((16, 101, 2)),
        "motion": np.zeros((16, 101, 2)),
        "times": np.arange(16) / 16,
        "rgb": np.zeros((4, 3, 384)),
    }


class TestPredictor(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.card = fake_checkpoint(self.root)
        self.write(self.card)
        self.net = Predictor(self.root)

    def write(self, card):
        (self.root / "model.json").write_text(json.dumps(card), encoding="utf8")

    def test_archived_modes_budget_and_no_text(self):
        x = np.zeros((12, 505), dtype=np.float16)
        y = np.zeros((25, 1276), dtype=np.float16)
        y[:, 404:505] = 1
        y[:, 505:] = np.nan
        modes, budget = self.net.predict([x, y])
        self.assertEqual(set(modes), set(DIRECT))
        self.assertEqual(budget.tolist(), [2, 2])
        self.assertTrue(all(len(seq) == 2 for group in modes.values() for seq in group))
        self.assertEqual(
            modes["real"][1], [["no", "neg", "tomar"], ["tomar", "verb", ""]]
        )
        self.assertEqual(
            self.net.infer(y),
            {"events": modes["real"][1], "release": False, "text": None},
        )
        self.assertEqual(
            self.net.predict([y, x])[0], {k: v[::-1] for k, v in modes.items()}
        )

    def test_empty_batch_and_reject_bad_clip(self):
        m, n = self.net.predict([])
        self.assertEqual(n.size, 0)
        self.assertEqual(m, {k: [] for k in DIRECT})
        for v in (np.empty((0, 505)), np.zeros((3, 504)), np.full((2, 505), 2)):
            with self.assertRaises(ValueError):
                self.net.infer(v)

    def test_reject_replaced_model(self):
        for field in (
            "protocol",
            "capture",
            "training",
            "weights",
            "table",
            "release",
            "version",
        ):
            self.write({**self.card, field: True})
            with self.assertRaises(ValueError):
                Predictor(self.root)

    def test_reject_bad_scale_even_after_redigest(self):
        path = self.root / "ridge.safetensors"
        state = {
            **self.net.base,
            **{"availability_" + k: v for k, v in self.net.avail.items()},
        }
        state["scale"][0] = 0
        save_file(state, str(path))
        self.write({**self.card, "weights": digest(path)})
        with self.assertRaises(ValueError):
            Predictor(self.root)

    def test_missing_or_gapped_tracking_is_silent(self):
        for mode in ("hands", "time", "short"):
            d = sample()
            if mode == "hands":
                d["mask"][:, 17:59] = False
            if mode == "time":
                d["times"] *= 5
            if mode == "short":
                d = {k: v[:1] for k, v in d.items()}
            with patch.object(
                self.net, "infer", side_effect=AssertionError("must abstain")
            ):
                r = diagnostic(self.net, d)
            self.assertEqual(r["events"], [])
            self.assertIsNone(r["text"])
            self.assertFalse(r["release"])
            self.assertEqual(r["status"], "abstencion")

    def test_simulated_camera_cli(self):
        out = io.StringIO()
        with (
            patch(
                "sys.argv", ["v12", str(self.root), "--camera", "0", "--experimental"]
            ),
            patch(f"{__package__}.camera.capture", return_value=[["window"]]) as read,
            patch(f"{__package__}.camera.sequence", return_value=sample()),
            contextlib.redirect_stdout(out),
        ):
            main()
        read.assert_called_once_with(0, 12, 2)
        r = json.loads(out.getvalue())
        self.assertTrue(r["events"])
        self.assertFalse(r["release"])
        self.assertIsNone(r["text"])
        self.assertEqual(r["status"], "experimental")
        self.assertEqual(r["hands"], 1)

    def test_explicit_experiment_and_finite_camera(self):
        for args in (
            ["--video", "clip.mp4"],
            ["--camera", "0", "--experimental", "--whole"],
        ):
            with (
                patch("sys.argv", ["v12", str(self.root), *args]),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as err,
            ):
                main()
            self.assertEqual(err.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
