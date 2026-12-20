"""Run with python -m unittest slt_lsa.test_pipeline from tools/."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from .corpus import catalog
from .encode import pack, transform
from .evaluate import acts, audit, edit, effect, score
from .model import SLT, WIDTH, Predictor, compact
from .train import train
from .visual import geometry, indices


class Pipeline(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.xyz = np.ones((9, 75, 2), "f") * 0.5
        self.xyz[:, 11, 0] = 0.35
        self.xyz[:, 12, 0] = 0.65
        self.xyz[:, 33, 0] = np.linspace(0.2, 0.8, 9)
        self.raw = dict(
            fps=30.0,
            xy=self.xyz,
            mask=np.ones((9, 75), bool),
            face_xy=np.zeros((9, 468, 2), "f"),
            face_mask=np.zeros((9, 468), bool),
            source_dimensions=np.array([1920, 1080], "f"),
        )
        self.d = geometry(self.raw, np.arange(9))
        self.d["rgb"] = np.zeros((3, 3, 384), "f")

    def test_clock(self):
        self.assertTrue((indices(31, 30) == np.floor(np.arange(17) * 30 / 16)).all())
        with self.assertRaises(ValueError):
            indices(3, 0)

    def test_masked_motion(self):
        self.raw["mask"][4, 33] = False
        d = geometry(self.raw, np.arange(9))
        self.assertEqual(np.count_nonzero(d["motion"][4:6, 17]), 0)
        self.assertTrue(np.all(d["pos"][4, 17:38] == 0))

    def test_perturbation(self):
        fixed = transform(self.d, "static")
        self.assertEqual(np.count_nonzero(fixed["motion"]), 0)
        self.assertTrue(
            np.array_equal(
                self.d["pos"], transform(transform(self.d, "reverse"), "reverse")["pos"]
            )
        )
        self.assertGreater(np.count_nonzero(self.d["motion"]), 0)

    def test_blank(self):
        x = pack(self.d, None, "blank")
        self.assertEqual(x.shape, (9, WIDTH))
        self.assertTrue((x == 0).all())

    def test_motion_invariant_to_xy_offset(self):
        self.raw["xy"] += 0.05
        x = geometry(self.raw, np.arange(9))
        np.testing.assert_allclose(x["motion"], self.d["motion"], atol=2e-6)

    def test_no_future_in_geometry(self):
        self.raw["xy"][7:] = 0
        x = geometry(self.raw, np.arange(9))
        np.testing.assert_array_equal(x["motion"][:7], self.d["motion"][:7])

    def test_mask_baseline_invariant(self):
        model = SLT(16, 6, "mask").eval()
        x = torch.randn(2, 12, WIDTH)
        mask = torch.zeros(2, 12, dtype=torch.bool)
        y = model.encode(x, mask)[0]
        x[:, :, :404] = 0
        x[:, :, 508:] = 0
        torch.testing.assert_close(model.encode(x, mask)[0], y)

    def test_transfer_changes_memory(self):
        model = SLT(16, 6).eval()
        x = torch.randn(2, 12, WIDTH)
        x[:, :, 505:508] = 1
        mask = torch.zeros(2, 12, dtype=torch.bool)
        y = model.encode(x, mask)[0]
        x[:, :, 508:] = 0
        self.assertGreater((model.encode(x, mask)[0] - y).abs().mean().item(), 0.01)

    def test_causal_decoder(self):
        model = SLT(16, 6).eval()
        x = torch.randn(2, 12, WIDTH)
        mask = torch.zeros(2, 12, dtype=torch.bool)
        ids = torch.ones(2, 5, dtype=torch.long)
        before = model(x, mask, ids)[0]
        ids[:, 3:] = 4
        torch.testing.assert_close(before[:, :3], model(x, mask, ids)[0][:, :3])

    def test_input_sanity(self):
        with self.assertRaises(ValueError):
            compact(np.empty((0, WIDTH)))
        with self.assertRaises(ValueError):
            compact(np.full((12, WIDTH), np.nan))

    def test_text(self):
        self.assertEqual(edit(["a"], ["a", "b"]), 1)
        self.assertTrue(effect("¡Hola!", "hola")["exact"])
        self.assertFalse(effect("no recibió", "recibió")["exact"])
        self.assertEqual(acts("Gracias. Chau."), {"gracias", "chau"})

    def test_leakage(self):
        with self.assertRaises(ValueError):
            audit([dict(id="a", split="train")], Path("."), [], "dev")

    def test_paired_episodes(self):
        source = {
            str(i): dict(
                video_ref="same" if i < 2 else "else", text=t, n_frames=30, fps=30
            )
            for i, t in enumerate(["gracias a todos", "¡chau!", "gracias"])
        }
        obs = [
            dict(key=str(i), mode="real", hypothesis=t, ending=True)
            for i, t in enumerate(["gracias", "chau", "gracias"])
        ]
        d, _ = score(obs, source)
        self.assertEqual(d["real"]["pair_count"], 1)
        self.assertEqual(d["real"]["pairs_correct"], 1)
        self.assertEqual(d["real"]["pairs_exact"], 0)

    def test_fake_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "bad.csv"
            p.write_text("invalid")
            with self.assertRaises(ValueError):
                catalog(p)

    def test_matched_streams(self):
        from .contrast import fixed, mix

        host = fixed(self.d)
        donor = fixed(transform(self.d, "blank"))
        self.assertEqual(len(host["rgb"]), 16)
        self.assertEqual(len(host["pos"]), 64)
        mixed = mix(host, donor)
        np.testing.assert_array_equal(mixed["mask"][:, :9], host["mask"][:, :9])
        np.testing.assert_array_equal(mixed["mask"][:, 17:59], donor["mask"][:, 17:59])
        self.assertTrue(host["mask"][:, 17:59].all())
        np.testing.assert_array_equal(mixed["body"][:, 6:], donor["body"][:, 6:])

    def test_probe_features(self):
        from .probe import design

        x = pack(self.d, None)
        z = x.copy()
        z[:, :404] += 2
        np.testing.assert_array_equal(design(x, "support"), design(z, "support"))
        self.assertFalse(np.array_equal(design(x, "geometry"), design(z, "geometry")))

    def test_padding_invariance(self):
        for arm in ["mask", "fusion", "pose"]:
            net = SLT(16, 6, arm).eval()
            x = torch.randn(1, 14, WIDTH)
            single = net.encode(x[:, :7], torch.zeros(1, 7, dtype=torch.bool))[0]
            batched = net.encode(
                torch.cat([x, x], 0),
                torch.arange(14)[None, :] >= torch.tensor([[7], [14]]),
            )[0]
            torch.testing.assert_close(single[0], batched[0, :7], rtol=1e-4, atol=2e-6)

    def test_train_reload(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "unit"
            x = pack(self.d, None)
            items = [
                dict(text="una prueba breve", x=compact(x), video="", episode="unit")
                for _ in range(4)
            ]
            train(items, p, "fusion", 13, 1, "cpu")
            first = Predictor(p).infer([x])
            self.assertEqual(first, Predictor(p).infer([x]))
            with (p / "adapter.safetensors").open("ab") as f:
                f.write(b"bad")
            with self.assertRaises(ValueError):
                Predictor(p)
