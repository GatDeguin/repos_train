"""Test invariants of the local model, coverage, controls and evidence guard."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from .test_v14 import clip
from .v16 import Probe
from .v16_guard import check_pair, core, tokens
from .v16_infer import margin, pack
from .v16_model import (
    DIMS,
    Trajectory,
    batch,
    geometry,
    infer,
    neighbors,
    objective,
    pool,
    targets,
    transform,
)
from .v16_score import CONTROLS, aggregate, dev_events, gate
from .v16_train import cutoff, part


class Local(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x = geometry(clip())

    def test_no_cached_motion(self):
        a = clip()
        a[:, 202:404] = 5
        np.testing.assert_equal(geometry(a).numpy(), self.x.numpy())
        self.assertEqual(self.x.shape, (60, sum(DIMS)))

    def test_geometry_commutes_with_permutation(self):
        order = np.random.default_rng(4).permutation(60)
        np.testing.assert_equal(geometry(clip()[order]).numpy(), self.x[order].numpy())

    def test_invisible_hand(self):
        a = clip()
        a[:, 421:442] = 0
        self.assertTrue(geometry(a)[:, 14:43].isnan().all())
        # A short or nearly collapsed palm can be hidden even when tracked.
        self.assertTrue(geometry(a)[:, 43:].isfinite().any())
        torch.testing.assert_close(geometry(a)[:, 43:], self.x[:, 43:], equal_nan=True)

    def test_neighbors_never_cross_video_edges(self):
        n = torch.tensor([1, 2, 3, 21, 3])
        idx = torch.repeat_interleave(torch.arange(len(n)), n)
        for left, right in neighbors(n):
            self.assertTrue(
                torch.equal(idx, idx[left]) and torch.equal(idx, idx[right])
            )

    def test_context_sliding(self):
        net = Trajectory(4).eval()
        a = net(self.x, torch.tensor([60]))
        together = net(*batch([self.x.flip(0), self.x, self.x[:1]]))
        torch.testing.assert_close(a[0], together[1])
        self.assertFalse(torch.allclose(a[0], together[0]))

    def test_same_posture_distribution(self):
        net = Trajectory(4, frame=True).eval()
        ref = infer(net, [self.x])
        for condition in ("reverse", "shuffle"):
            np.testing.assert_allclose(
                ref, infer(net, [self.x], condition), atol=1e-6, rtol=0
            )

    def test_repeated_and_null(self):
        net = Trajectory(4).eval()
        for k in ("blank", "static"):
            x = transform(self.x, k)
            a = infer(net, [x, x[:1], x[:12]])
            np.testing.assert_allclose(a, np.tile(a[0], (3, 1)), atol=1e-6)

    def test_missing_regions(self):
        net = Trajectory(4).eval()
        x = transform(self.x, "blank")
        net.adapt(x)
        self.assertTrue(np.isfinite(infer(net, [x])).all())
        self.assertTrue(transform(self.x, "no_face")[:, :14].isnan().all())
        self.assertTrue(transform(self.x, "no_hands")[:, 14:].isnan().all())

    def test_stable_pool(self):
        x = torch.tensor([[1e4, -1e4], [2.0, 4.0], [2.0, 4.0]])
        torch.testing.assert_close(pool(x, torch.tensor([1, 2])), x[:2])

    def test_unknown_does_not_contribute(self):
        v = torch.tensor([[1.0, -1.0, 0.0], [0.0, 1.0, 1.0]], requires_grad=True)
        y = torch.tensor([[1.0, -1.0, 1.0], [0.0, 0.0, 0.0]])
        objective(v, y, torch.ones(3), torch.ones(2)).backward()
        self.assertEqual(v.grad[0, 1].item(), 0)
        self.assertNotEqual(v.grad[1, 1].item(), 0)

    def test_input_checks(self):
        with self.assertRaises(ValueError):
            batch([])
        with self.assertRaises(ValueError):
            transform(self.x, "text")
        with self.assertRaises(ValueError):
            infer(Trajectory(2), [self.x])
        with self.assertRaises(ValueError):
            margin(np.ones((2, 4)), [np.inf, 0])

    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as t:
            net = Probe(Path(t))
            with self.assertRaises(ValueError):
                net.run()
            self.assertEqual(
                net.process(np.zeros((60, 505)), {}, False, True)["status"],
                "abstencion",
            )
            out = net.process(clip(), {}, False, False)
            self.assertFalse(out["release"])
            self.assertIsNone(out["text"])
            self.assertFalse(out["operators"])


class Protocol(unittest.TestCase):
    def test_calibration(self):
        z = np.arange(12).reshape(6, 2)
        y = np.array([[0, 0], [0, -1], [0, 1], [0, 1], [1, 0], [1, 0]])
        c = cutoff(z, y)
        self.assertAlmostEqual(c[0], 4.5)
        self.assertAlmostEqual(c[1], np.quantile([1, 9, 11], 0.89))
        with self.assertRaises(ValueError):
            cutoff(z, np.ones_like(y))

    def test_fit_only_terms(self):
        rows = [{"y": [0, 1], "group": i} for i in range(5)]
        refs = [{"text": "Agua y cosas"}] * 3 + [{"text": "extra"}] * 2
        v, y = targets(rows, refs, [0, 1, 2])
        self.assertEqual(v, ["agua", "cosas"])
        self.assertEqual(y.shape, (3, 4))
        with self.assertRaises(ValueError):
            targets(rows, refs, [0, 1, 4])

    def test_bad_group(self):
        rows = [{"group": i, "fold": i} for i in range(5)]
        t, c, v = part(rows, 0)
        self.assertEqual((len(t), len(c), len(v)), (3, 1, 1))
        rows[0]["group"] = 4
        with self.assertRaises(ValueError):
            part(rows, 0)

    def test_equal_weight(self):
        events = [
            {"group": i, "i": i, "unit": "agua", "controls": [7]} for i in (0, 0, 1)
        ]
        z = aggregate(events, {"real": [1, 1, 0], "blank": [0.5, 0.5, 0.5]})
        self.assertEqual(z["rates"]["real"]["estimate"], 0.5)
        self.assertEqual(z["delta"]["blank"]["estimate"], 0.0)
        self.assertFalse(gate(z))

    def test_no_promotion_on_shuffle(self):
        events = [
            {"group": i, "i": i, "unit": "agua", "controls": [20]} for i in range(12)
        ]
        c = {m: [0.5] * 12 for m in CONTROLS}
        z = aggregate(
            events,
            {**c, "real": [0.8] * 12, "seed1601": [0.8] * 12, "seed1602": [0.8] * 12},
        )
        self.assertTrue(gate(z))
        z["delta"]["shuffle"]["interval"][0] = 0
        self.assertFalse(gate(z))

    def test_no_wrong_episode_or_duration(self):
        rows = [
            {"key": str(i), "episode": ep, "group": ep, "samples": n}
            for i, (ep, n) in enumerate([(1, 40), (1, 50), (2, 42), (1, 51)])
        ]
        r = dev_events(rows, {"0": "agua", "1": "no", "2": "no", "3": "no"}, ["agua"])
        self.assertEqual(r[0]["controls"], [1])
        with self.assertRaises(ValueError):
            pack(np.zeros(4), ["water"])


class Evidence(unittest.TestCase):
    def test_conjunction(self):
        self.assertIsNone(core("neg", "Sin embargo, llueve."))
        self.assertIsNone(core("neg", "No sólo llueve, también nieva."))
        self.assertIsNotNone(core("neg", "Sin embargo, no llueve."))

    def test_object_and_amount(self):
        refs = ["No pongas tres cajas de cartón.", "Mañana puedo ir."]
        for bad in (
            "No pongas tres cajas de vidrio.",
            "No pongas dos cajas de cartón.",
        ):
            score = check_pair("neg", refs, [bad, refs[1]])
            self.assertTrue(score["legacy"])
            self.assertFalse(score["supported"])
        self.assertTrue(check_pair("neg", refs, refs)["supported"])
        self.assertFalse(check_pair("neg", refs, refs)["minimal_reference"])

    def test_true_minimal_pair(self):
        refs = ["¿Viene la maestra?", "Viene la maestra."]
        self.assertFalse(check_pair("question", refs, refs)["legacy"])
        self.assertTrue(check_pair("question", refs, refs)["minimal_hit"])
        self.assertFalse(check_pair("question", refs, refs[::-1])["minimal_hit"])
        self.assertFalse(check_pair("question", refs, ["", ""])["minimal_hit"])

    def test_minimal_negation(self):
        refs = ["No viene Laura.", "Viene Laura."]
        self.assertTrue(check_pair("neg", refs, refs)["minimal_hit"])
        self.assertFalse(
            check_pair("neg", refs, ["No viene Luis.", refs[1]])["supported"]
        )

    def test_wrong_scope_or_quantity_remains_unverified(self):
        refs = ["No hay 2 cajas.", "Hay 2 cajas."]
        self.assertFalse(
            check_pair("neg", refs, ["No hay 20 cajas.", refs[1]])["supported"]
        )
        self.assertFalse(
            check_pair("neg", refs, ["No, hay 2 cajas.", refs[1]])["supported"]
        )

    def test_punctuation_and_case(self):
        self.assertEqual(tokens("LA música."), tokens("la mu\u0301sica"))
        self.assertNotEqual(tokens("No, viene."), tokens("No viene."))
        self.assertNotEqual(tokens("2,5 litros"), tokens("2 5 litros"))
        self.assertNotEqual(tokens("10 %"), tokens("10"))
        with self.assertRaises(ValueError):
            check_pair("neg", ["a"], ["b"])
