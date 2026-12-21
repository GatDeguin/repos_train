"""Synthetic invariants for V10. Run with python -m unittest slt_lsa.test_v10_mil."""

import unittest

import torch
from torch.nn import functional as F

from .v10_mil import Detector


class DetectorTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(327)
            self.x = torch.randn(3, 29, 505)
            self.x[:, :, 404:] = 1
            self.n = torch.tensor([1, 14, 29])
            self.net = Detector(11).eval()

    def test_masked_padding_and_batch_independence(self):
        self.x[0, 1:] = torch.nan
        self.x[1, 14:] = torch.nan
        y, l = self.net(self.x, self.n)
        self.assertEqual(l.shape, (3, 8, 11))
        for i, n in enumerate(self.n.tolist()):
            size = (n + 3) // 4
            single, local = self.net(self.x[i : i + 1, :n], torch.tensor([n]))
            torch.testing.assert_close(single[0], y[i])
            torch.testing.assert_close(l[i, :size], local[0])
            self.assertTrue(torch.isneginf(l[i, size:]).all())

    def test_observation_gaps_and_old_velocities_do_not_leak(self):
        self.x[:, 4:9, 404:] = 0
        before = self.net.prepare(self.x, self.n)
        self.x[:, 4:9, :202] = torch.nan
        self.x[:, :, 202:404] = torch.nan
        after = self.net.prepare(self.x, self.n)
        torch.testing.assert_close(before, after)

    def test_static_and_blank_signals_only_use_prior(self):
        with torch.no_grad():
            self.net.lex.bias.fill_(-1.25)
            self.net.finish[0].bias.fill_(0.75)
        y = self.net.lex.bias.expand(3, -1)
        fixed = self.x[:, :1].expand_as(self.x).clone()
        fixed[:, 7:11, 404:] = 0
        for v in (fixed, torch.zeros_like(fixed)):
            torch.testing.assert_close(self.net(v, self.n)[0], y)

    def test_shape_scale_and_wrist_position(self):
        base = self.net.prepare(self.x, self.n)
        scaled = self.x.clone()
        # Increase wrist-relative finger offsets, preserving the two wrists.
        for start in (18, 39):
            scaled[:, :, start * 2 : (start + 20) * 2] *= 1.5
        torch.testing.assert_close(Detector.prepare(scaled, self.n), base)
        scaled[:, :, 34:36] += 0.5
        self.assertFalse(torch.allclose(Detector.prepare(scaled, self.n), base))

    def test_motion_order_and_temporal_locality(self):
        x = self.x[2:3].clone()
        n = self.n[2:]
        y, l = self.net(x, n)
        rev = self.net(x.flip(1), n)[0]
        self.assertFalse(torch.allclose(y, rev))
        x[:, 1:3, 34:36] += 1.0
        local = self.net(x, n)[1]
        # Only bin zero changes. Two temporal layers add at most two bins.
        torch.testing.assert_close(l[:, 3:], local[:, 3:])
        self.assertFalse(torch.allclose(l[:, :1], local[:, :1]))

    def test_paired_aggregation_and_cache(self):
        avg = Detector(11, "pool").eval()
        avg.load_state_dict(self.net.state_dict())
        y, l = self.net(self.x, self.n)
        pooled, p = avg(self.x, self.n)
        torch.testing.assert_close(l, p)
        for i, n in enumerate(self.n.tolist()):
            torch.testing.assert_close(pooled[i], l[i, : (n + 3) // 4].mean(0))
        self.assertTrue((y >= pooled - 1e-6).all())
        z = self.net.prepare(self.x, self.n)
        self.assertEqual(z.shape, (3, 8, Detector.FEATURES))
        torch.testing.assert_close(self.net.from_prepared(z, self.n)[0], y)

    def test_trainable_and_bounded(self):
        z = self.net.prepare(self.x, self.n).half().float()
        for variant in ("pool", "mil"):
            net = Detector(363, variant)
            self.assertLess(sum(p.numel() for p in net.parameters()), 200000)
            y, _ = net.from_prepared(z, self.n)
            F.binary_cross_entropy_with_logits(y, torch.zeros_like(y)).backward()
            for w in net.parameters():
                self.assertTrue(torch.isfinite(w.grad).all())
            self.assertGreater(float(net.start[1].weight.grad.abs().sum()), 0)

    def test_bad_configuration(self):
        for args in [(0, "pool"), (7, "bad")]:
            with self.assertRaises(ValueError):
                Detector(*args)
        for n in (self.n.float(), self.n - 1, self.n + 1):
            with self.assertRaises(ValueError):
                self.net(self.x, n)
        with self.assertRaises(ValueError):
            self.net(self.x[:, :, :-1], self.n)


if __name__ == "__main__":
    unittest.main()
