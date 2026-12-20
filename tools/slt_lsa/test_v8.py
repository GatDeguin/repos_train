import unittest

import torch
from torch.nn import functional as F

from .model import WIDTH
from .units import collate
from .v6 import DENSE, assemble
from .v8 import CUTS, Evidence, VideoTranslator
from .v8_cache import compact
from .v8_labels import matrices
from .v8_ssl import CHANNELS, Motion, visual
from .v8_teacher import compress


class V8Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        self.m = VideoTranslator(72, [4, 5], [6, 7, 9], [5] * 8, "V")
        self.inputs = [assemble(torch.randn(n, WIDTH)) for n in (13, 36)]

    def test_compression(self):
        logits = torch.randn(13, 98)
        ids = torch.randint(98, (13,))
        j, z = compress(logits, ids)
        self.assertTrue(torch.equal(j[:, 0], ids))
        self.assertFalse((j[:, 1:] == ids[:, None]).any())
        torch.testing.assert_close(
            -z.log_softmax(-1)[:, 0], F.cross_entropy(logits, ids, reduction="none")
        )

    def test_equal_geometry(self):
        x = torch.randn(37, WIDTH)
        y = x.clone()
        y[:, 508:] = 0
        torch.testing.assert_close(compact(y[:, :508]), assemble(y)[:, :-DENSE])
        torch.testing.assert_close(visual(assemble(x)), visual(compact(y)))
        self.assertEqual(visual(assemble(x)).shape, (10, CHANNELS))

    def test_padding_attention_and_fixed_weights(self):
        x, n = collate(self.inputs)
        a, aux, *_ = self.m.encode(x, n)
        b = self.m.encode(*collate(self.inputs[:1]))[0]
        torch.testing.assert_close(a[2][0], b[2][0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(aux["weights"].sum(1), torch.ones(2, 8))
        self.assertEqual(aux["weights"][0, n[0] :].count_nonzero(), 0)
        for name, p in self.m.named_parameters():
            self.assertEqual(p.requires_grad, name.startswith("adapter."))

    def test_paths(self):
        x, n = collate(self.inputs)
        with torch.no_grad():
            self.m.adapter.shift.weight.normal_(std=0.2)
            self.m.motion.centers.normal_()
        a = self.m.encode(x, n)[0][2]
        for cut in CUTS:
            self.m.cut = cut
            b = self.m.encode(x, n)[0][2]
            self.assertGreater((a - b).abs().max(), 0)
            if cut in ("no_gate", "no_alignment"):
                torch.testing.assert_close(a[:, 10:], b[:, 10:])
        self.m.cut = "error"
        with self.assertRaises(ValueError):
            self.m.encode(x, n)

    def test_z_ignores_motion_and_roles(self):
        self.m.adapter.arm = "Z"
        x, n = collate(self.inputs)
        with torch.no_grad():
            self.m.adapter.shift.weight.normal_(std=0.3)
            a = self.m.encode(x, n)[0][2]
            self.m.motion.centers.normal_()
            self.m.adapter.motion[0].weight.normal_()
            self.m.adapter.composition[0].weight.normal_()
        torch.testing.assert_close(self.m.encode(x, n)[0][2], a)

    def test_short_motion(self):
        m = Motion()
        x = torch.rand(1, 1, CHANNELS)
        n = torch.tensor([1])
        now, nxt = m.loss(x, n, torch.Generator().manual_seed(1))
        self.assertTrue(now.isfinite())
        self.assertEqual(nxt.item(), 0)
        torch.testing.assert_close(m.encode(x, n)[1].sum(-1), torch.ones(1, 1))

    def test_role_absence_and_unknown(self):
        a = matrices([[set()], [{"x"}], [{"a", "x"}]], [["a"]])[0]
        torch.testing.assert_close(
            a, torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
        )

    def test_config_errors(self):
        for ids in ([2], [6, 6], [], [99]):
            with self.assertRaises(ValueError):
                Evidence(40, ids, [3] * 8, "V")

    def test_equal_duration_and_static_control(self):
        from .v8_controls import controls

        z = controls(self.inputs)
        self.assertEqual(len(z["equal"][0]), len(z["equal"][1]))
        torch.testing.assert_close(z["static"][0][0], z["static"][0][-1])
        torch.testing.assert_close(
            z["equal"][1].float().sum(0),
            z["shuffled"][1].float().sum(0),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_assignment_ties_and_contradictions(self):
        from .v8_assignment import _metrics

        w = torch.tensor(
            [[2.0, 0.0], [3.0, 2.0], [1.0, 0.0], [2.0, 3.0], [1.0, 0.0], [0.0, 4.0]]
        )
        r = _metrics(w)
        self.assertEqual(
            [r[k] for k in ("wins", "ties", "losses", "both_wins")], [1, 1, 1, 1]
        )
        self.assertEqual(r["accuracy"], 0.5)

    def test_window_erasure_does_not_change_input(self):
        from .v8_localization import erased

        x = self.inputs[0]
        copy = x.clone()
        y = erased(x, 2)
        self.assertTrue(torch.equal(x, copy))
        self.assertTrue(torch.equal(x[:2], y[:2]))
        self.assertEqual(y[2].count_nonzero(), 0)
