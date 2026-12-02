"""Synthetic engineering checks for T41; these are not LSA evidence.

Run with: python -m unittest discover -s tools -p test_t41_temporal_model.py -v
The optional parity test additionally requires the historical T34 dependencies.
"""
import importlib
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from t41_temporal_model import Atlas, FEATURE_DIM, K


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TemporalAtlasTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4107)
        torch.set_num_threads(1)
        self.model = Atlas(17, torch.zeros(17)).eval()

    def assert_close(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)

    def sequence(self, steps):
        return torch.randn(1, steps, FEATURE_DIM), torch.ones(1, steps, dtype=torch.bool)

    def test_extra_padding_preserves_evidence_and_local_logits(self):
        f, valid = self.sequence(19)
        padded = torch.cat([f, torch.randn(1, 23, FEATURE_DIM) * 1000], dim=1)
        mask = torch.cat([valid, torch.zeros(1, 23, dtype=torch.bool)], dim=1)
        with torch.no_grad():
            expected_ev, expected_local = self.model(f, valid)
            actual_ev, actual_local = self.model(padded, mask)
        self.assert_close(actual_ev, expected_ev)
        self.assert_close(actual_local[:, :19], expected_local)
        self.assertTrue(bool((actual_local[:, 19:] == 0).all()))

    def test_longer_batch_peer_does_not_change_short_clip(self):
        short, short_mask = self.sequence(13)
        long, long_mask = self.sequence(57)
        packed = torch.cat([torch.cat([short, torch.zeros(1, 44, FEATURE_DIM)], 1), long], 0)
        mask = torch.cat([torch.cat([short_mask, torch.zeros(1, 44, dtype=torch.bool)], 1), long_mask], 0)
        with torch.no_grad():
            es, ls = self.model(short, short_mask)
            el, ll = self.model(long, long_mask)
            eb, lb = self.model(packed, mask)
            er, lr = self.model(packed.flip(0), mask.flip(0))
        self.assert_close(eb[0:1], es)
        self.assert_close(lb[0:1, :13], ls)
        self.assert_close(eb[1:2], el)
        self.assert_close(lb[1:2], ll)
        self.assert_close(er.flip(0), eb)
        self.assert_close(lr.flip(0), lb)

    def test_nonfinite_hidden_padding_is_ignored(self):
        f, valid = self.sequence(11)
        hidden = torch.randn(1, 12, FEATURE_DIM)
        hidden[:, ::3] = float("nan")
        hidden[:, 1::3] = float("inf")
        hidden[:, 2::3] = -float("inf")
        mask = torch.cat([valid, torch.zeros(1, 12, dtype=torch.bool)], 1)
        with torch.no_grad():
            expected, local = self.model(f, valid)
            actual, padded_local = self.model(torch.cat([f, hidden], 1), mask)
        self.assert_close(actual, expected)
        self.assert_close(padded_local[:, :11], local)
        self.assertTrue(bool(torch.isfinite(padded_local).all()))

    def test_padding_has_zero_gradient_and_parameter_gradients_stay_finite(self):
        f = torch.randn(2, 27, FEATURE_DIM)
        valid = torch.arange(27)[None, :] < torch.tensor([9, 27])[:, None]
        f[~valid] = float("nan")
        f.requires_grad_()
        evidence, local = self.model(f, valid)
        (evidence.square().mean() + local.square().mean()).backward()
        self.assertTrue(bool(torch.isfinite(f.grad).all()))
        self.assertTrue(bool((f.grad[~valid] == 0).all()))
        self.assertGreater(float(f.grad[valid].abs().sum()), 0.)
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)

    def test_zero_support_is_rejected(self):
        f = torch.randn(2, 7, FEATURE_DIM)
        valid = torch.ones(2, 7, dtype=torch.bool)
        valid[1] = False
        with self.assertRaisesRegex(ValueError, "at least one valid"):
            self.model(f, valid)

    def test_checkpoint_loading_does_not_mutate_callers_prior(self):
        prior = torch.linspace(-3., -1., 17)
        original = prior.clone()
        model = Atlas(17, prior)
        state = {key: value.clone() for key, value in model.state_dict().items()}
        state["prior"].fill_(2.)
        model.load_state_dict(state, strict=True)
        torch.testing.assert_close(prior, original)
        torch.testing.assert_close(model.prior, state["prior"])

    def test_nonfinite_valid_feature_is_rejected(self):
        f, valid = self.sequence(7)
        f[0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "must be finite"):
            self.model(f, valid)

    def test_one_valid_step_is_finite_and_padding_invariant(self):
        f, valid = self.sequence(1)
        mask = torch.cat([valid, torch.zeros(1, 16, dtype=torch.bool)], 1)
        with torch.no_grad():
            ev, local = self.model(f, valid)
            pev, plocal = self.model(torch.cat([f, torch.zeros(1, 16, FEATURE_DIM)], 1), mask)
        self.assertTrue(bool(torch.isfinite(ev).all()))
        self.assert_close(pev, ev)
        self.assert_close(plocal[:, :1], local)

    def test_unpadded_float32_matches_historical_t34(self):
        try:
            original = importlib.import_module("t34_continuous")
        except ModuleNotFoundError as error:
            self.skipTest(f"optional T34 dependency missing: {error.name}")
        except FileNotFoundError as error:
            self.skipTest(f"optional T34 metadata missing: {error.filename}")
        torch.manual_seed(4129)
        prior = torch.linspace(-2., 1., 17)
        baseline = original.Atlas(17, "continuous", prior).eval()
        candidate = Atlas(17, prior.clone()).eval()
        candidate.load_state_dict(baseline.state_dict(), strict=True)
        x = torch.randn(3, 48, K, 2)
        landmarks = torch.rand(3, 48, K) > .15
        x = x * landmarks[..., None]
        duration = torch.tensor([2., 6., 18.], dtype=torch.float32)
        features = original.feature(x, landmarks, duration, "continuous")
        with torch.no_grad():
            expected_ev, expected_local = baseline(x, landmarks, duration)
            actual_ev, actual_local = candidate(features, torch.ones(3, 48, dtype=torch.bool))
        self.assert_close(actual_ev, expected_ev)
        self.assert_close(actual_local, expected_local)


if __name__ == "__main__":
    unittest.main(verbosity=2)
