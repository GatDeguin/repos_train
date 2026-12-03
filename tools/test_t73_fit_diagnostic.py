"""Synthetic engineering checks; no natural LSA evidence, acquisition or TEST poses."""
import contextlib
import hashlib
import importlib
import io
import json
import pathlib
import tempfile
import unittest
from unittest import mock

try:
    import numpy as np
    import torch
    import safetensors.torch
except ModuleNotFoundError:
    np = torch = None

NEEDS_RUNTIME = "T73 engineering checks require numpy, torch and safetensors"


def subject(test):
    try:
        return importlib.import_module("t73_fit_diagnostic")
    except ModuleNotFoundError:
        test.fail("T73 FIT-only diagnostic implementation is missing")


def geometry(frames=64):
    x = np.zeros((frames, 75, 2), np.float32)
    x[:, 11], x[:, 12] = [0., 0.], [2., 0.]
    for root in (33, 54):
        x[:, root:root + 21, 0] = np.arange(21) / 20. + 1.
        x[:, root:root + 21, 1] = np.arange(frames)[:, None] / 100. + 2.
    return x, np.ones((frames, 75), bool)


@unittest.skipIf(torch is None, NEEDS_RUNTIME)
class SyntheticTemporalTests(unittest.TestCase):
    def setUp(self):
        self.p = subject(self)
        torch.set_num_threads(1)

    def test_latest_available_sampling_never_anticipates_or_repeats_observations(self):
        # Rounding to nearest or padding 8 Hz to 16 Hz would fail these literals.
        idx, times = self.p.causal_sample(8, 25.)
        np.testing.assert_array_equal(idx, [0, 1, 3, 4, 6])
        np.testing.assert_allclose(times, [0., .04, .12, .16, .24], atol=0, rtol=0)
        idx, times = self.p.causal_sample(4, 8.)
        np.testing.assert_array_equal(idx, [0, 1, 2, 3])
        np.testing.assert_array_equal(times, [0., .125, .25, .375])

    def test_normalization_is_per_frame_and_missing_wrist_blocks_its_hand(self):
        x, m = geometry(4)
        q, mask = self.p.normalize_pose(x, m)
        np.testing.assert_array_equal(q[0, 0], [0., 1.])
        np.testing.assert_array_equal(q[0, 20], [.5, 0.])
        m[1, 33] = False
        m[2, 11] = False
        x[1, 33] = np.nan
        q, mask = self.p.normalize_pose(x, m)
        self.assertFalse(mask[1, :21].any())
        self.assertFalse(mask[2].any())
        self.assertTrue(np.isfinite(q).all())
        self.assertFalse(q[~mask].any())

    def test_future_geometry_and_clip_suffix_do_not_change_earlier_features(self):
        x, m = geometry(32)
        q, mask = self.p.normalize_pose(x, m)
        original = self.p.build_features(q[None], mask[None], (np.arange(32) / 16.)[None])
        changed = x.copy()
        changed[16:, 34, 1] += 4.
        changed[16:, 12, 0] += 1.
        altered, support = self.p.normalize_pose(changed, m)
        self.assertGreater(float(np.abs(altered[16:] - q[16:]).max()), 1.)
        future = self.p.build_features(altered[None], support[None], (np.arange(32) / 16.)[None])
        np.testing.assert_array_equal(original[:, :16], future[:, :16])
        prefix, support = self.p.normalize_pose(x[:16], m[:16])
        np.testing.assert_array_equal(original[:, :16], self.p.build_features(
            prefix[None], support[None], (np.arange(16) / 16.)[None]))

    def test_encoder_causality_is_checked_before_zero_initialized_head(self):
        torch.manual_seed(83)
        encoder = self.p.Encoder().eval()
        features = torch.randn(2, 32, 336)
        changed = features.clone()
        changed[:, 16:] = torch.randn_like(changed[:, 16:]) * 100.
        with torch.no_grad():
            full = encoder(features)
            altered = encoder(changed)
            prefix = encoder(features[:, :16])
        torch.testing.assert_close(full[:, :16], altered[:, :16], atol=0, rtol=0)
        torch.testing.assert_close(full[:, :16], prefix, atol=2e-6, rtol=2e-6)
        self.assertGreater(float(full.abs().sum()), 1.)

    def test_gap_over_140ms_and_missing_support_block_input_displacements(self):
        x = np.zeros((1, 4, 42, 2), np.float32)
        x[:, 1:] = np.arange(1, 4)[None, :, None, None]
        m = np.ones((1, 4, 42), bool)
        m[0, 1, 0] = False
        f = self.p.build_features(x, m, np.array([[0., .05, .191, .24]]))
        self.assertFalse(f[0, 2, 84:252].any())
        self.assertFalse(f[0, 2, 294:].any())
        self.assertEqual(float(f[0, 1, 84]), 0.)
        self.assertEqual(float(f[0, 3, 84]), 1.)

    def test_endpoint_masks_exclude_missing_future_without_replacing_window(self):
        x = np.zeros((24, 42, 2), np.float32)
        x[:, :, 0] = np.arange(24)[:, None]
        m = np.ones((24, 42), bool)
        m[16, 0] = False
        m[15, 1] = False
        x[16, 0] = np.nan
        _, _, _, target, valid = self.p.window_arrays(x, m, np.arange(24) / 16., [15])
        np.testing.assert_array_equal(target[0, :, 2, 0], [1., 2., 4.])
        self.assertFalse(valid[0, 0, 0])
        self.assertFalse(valid[0, :, 1].any())
        self.assertTrue(np.isfinite(target).all())
        y = torch.from_numpy(target)
        y[0, 0, 0] = torch.nan
        prediction = torch.zeros_like(y, requires_grad=True)
        loss = self.p.masked_loss(prediction, y, torch.from_numpy(valid))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertFalse(prediction.grad[0, 0, 0].any())
        empty = self.p.masked_loss(prediction, y, torch.zeros_like(torch.from_numpy(valid)))
        self.assertEqual(float(empty.detach()), 0.)

    def test_hash_window_plan_is_bounded_and_does_not_consult_targets(self):
        anchors = self.p.choose_anchors("synthetic-a", 400)
        self.assertEqual(anchors, self.p.choose_anchors("synthetic-a", 400))
        self.assertEqual(len(anchors), 16)
        self.assertEqual(len(set(anchors)), 16)
        self.assertTrue(all(a >= 15 and a + 4 < 400 and (a - 15) % 8 == 0 for a in anchors))
        self.assertEqual(self.p.choose_anchors("synthetic-short", 19), [])

    def test_controls_keep_support_anchor_and_targets_fixed(self):
        x = np.zeros((1, 16, 42, 2), np.float32)
        x[0, :, :, 0] = np.arange(16)[:, None]
        m = np.ones((1, 16, 42), bool)
        m[0, 2, 3] = False
        t = np.arange(16)[None] / 16.
        original = self.p.build_features(x, m, t)
        for control in ("static", "reversepast", "zero"):
            f = self.p.build_features(x, m, t, control)
            np.testing.assert_array_equal(f[..., 252:], original[..., 252:])
            if control != "zero":
                np.testing.assert_array_equal(f[:, -1, :84], original[:, -1, :84])
            else:
                self.assertFalse(f[..., :252].any())
        reverse = self.p.build_features(x, np.ones_like(m), t, "reversepast")
        np.testing.assert_array_equal(reverse[0, :, 0], list(range(14, -1, -1)) + [15])


@unittest.skipIf(torch is None, NEEDS_RUNTIME)
class SyntheticModelTests(unittest.TestCase):
    def setUp(self):
        self.p = subject(self)
        torch.set_num_threads(1)
        torch.manual_seed(91)
        self.parent = self.p.Encoder().state_dict()

    def test_all_initial_arms_are_exact_persistence_and_nuisance_ignores_geometry(self):
        f = torch.randn(3, 16, 336)
        for arm in ("frozen", "adapter", "scratch", "nuisance"):
            net = self.p.Predictor(arm, 681203, self.parent)
            with torch.no_grad():
                self.assertFalse(net(f).any())
            if arm == "nuisance":
                torch.nn.init.normal_(net.head.weight)
                alternate = f.clone()
                alternate[..., :252] *= 20.
                with torch.no_grad():
                    torch.testing.assert_close(net(f), net(alternate), atol=0, rtol=0)

    def test_optimizer_updates_adapter_without_changing_source_encoder(self):
        net = self.p.Predictor("adapter", 681203, self.parent)
        initial = {k: v.clone() for k, v in net.encoder.state_dict().items()}
        before = {k: v.clone() for k, v in net.adapter.state_dict().items()}
        opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=.001)
        f = torch.randn(4, 16, 336)
        target = torch.full((4, 3, 42, 2), .2)
        mask = torch.ones((4, 3, 42), dtype=torch.bool)
        for _ in range(3):
            opt.zero_grad()
            self.p.masked_loss(net(f), target, mask).backward()
            opt.step()
        for k, value in net.encoder.state_dict().items():
            torch.testing.assert_close(value, initial[k], atol=0, rtol=0)
        self.assertTrue(any(not torch.equal(value, before[k]) for k, value in net.adapter.state_dict().items()))

    def test_metrics_count_only_observed_coordinates_with_literal_recording_means(self):
        target = np.zeros((2, 3, 42, 2), np.float32)
        target[0, :, 0, :] = np.array([1., 2., 4.])[:, None]
        target[1, :, 0, :] = np.array([3., 2., 0.])[:, None]
        target[:, :, 1] = np.nan
        mask = np.zeros((2, 3, 42), bool)
        mask[:, :, 0] = True
        result = self.p.metrics(np.zeros_like(target), target, mask, np.array(["a", "b"]))
        self.assertEqual(result["all"]["observed_coordinates"], [4, 4, 4])
        self.assertEqual(result["all"]["mae"], [2., 2., 2.])
        self.assertEqual(result["by_recording"]["a"]["mae"], [1., 2., 4.])

    def test_safetensors_reload_reproduces_nonzero_predictions_exactly(self):
        from safetensors.torch import load_file, save_file
        net = self.p.Predictor("adapter", 681203, self.parent).eval()
        torch.nn.init.normal_(net.head.weight)
        torch.nn.init.normal_(net.adapter[-1].weight)
        features = torch.randn(5, 16, 336)
        with tempfile.TemporaryDirectory() as folder:
            path = str(pathlib.Path(folder) / "synthetic.safetensors")
            save_file(net.state_dict(), path)
            restored = self.p.Predictor("adapter", 681203, self.parent).eval()
            restored.load_state_dict(load_file(path), strict=True)
            with torch.no_grad():
                torch.testing.assert_close(net(features), restored(features), atol=0, rtol=0)


@unittest.skipIf(torch is None, NEEDS_RUNTIME)
class SyntheticGuardTests(unittest.TestCase):
    def setUp(self):
        self.p = subject(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)

    def test_manifest_hash_and_scope_reject_before_catalog_or_pose_access(self):
        path = self.root / "manifest.json"
        raw = json.dumps({"schema": "t73-lineage-fit-diagnostic-v1", "fit_only": False}).encode()
        path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.p.load_manifest(path, "0" * 64)
        with self.assertRaisesRegex(ValueError, "contract|scope|fit_only"):
            self.p.load_manifest(path, hashlib.sha256(raw).hexdigest())

    def test_missing_cache_is_rejected_without_creating_directories(self):
        cache = self.root / "missing"
        with self.assertRaisesRegex(ValueError, "cache|receipt|incomplete"):
            self.p.preflight_cache(cache, {"rows": [{"id": "synthetic-a"}]})
        self.assertFalse(cache.exists())

    def cache_fixture(self):
        from t66_pose_cache import Spec, digests
        source = self.p.read(self.p.ROOT / "docs/catalog/sources.json")["lsat"]
        row = dict(id="synthetic-a", pose_file="poses/0000/synthetic-a.pose")
        manifest = dict(revision=source["revision"], rows=[row])
        spec = dict(dataset="lsat", revision=source["revision"], clip_id=row["id"], split="train",
                    source_uri=source["base"] + row["pose_file"], expected_sha256=None,
                    expected_gitsha=None, expected_size=None)
        raw = b"synthetic bytes for integrity checking, not pose evidence"
        digest, git = digests(raw)
        cache = self.root / "cache"
        (cache / "objects").mkdir(parents=True)
        (cache / "receipts").mkdir()
        obj = cache / "objects" / digest
        obj.write_bytes(raw)
        receipt = dict(spec=spec, sha256=digest, gitsha=git, bytes=len(raw), integrity="first_use_pin")
        path = cache / "receipts" / (Spec(**spec).key + ".json")
        path.write_text(json.dumps(receipt))
        return manifest, cache, obj, path, receipt

    def test_receipt_identity_and_content_are_verified_without_acquisition(self):
        manifest, cache, obj, path, receipt = self.cache_fixture()
        self.assertEqual(set(self.p.preflight_cache(cache, manifest)), {"synthetic-a"})
        obj.write_bytes(b"X" * obj.stat().st_size)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.p.preflight_cache(cache, manifest)
        receipt["spec"]["split"] = "test"
        path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.p.preflight_cache(cache, manifest)

    def test_symlink_cache_directory_is_rejected(self):
        manifest, cache, _, _, _ = self.cache_fixture()
        (cache / "objects").rename(cache / "redirected")
        (cache / "objects").symlink_to(cache / "redirected", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.p.preflight_cache(cache, manifest)

    def test_full_fit_pipeline_writes_eight_reload_verified_synthetic_models(self):
        # The corpus/parent boundaries are replaced explicitly; binary decoding,
        # cache integrity, six-epoch fitting, controls and serialization are real.
        try:
            from pose_format import Pose
            from pose_format.numpy import NumPyPoseBody
            from pose_format.pose_header import PoseHeader, PoseHeaderComponent, PoseHeaderDimensions
        except ModuleNotFoundError:
            self.skipTest("synthetic binary integration requires pose-format")
        from t66_pose_cache import digests
        manifest, cache, obj, path, receipt = self.cache_fixture()
        layout = (("POSE_LANDMARKS", 33), ("FACE_LANDMARKS", 468),
                  ("LEFT_HAND_LANDMARKS", 21), ("RIGHT_HAND_LANDMARKS", 21))
        components = [PoseHeaderComponent(name, list(map(str, range(n))), [], [], "XYZC") for name, n in layout]
        xy = np.zeros((24, 1, 543, 3), np.float32)
        xy[:, 0, 11, 0], xy[:, 0, 12, 0] = 100., 300.
        xy[:, 0, 501:, 0] = 200. + np.arange(42)
        xy[:, 0, 501:, 1] = 180. + np.arange(24)[:, None]
        pose = Pose(PoseHeader(.2, PoseHeaderDimensions(640, 480, 0), components),
                    NumPyPoseBody(16., xy, np.ones((24, 1, 543), np.float32)))
        stream = io.BytesIO()
        pose.write(stream)
        raw = stream.getvalue()
        digest, git = digests(raw)
        obj.unlink()
        (cache / "objects" / digest).write_bytes(raw)
        receipt.update(sha256=digest, gitsha=git, bytes=len(raw))
        path.write_text(json.dumps(receipt))
        manifest["rows"][0].update(n_frames=24, fps=16., video_ref="synthetic-recording")
        parents = {seed: self.p.Encoder().state_dict() for seed in self.p.SEEDS}
        out = self.root / "fit-output"
        with mock.patch.object(self.p, "load_manifest", return_value=manifest), \
             mock.patch.object(self.p, "source_weights", return_value=parents), \
             contextlib.redirect_stdout(io.StringIO()):
            result = self.p.run(self.root / "synthetic-manifest", "synthetic", cache, self.root / "synthetic-parent", out)
        self.assertEqual(len(list(out.glob("*.safetensors"))), 8)
        self.assertFalse(result["promotion"])
        self.assertGreater(result["persistence"]["all"]["mae"][0], 0.)
        self.assertTrue(json.loads((out / "completion.json").read_text())["complete"])
        for record in result["models"].values():
            self.assertEqual(len(record["history"]), 6)
            self.assertEqual(record["before"], result["persistence"])
            for control in record["after"].values():
                self.assertEqual(control["reloaded_values"], 252)
                self.assertEqual(control["maximum_reload_difference"], 0.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
