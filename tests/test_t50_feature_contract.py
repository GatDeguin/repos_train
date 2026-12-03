"""Exercise the actual NumPy feature/intervention functions without Torch.

AST loading avoids importing heavyweight acquisition/model dependencies. The
functions themselves are copied from neither implementation nor test fixtures.
"""
import ast
import hashlib
import math
import pathlib
import unittest
import numpy as np

PATH = pathlib.Path(__file__).resolve().parents[1]/"tools"/"t50_fit_probe.py"
tree = ast.parse(PATH.read_text())
body = []
for node in tree.body:
    if isinstance(node, ast.Assign):
        names = {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
        if names & {"N", "MODES", "EDGES", "EI", "FD"}:
            body.append(node)
    elif isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "w":
        body.append(node)
    elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute):
        if isinstance(node.value.func.value, ast.Name) and node.value.func.value.id == "EDGES":
            body.append(node)
    elif isinstance(node, ast.FunctionDef) and node.name in {"sha", "intervene", "features", "has_hand_geometry", "gated_generate"}:
        body.append(node)
namespace = {"np": np, "math": math, "hashlib": hashlib}
exec(compile(ast.Module(body=body, type_ignores=[]), str(PATH), "exec"), namespace)
features, intervene = namespace["features"], namespace["intervene"]


class FeatureContracts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(51)
        x = rng.normal(size=(48, 104, 2)).astype(np.float32)
        m = rng.random((48, 104)) > .2
        x[~m] = 0
        self.q = (x, m, np.arange(48)/16, 3.)

    def test_missing_coordinates_do_not_affect_model(self):
        x, m, t, d = self.q
        bad = x.copy(); bad[~m] = 10000
        for mode in namespace["MODES"]:
            np.testing.assert_array_equal(features(self.q, mode), features((bad, m, t, d), mode))

    def test_mask_and_clock_controls_equal(self):
        a = features(self.q, "nuisance")
        for mode in ("raw", "relation"):
            np.testing.assert_array_equal(a, features(intervene(self.q, "zero", "fixture"), mode))

    def test_static_has_zero_valid_velocity(self):
        z = features(intervene(self.q, "static", "fixture"), "relation")
        np.testing.assert_array_equal(z[:, 3*104:5*104], 0)

    def test_mask_preserved_in_geometry_controls(self):
        for kind in ("zero", "static", "mask_shuffle", "wrong_source"):
            q = intervene(self.q, kind, "fixture", self.q)
            np.testing.assert_array_equal(q[1], self.q[1])
            np.testing.assert_array_equal(q[2], self.q[2])
            self.assertEqual(q[3], self.q[3])

    def test_blank_no_observed_geometry(self):
        q = intervene(self.q, "blank", "fixture")
        self.assertFalse(q[0].any()); self.assertFalse(q[1].any())
        for mode in namespace["MODES"]:
            z = features(q, mode)
            self.assertFalse(z[:, :-3].any())

    def test_order_controls_deterministic(self):
        for kind in ("shuffle", "reverse", "mask_shuffle"):
            a = intervene(self.q, kind, "fixture")
            b = intervene(self.q, kind, "fixture")
            np.testing.assert_array_equal(a[0], b[0]); np.testing.assert_array_equal(a[1], b[1])
            self.assertFalse(np.array_equal(a[0], self.q[0]))

    def test_equal_dimensions_and_real_relation_difference(self):
        a = features(self.q, "raw"); b = features(self.q, "relation")
        self.assertEqual(a.shape, b.shape); self.assertEqual(a.shape, (48, namespace["FD"]))
        self.assertFalse(np.array_equal(a[:, 6*104:-3], b[:, 6*104:-3]))

    def test_gate_never_calls_decoder_for_blank_or_zero(self):
        calls = []
        def forbidden(*args):
            calls.append(args)
            raise AssertionError("invalid geometry reached decoder")
        for kind in ("zero", "blank"):
            inputs = [intervene(self.q, kind, "fixture") for _ in range(3)]
            outputs, report = namespace["gated_generate"](None, None, inputs, None, forbidden)
            self.assertEqual(outputs, [None]*3)
            self.assertEqual(report["decoder_inputs"], 0)
            self.assertEqual(report["abstentions"], 3)
        self.assertEqual(calls, [])
        self.assertTrue(namespace["has_hand_geometry"](self.q))


if __name__ == "__main__":
    unittest.main()
