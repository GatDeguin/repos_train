"""NumPy software contracts; synthetic fixtures, no LSA data or model claim."""
import hashlib
import pathlib
import sys
import unittest
import numpy as np

TOOLS = pathlib.Path(__file__).resolve().parents[1]/"tools"
sys.path.insert(0, str(TOOLS))
import t52_pairs as pairs


class PairingContracts(unittest.TestCase):
    def plan(self):
        ids = ["a", "b", "c", "d"]
        refs = ["same", "same", "different", "third"]
        episodes = dict(a="r1", b="r1", c="r1", d="r2")
        durations = dict(a=2., b=2., c=8., d=2.)
        lengths = dict(a=5, b=5, c=10, d=5)
        return pairs.make_plan(ids, refs, episodes, durations, lengths)

    def test_same_recording_preference_and_different_reference(self):
        plan = self.plan()
        self.assertEqual([r["anchor"] for r in plan], ["a", "b", "c", "d"])
        self.assertEqual(plan[0]["donor"], "c")  # d is closer but a different recording.
        self.assertEqual(plan[1]["donor"], "c")
        self.assertTrue(plan[0]["same_recording"])
        self.assertFalse(plan[-1]["same_recording"])
        self.assertTrue(all(r["anchor_reference_sha256"] != r["donor_reference_sha256"] for r in plan))
        self.assertEqual(plan, self.plan())
        self.assertTrue(all("reference" not in r for r in plan))

    def test_identical_reference_cohort_rejected(self):
        with self.assertRaises(ValueError):
            pairs.make_plan(["a", "b"], ["x", "x"], dict(a="r", b="r"), dict(a=1., b=1.), dict(a=2,b=2))

    def test_denominator_and_positive_clock_required(self):
        with self.assertRaises(ValueError):
            pairs.make_plan(["a", "a"], ["x", "y"], dict(a="r"), dict(a=1.), dict(a=2))
        with self.assertRaises(ValueError):
            pairs.make_plan(["a", "b"], ["x", "y"], dict(a="r", b="r"), dict(a=0., b=1.), dict(a=2,b=2))

    @staticmethod
    def fixtures():
        rng = np.random.default_rng(52)
        x, dx = rng.normal(size=(2,48,104,2)).astype(np.float32)
        am = rng.random((48,104)) > .2; dm = rng.random((48,104)) > .4
        return (x,am,np.arange(48)/30.,1.6), (dx,dm,np.arange(48)/10.,4.8)

    def test_common_mask_anchor_clock_no_nuisance_shortcut(self):
        a,d = self.fixtures(); p,n = pairs.common_inputs(a,d)
        expected = a[1] & d[1]
        np.testing.assert_array_equal(p[1], expected)
        np.testing.assert_array_equal(n[1], expected)
        np.testing.assert_array_equal(p[2], a[2]); np.testing.assert_array_equal(n[2], a[2])
        self.assertEqual(p[3], a[3]); self.assertEqual(n[3], a[3])
        self.assertTrue((p[0][~expected] == 0).all()); self.assertTrue((n[0][~expected] == 0).all())
        self.assertEqual(pairs.visual.features(p,"nuisance").tobytes(),pairs.visual.features(n,"nuisance").tobytes())
        self.assertFalse(np.array_equal(pairs.visual.features(p,"relation"),pairs.visual.features(n,"relation")))
        self.assertFalse(np.array_equal(pairs.visual.features(p,"raw"),pairs.visual.features(n,"raw")))
        # No mutation of the donor's distinct clock or geometry.
        np.testing.assert_array_equal(d[2],np.arange(48)/10.)

    def test_zero_common_support_is_kept_and_receipt_contains_no_arrays(self):
        a,d=self.fixtures(); a=(a[0],np.zeros_like(a[1]),a[2],a[3])
        plan=[{"anchor":"a","donor":"d"}]
        rec=pairs.equality_receipts(plan,dict(a=a,d=d),dict(a={"sha256":"a"*64},d={"sha256":"d"*64}))
        self.assertEqual(len(rec),1);self.assertEqual(rec[0]["common_visible_points"],0)
        self.assertTrue(rec[0]["nuisance_byte_identical"])
        self.assertTrue(rec[0]["geometry_identical"])
        self.assertFalse(any(isinstance(v,np.ndarray) for v in rec[0].values()))
        p,n=pairs.pair_tensors(plan,dict(a=a,d=d),"nuisance")
        self.assertEqual(p.shape,(1,48,873));self.assertEqual(p.tobytes(),n.tobytes())


if __name__ == "__main__":
    unittest.main()
