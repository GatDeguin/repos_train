import pathlib
import sys
import unittest
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/"tools"))
import t51_features as f


class FeatureContracts(unittest.TestCase):
    def source(self, n=31):
        rng = np.random.default_rng(4)
        return rng.normal(size=(n, 104, 2)).astype(np.float32), np.ones((n, 104), bool)

    def test_short_native_clip_does_not_invent_velocity(self):
        x, m = self.source()
        q, receipt = f.sampled_arrays(x, m, 25., len(x)/25.)
        z = f.features(q, "relation")
        duplicates = np.r_[True, np.diff(q[2]) == 0]
        self.assertEqual(receipt["duplicated_intervals"], 17)
        self.assertEqual(receipt["unique_native_frames"], 31)
        self.assertTrue((z[duplicates, 3*104:6*104] == 0).all())
        self.assertTrue(np.isfinite(z).all())

    def test_single_timestamp_has_no_velocity_or_elapsed_signal(self):
        x,m = self.source(1);q,_ = f.sampled_arrays(x,m,1.,1.)
        z = f.features(q,"relation")
        self.assertTrue((z[:,3*104:6*104] == 0).all())
        self.assertTrue((z[:,-3:-1] == 0).all())

    def test_zero_geometry_matches_trained_nuisance(self):
        x,m = self.source(60);m[5:10,33:40] = False
        q,_ = f.sampled_arrays(x,m,30.,2.)
        z = (np.zeros_like(q[0]),q[1],q[2],q[3])
        np.testing.assert_array_equal(f.features(q,"nuisance"),f.features(z,"relation"))
        np.testing.assert_array_equal(f.features(q,"nuisance"),f.features(z,"raw"))

    def test_missing_points_remove_both_position_and_velocity(self):
        x,m=self.source(60);m[:,35]=False
        q,_=f.sampled_arrays(x,m,30.,2.);z=f.features(q,"relation")
        self.assertTrue((z[:,70:72]==0).all())
        self.assertTrue((z[:,3*104+70:3*104+72]==0).all())
        self.assertTrue((z[:,5*104+35]==0).all())

    def test_negative_time_is_rejected(self):
        x,m=self.source(60);q,_=f.sampled_arrays(x,m,30.,2.)
        times=q[2].copy();times[10]=times[9]-.1
        with self.assertRaises(ValueError):f.features((q[0],q[1],times,q[3]),"relation")

    def test_agenda_is_exact_repeatable_and_target_length_aware(self):
        lengths=[2+(i*7)%31 for i in range(131)]
        a=f.bucket_schedule(lengths,51,3,32)
        self.assertEqual(a,f.bucket_schedule(lengths,51,3,32))
        for epoch in a:
            self.assertEqual(sorted(i for batch in epoch for i in batch),list(range(131)))
            for batch in epoch:
                self.assertLessEqual(len(batch),32)
                self.assertEqual([lengths[i] for i in batch],sorted(lengths[i] for i in batch))


if __name__=="__main__":unittest.main()
