"""Meaningful synthetic gates for the anatomical masking intervention."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from t49c_proxy_audit import proxy_indices, mask_hidden_proxies


class AnatomicalProxyMask(unittest.TestCase):
    def windows(self):
        # Distinct values reveal collateral mutation; both source hand slots.
        x = np.arange(10*24*104*2, dtype=np.float32).reshape(10,24,104,2) + 1
        m = np.ones((10,24,104), dtype=bool)
        start = np.arange(10, dtype=np.int64)%5 + 5
        for d, a in enumerate(start):
            j=21*(d//5)+1+4*(d%5)
            x[d,a:a+6,j:j+4]=0; m[d,a:a+6,j:j+4]=False
            x[d,a+6:]=0; m[d,a+6:]=False
        return x,m,np.arange(10),start

    def test_canonical_mapping_keeps_source_hand_slots_separate(self):
        expected={0:(63,),1:(61,),2:(),3:(),4:(59,),
                  5:(64,),6:(62,),7:(),8:(),9:(60,)}
        self.assertEqual({d:proxy_indices(d) for d in range(10)}, expected)
        for d in range(10):
            self.assertEqual(proxy_indices(d,'same_hand_all'),
                             (59,61,63) if d<5 else (60,62,64))

    def test_target_and_proxy_hidden_with_exact_other_context_preservation(self):
        for policy in ('target_homologue','same_hand_all'):
            x,m,digits,starts=self.windows(); xb=x.copy(); mb=m.copy()
            xx,mm,receipts=mask_hidden_proxies(x,m,digits,starts,policy=policy)
            np.testing.assert_array_equal(x,xb);np.testing.assert_array_equal(m,mb)
            for d,a in enumerate(starts):
                expected_x=x[d].copy();expected_m=m[d].copy()
                for p in proxy_indices(d,policy):
                    expected_x[a:a+6,p]=0;expected_m[a:a+6,p]=False
                np.testing.assert_array_equal(xx[d],expected_x)
                np.testing.assert_array_equal(mm[d],expected_m)
                j=21*(d//5)+1+4*(d%5)
                self.assertFalse(mm[d,a:a+6,j:j+4].any())
                self.assertEqual(receipts[d]['observed_proxy_steps_removed'],6*len(proxy_indices(d,policy)))
                # Target wrist remains observed, as in the original contract.
                self.assertTrue(mm[d,a:a+6,21*(d//5)].all())

    def test_middle_and_ring_are_identical_negative_controls(self):
        x,m,digits,starts=self.windows()
        xx,mm,_=mask_hidden_proxies(x,m,digits,starts)
        for d in (2,3,7,8):
            np.testing.assert_array_equal(xx[d],x[d])
            np.testing.assert_array_equal(mm[d],m[d])

    def test_already_missing_proxies_are_not_counted_as_exposed(self):
        x,m,digits,starts=self.windows()
        for d,a in enumerate(starts):
            for p in proxy_indices(d):x[d,a:a+6,p]=0;m[d,a:a+6,p]=False
        _,_,receipts=mask_hidden_proxies(x,m,digits,starts)
        self.assertEqual(sum(r['observed_proxy_steps_removed'] for r in receipts),0)
        self.assertFalse(any(r['mask_changed'] for r in receipts))

    def test_refuses_a_visible_target_or_future(self):
        x,m,digits,starts=self.windows(); m[0,starts[0],1]=True
        with self.assertRaisesRegex(ValueError,'target digit'):
            mask_hidden_proxies(x,m,digits,starts)
        x,m,digits,starts=self.windows();m[0,-1,0]=True
        with self.assertRaisesRegex(ValueError,'post-gap'):
            mask_hidden_proxies(x,m,digits,starts)


if __name__=='__main__':unittest.main()
