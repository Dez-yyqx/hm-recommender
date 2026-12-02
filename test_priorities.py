import unittest
import numpy as np
import torch
from priority_experiments import recall_policy,ci
from priority_neural import AttributeTower

class PriorityTests(unittest.TestCase):
    def test_cold_fallback(self):
        r={'popular':np.arange(1000),'recent_repeat':np.array([1999]),'cold':'true_cold'}
        np.testing.assert_equal(recall_policy(r,100,'segmented'),np.arange(100))
    def test_recent_unique_budget(self):
        r={'popular':np.arange(1000),'recent_repeat':np.array([0,999,1999]),'cold':'recent_active'}
        ids=recall_policy(r,100,'recent20');self.assertEqual(len(set(ids)),100);self.assertIn(1999,ids)
    def test_paired_zero(self):self.assertEqual(ci([1,0],[1,0])['delta'],0)
    def test_attribute_empty(self):
        for gru in [False,True]:
            m=AttributeTower(3,np.zeros((3,384),np.float32),np.array([0,1,1]),True,gru)
            out=m(torch.zeros((2,50),dtype=torch.long),torch.zeros(2,50))
            self.assertTrue(torch.isfinite(out).all());self.assertEqual(float(out.abs().sum()),0)
if __name__=='__main__':unittest.main()
