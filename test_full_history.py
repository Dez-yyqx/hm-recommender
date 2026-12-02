import unittest
import numpy as np
from full_history_experiment import evaluate,merge

class MetricTests(unittest.TestCase):
    def test_map_multiple_targets(self):
        self.assertAlmostEqual(evaluate([1,9,2],{1,2})['map12'],(1+2/3)/2)
    def test_map_denominator_cap(self):
        self.assertEqual(evaluate(list(range(12)),set(range(20)))['map12'],1)
    def test_reject_duplicates(self):
        with self.assertRaises(ValueError):evaluate([1,1],{1})
    def test_recall_curve_monotone(self):
        ids=merge([np.arange(2000),[3000],[],[],[],[]],1000)
        self.assertEqual(len(set(ids)),1000)
        values=[evaluate(ids[:k],{1,500,999})['recall'] for k in [100,300,500,1000]]
        self.assertEqual(values,sorted(values))
if __name__=='__main__':unittest.main()
