import unittest
import numpy as np
from semantic_experiment import quota

class QuotaTests(unittest.TestCase):
    def test_overlap_backfill(self):
        out=quota([np.arange(200),[0,1,2],[2,3,4],[4,5,6]],(50,20,20,10))
        self.assertEqual(len(out),100);self.assertEqual(len(set(out)),100)
    def test_zero_semantic(self):
        out=quota([np.arange(200),[],[],[999]],(60,20,20,0))
        self.assertNotIn(999,out);self.assertEqual(len(out),100)
    def test_budget_and_source(self):
        out=quota([np.arange(200),[300,301],[400,401],[500,501]],(94,2,2,2))
        self.assertEqual(len(out),100);self.assertTrue({300,301,400,401,500,501}.issubset(set(out)))

if __name__=='__main__':unittest.main()
