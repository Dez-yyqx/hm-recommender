import unittest
import numpy as np
import pandas as pd
from experiment import top, metrics, build

class EvaluationTests(unittest.TestCase):
    def test_largest_and_bounds(self):
        self.assertEqual(top(np.array([1.,5.,2.]),2).tolist(),[1,2])
        self.assertEqual(len(top(np.array([1.]),10)),1)
        self.assertEqual(len(top(np.array([]),10)),0)
    def test_ranking_metric(self):
        recall, ndcg=metrics([3,2,1],{3,1})
        self.assertEqual(recall,1)
        self.assertAlmostEqual(ndcg,1.5/(1+1/np.log2(3)))
    def test_miss(self):
        self.assertEqual(metrics([1,2],{4}),(0.,0.))
    def test_future_transactions_do_not_change_history(self):
        past=pd.DataFrame({'customer_id':['u','u'],'iid':[0,1],'t_dat':['2020-09-01','2020-09-02']})
        future=pd.DataFrame({'customer_id':['u'],'iid':[2],'t_dat':['2020-09-10']})
        a=build(past,'2020-09-09',3)
        b=build(pd.concat([past,future]),'2020-09-09',3)
        np.testing.assert_allclose(a[0].toarray(),b[0].toarray())
        np.testing.assert_allclose(a[1],b[1])
        self.assertEqual(a[2],b[2])

if __name__=='__main__': unittest.main()
