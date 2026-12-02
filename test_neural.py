import unittest
import numpy as np
import torch
from neural_models import Retrieval,SequenceRanker,pack,dpp

class NeuralTests(unittest.TestCase):
    def test_padding_and_empty(self):
        seq=pack([[],[0,2]])
        self.assertEqual(seq[1,:2].tolist(),[1,3])
        for k in [1,4]:
            m=Retrieval(5,k=k);out=m(seq)
            self.assertTrue(torch.isfinite(out).all());self.assertEqual(tuple(out.shape),(2,k,32))
    def test_ranker_empty_backward(self):
        m=SequenceRanker(5)
        out=m(pack([[],[0]]),torch.tensor([[1,2],[2,3]]),torch.zeros(2,2,8))
        self.assertTrue(torch.isfinite(out).all());out.sum().backward()
    def test_dpp_duplicates_and_bounds(self):
        v=np.array([[1.,0],[1.,0],[0,1]])
        chosen=dpp(v@v.T,np.ones(3),2)
        self.assertIn(2,chosen);self.assertEqual(len(set(dpp(v@v.T,np.ones(3),10))),3)
        self.assertEqual(dpp(np.zeros((0,0)),np.array([])),[])

if __name__=='__main__':unittest.main()
