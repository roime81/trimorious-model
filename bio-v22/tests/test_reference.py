import unittest
import torch
from src.reference import GQA, RMSNorm, Top2MoE

class ReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
    def test_grouped_projection_and_causality(self):
        m=GQA(64,heads=8,kv_heads=2).eval()
        self.assertEqual(m.q.out_features,64)
        self.assertEqual(m.k.out_features,16)
        self.assertEqual(m.v.out_features,16)
        x=torch.randn(2,6,64,requires_grad=True)
        y=m(x)
        self.assertEqual(y.shape,x.shape)
        changed=x.detach().clone()
        changed[:,4:]+=100
        torch.testing.assert_close(y[:,:4],m(changed)[:,:4])
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
    def test_top2_distinct_and_normalized(self):
        m=Top2MoE(32,64,4)
        x=torch.randn(3,5,32,requires_grad=True)
        y,i,w,_=m(x)
        self.assertTrue((i[:,0]!=i[:,1]).all())
        torch.testing.assert_close(w.sum(-1),torch.ones(15))
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
    def test_rmsnorm(self):
        x=torch.randn(2,32)
        y=RMSNorm(32)(x)
        torch.testing.assert_close(y.square().mean(-1),torch.ones(2),atol=1e-5,rtol=1e-5)

if __name__=="__main__":
    unittest.main()
