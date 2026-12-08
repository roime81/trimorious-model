import unittest
import torch
from torch.nn import functional as F
from candidate.configuration_trimorious import TrimoriousBioConfig
from candidate.modeling_trimorious import TrimoriousBioForCausalLM

class LanguageObjectiveTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.m=TrimoriousBioForCausalLM(TrimoriousBioConfig(vocab_size=64,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,intermediate_size=48,max_position_embeddings=24))
    def test_shift_once_and_padding(self):
        x=torch.tensor([[1,4,5,6,0]])
        mask=torch.tensor([[1,1,1,1,0]])
        y=x[:,1:].masked_fill(~mask[:,1:].bool(),-100)
        logits=self.m(x,attention_mask=mask).logits
        expected=F.cross_entropy(logits[:,:-1].reshape(-1,64),y.reshape(-1),ignore_index=-100)
        torch.testing.assert_close(self.m(x,attention_mask=mask,labels=x).loss,expected)
        self.assertEqual(int((y!=-100).sum()),3)
    def test_attention_expert_updates(self):
        for n,p in self.m.named_parameters():
            p.requires_grad_(".router." not in n)
        groups={k:[p for n,p in self.m.named_parameters() if k in n and p.requires_grad] for k in (".attn.",".experts.")}
        before={k:[p.detach().clone() for p in ps] for k,ps in groups.items()}
        trails=self.m.model.trails.clone()
        x=torch.tensor([[1,4,5,6,7,8],[1,9,10,11,12,13]])
        opt=torch.optim.AdamW([p for p in self.m.parameters() if p.requires_grad],lr=0.003,weight_decay=0)
        first=float(self.m(x,labels=x).loss.detach())
        for _ in range(20):
            opt.zero_grad(set_to_none=True)
            loss=self.m(x,labels=x).loss
            loss.backward()
            for ps in groups.values():
                self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in ps))
            opt.step()
        self.assertLess(float(self.m(x,labels=x).loss.detach()),first)
        for k,ps in groups.items():
            self.assertTrue(any(not torch.equal(p,b) for p,b in zip(ps,before[k])))
        self.assertTrue(torch.equal(trails,self.m.model.trails))
        self.assertTrue(all(p.grad is None for n,p in self.m.named_parameters() if ".router." in n))
