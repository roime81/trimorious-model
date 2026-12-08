import unittest
import torch
from candidate.configuration_trimorious import TrimoriousBioConfig
from candidate.modeling_trimorious import TrimoriousBioForCausalLM
from candidate.language_adaptation import install_adapters,merge_adapters,LowRankLinear

class AdaptationTests(unittest.TestCase):
    def test_adaptation(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        m=TrimoriousBioForCausalLM(TrimoriousBioConfig(vocab_size=64,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,intermediate_size=48,max_position_embeddings=24))
        x=torch.tensor([[1,4,5,6,7,8]])
        before=m(x).logits.detach()
        info=install_adapters(m,rank=4,alpha=8)
        self.assertGreater(info["trainable"],0)
        self.assertLess(info["trainable"],info["total"])
        torch.testing.assert_close(m(x).logits,before)
        frozen={n:p.detach().clone() for n,p in m.named_parameters() if not p.requires_grad}
        opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.01)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            m(x,labels=x).loss.backward()
            for group in (".attn.",".experts."):
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for n,p in m.named_parameters() if group in n and p.requires_grad))
            opt.step()
        for n,p in m.named_parameters():
            if n in frozen:self.assertTrue(torch.equal(p,frozen[n]))
        after=m(x).logits.detach()
        merge_adapters(m)
        self.assertFalse(any(isinstance(a,LowRankLinear) for a in m.modules()))
        torch.testing.assert_close(m(x).logits,after,atol=1e-5,rtol=1e-4)

    def test_lexical_recovery_and_export(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        m=TrimoriousBioForCausalLM(TrimoriousBioConfig(vocab_size=64,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,intermediate_size=48,max_position_embeddings=24))
        x=torch.tensor([[1,4,5,6,7,2]])
        before=m(x).logits.detach()
        info=install_adapters(m,rank=4,alpha=8,train_token_interfaces=True)
        self.assertEqual(set(info["token_interfaces"]),{"model.embeddings.weight","model.lm_head.weight"})
        torch.testing.assert_close(m(x).logits,before)
        lexical=[m.get_input_embeddings().weight,m.get_output_embeddings().weight]
        original=[p.detach().clone() for p in lexical]
        opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.01,weight_decay=0)
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            m(x,labels=x).loss.backward()
            for p in lexical:
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum()>0)
            opt.step()
        self.assertTrue(all(not torch.equal(p,b) for p,b in zip(lexical,original)))
        self.assertFalse(any(p.requires_grad for n,p in m.named_parameters() if ".router." in n))
        after=m(x).logits.detach()
        merge_adapters(m)
        torch.testing.assert_close(m(x).logits,after,atol=1e-5,rtol=1e-4)
