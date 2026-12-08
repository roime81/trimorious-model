import tempfile,unittest
from pathlib import Path
import torch
from candidate.configuration_trimorious import TrimoriousBioConfig
from candidate.modeling_trimorious import TrimoriousBioForCausalLM,RMSNorm
from transformers import AutoModelForCausalLM

class IntegratedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.c=TrimoriousBioConfig(vocab_size=64,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,intermediate_size=48,max_position_embeddings=24)
        self.m=TrimoriousBioForCausalLM(self.c)
    def test_real_attention_and_router(self):
        a=self.m.model.layers[0].attn
        self.assertEqual(a.q_proj.weight.shape,(32,32))
        self.assertEqual(a.k_proj.weight.shape,(16,32))
        self.assertEqual(a.v_proj.weight.shape,(16,32))
        self.assertIsInstance(self.m.model.layers[0].ln1,RMSNorm)
        x=torch.tensor([[1,4,5,6,7]])
        self.m.eval()
        prior=self.m.model.trails.clone()
        y,stats=self.m.model(x)
        self.assertEqual(stats[0].sum(-1).tolist(),[10.,10.])
        z=x.clone();z[:,3:]=9
        torch.testing.assert_close(y[:,:3],self.m(z).logits[:,:3])
        self.assertTrue(torch.equal(prior,self.m.model.trails))
        hidden=torch.randn(1,5,32)
        w,idx,*_=self.m.model.layers[0].moe.router(hidden,prior[0])
        self.assertTrue((idx[...,0]!=idx[...,1]).all())
        torch.testing.assert_close(w.sum(-1),torch.ones(1,5))
    def test_backward_and_update(self):
        x=torch.tensor([[1,4,5,6,7]])
        self.m.train()
        opt=torch.optim.AdamW(self.m.parameters(),lr=1e-3)
        loss=self.m(x,labels=x).loss
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.m.parameters() if p.grad is not None))
        with torch.no_grad():
            _,stats=self.m.model(x)
        opt.step()
        self.m.model.advance(stats[0],stats[1])
        self.assertTrue(self.m.model.trails.abs().sum()>0)
        self.m.eval()
        with self.assertRaises(RuntimeError):
            self.m.model.advance(stats[0],stats[1])
    def test_padding_and_native_roundtrip(self):
        self.m.eval()
        x=torch.tensor([[1,4,5]])
        padded=torch.tensor([[0,0,1,4,5]])
        mask=padded.ne(0).long()
        torch.testing.assert_close(self.m(x).logits,self.m(padded,attention_mask=mask).logits[:,-3:],rtol=1e-4,atol=1e-5)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            self.m.config.auto_map={"AutoConfig":"configuration_trimorious.TrimoriousBioConfig","AutoModelForCausalLM":"modeling_trimorious.TrimoriousBioForCausalLM"}
            self.m.save_pretrained(root,safe_serialization=True)
            import shutil
            here=Path(__file__).resolve().parents[1]/"candidate"
            for f in ("configuration_trimorious.py","modeling_trimorious.py"):
                shutil.copy2(here/f,root/f)
            fresh,info=AutoModelForCausalLM.from_pretrained(root,trust_remote_code=True,local_files_only=True,output_loading_info=True)
            for key in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"):
                self.assertFalse(info.get(key),info)
            fresh.eval()
            torch.testing.assert_close(self.m(x).logits,fresh(x).logits)
            result=fresh.generate(x,attention_mask=torch.ones_like(x),token_type_ids=torch.zeros_like(x),max_new_tokens=2,do_sample=False)
            self.assertGreater(result.shape[1],x.shape[1])

    def test_generation_context_guard(self):
        self.m.eval()
        x=torch.ones((1,22),dtype=torch.long)
        y=self.m.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=100,do_sample=False)
        self.assertGreater(y.shape[1],22)
        self.assertLessEqual(y.shape[1],24)
        with self.assertRaisesRegex(ValueError,"context"):
            self.m.generate(torch.ones((1,24),dtype=torch.long),max_new_tokens=1)
        with self.assertRaisesRegex(ValueError,"Minimum"):
            self.m.generate(x,max_new_tokens=100,min_new_tokens=3)
