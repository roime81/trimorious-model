import unittest,io,torch
from candidate.configuration_trimorious import TrimoriousBioConfig
from candidate.modeling_trimorious import TrimoriousBioForCausalLM
from candidate.language_adaptation import install_adapters
from candidate.universe_packing import causal_windows,sft_window,interleave
from candidate.universe_resume import advance
from candidate.universe_quotas import quotas
class ActualModelResume(unittest.TestCase):
    def run_cycle(self,interrupt):
        torch.set_num_threads(1);torch.manual_seed(7)
        def model():
            m=TrimoriousBioForCausalLM(TrimoriousBioConfig(vocab_size=64,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,intermediate_size=48,max_position_embeddings=24))
            install_adapters(m,rank=4,alpha=8)
            return m
        m=model();opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=1e-4)
        limits=quotas(20);counts=dict.fromkeys(limits,0)
        streams={k:list(causal_windows(list(range(1,22)),8)) if k in ("language","science") else [sft_window([1,2],[3,4,5],8,6)] for k in limits}
        weights={"language":12,"science":5,"instruction":2,"math":1}
        windows=list(interleave(streams,weights));losses=[];cursor=0
        for i,(k,w) in enumerate(windows):
            if counts[k]==limits[k]:continue
            (x,y,n),next_cursor=advance(i,0,w,limits[k]-counts[k])
            opt.zero_grad();loss=m(input_ids=torch.tensor([x]),labels=torch.tensor([y]),use_cache=False).loss
            self.assertTrue(torch.isfinite(loss));loss.backward()
            norm=torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.0,error_if_nonfinite=True)
            self.assertGreater(float(norm),0);opt.step();counts[k]+=n;cursor=i+1;losses.append(float(loss.detach()))
            if interrupt and len(losses)==2:
                b=io.BytesIO();torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),counts=counts,cursor=cursor,rng=torch.get_rng_state()),b);b.seek(0)
                s=torch.load(b,weights_only=True);m=model();m.load_state_dict(s["model"]);opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=1e-4);opt.load_state_dict(s["optimizer"]);counts=s["counts"];cursor=s["cursor"];torch.set_rng_state(s["rng"])
        self.assertEqual(counts,limits)
        return losses,m.state_dict(),opt.state_dict()
    def test_resume(self):
        a,b,c=self.run_cycle(False);x,y,z=self.run_cycle(True)
        self.assertEqual(a,x)
        for k in b:torch.testing.assert_close(b[k],y[k],rtol=0,atol=0)
        for k in c["state"]:
            for j in c["state"][k]:torch.testing.assert_close(c["state"][k][j],z["state"][k][j],rtol=0,atol=0)
