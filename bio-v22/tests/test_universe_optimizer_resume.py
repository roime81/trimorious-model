import io,unittest,torch
from candidate.universe_packing import causal_windows,sft_window
from candidate.universe_resume import advance
from candidate.universe_quotas import quotas
class Recovery(unittest.TestCase):
    def test_resume(self):
        torch.set_num_threads(1)
        def init():
            torch.manual_seed(7)
            m=torch.nn.Sequential(torch.nn.Embedding(32,8),torch.nn.Dropout(.2),torch.nn.Linear(8,32))
            return m,torch.optim.AdamW(m.parameters(),lr=.001)
        windows=[next(causal_windows(list(range(11)),10)),sft_window([1,2],[3,4,5],8,6)]*3
        def step(m,o,w):
            x,y,n=w
            o.zero_grad()
            logits=m(torch.tensor([x]))[:,:-1]
            loss=torch.nn.functional.cross_entropy(logits.reshape(-1,32),torch.tensor(y[1:]))
            loss.backward();o.step()
            return loss.item()
        m,o=init()
        baseline=[step(m,o,w) for w in windows]
        a,b=init()
        first=[step(a,b,w) for w in windows[:3]]
        buf=io.BytesIO()
        torch.save({"model":a.state_dict(),"optimizer":b.state_dict(),"rng":torch.get_rng_state(),"cursor":3},buf)
        buf.seek(0);state=torch.load(buf,weights_only=True)
        c,d=init();c.load_state_dict(state["model"]);d.load_state_dict(state["optimizer"]);torch.set_rng_state(state["rng"])
        rest=[step(c,d,w) for w in windows[state["cursor"]:]]
        self.assertEqual(baseline,first+rest)
        for p,q in zip(m.parameters(),c.parameters()):self.assertTrue(torch.equal(p,q))
        for p,q in zip(o.state.values(),d.state.values()):
            for k in p:self.assertTrue(torch.equal(p[k],q[k]))
if __name__=="__main__":unittest.main()
