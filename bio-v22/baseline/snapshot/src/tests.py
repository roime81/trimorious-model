import tempfile,copy,hashlib,json
from pathlib import Path
import torch,numpy as np
from .model import Config,Model,loss_sum
from .data import prepare,inventory,Stream,sha,atomic_json,MIX,quotas,prefix_signature
from .train import new_run,initial_state,update,save_checkpoint,restore_checkpoint,foundation
from .post import pair,sft,dpo,reference_scores,export_native,load_native,exact_integer,benchmark,compare_scores,cpu_int8_experiment
class ByteFixture:
    # Diagnostic only; never used in official training. No external dependencies.
    def get_vocab_size(self):return 260
    def token_to_id(self,s):return {'<pad>':256,'<bos>':257,'<eos>':258,'<unk>':259}[s]
    def encode(self,s,**kw):return type('Encoded',(),{'ids':list(s.encode())})()
    def encode_batch(self,ss,**kw):return [self.encode(s) for s in ss]
    def decode(self,ids,**kw):return bytes(i for i in ids if i<256).decode(errors='replace')
def run_tests():
    torch.set_num_threads(min(2,torch.get_num_threads())); torch.manual_seed(7)
    c=Config(vocab=260,dim=32,layers=2,heads=4,ff=32,context=128); m=Model(c); m.trails.copy_(torch.tensor([[.3,.1,-.2,.5]]*2)); m.eval()
    x=torch.randint(0,260,(1,12)); y=x.clone(); y[:,6:]=torch.randint(0,260,(1,6)); a=m(x)[0]; b=m(y)[0]
    assert torch.allclose(a[:,:6],b[:,:6],atol=2e-6,rtol=1e-5)
    z=torch.cat([x,y],dim=0); assert torch.allclose(m(z)[0][0],a[0],atol=2e-6,rtol=1e-5)
    print('PASS causal prefix and batch isolation')
    m.train(); m2=copy.deepcopy(m); labels=torch.randint(0,260,x.shape); t=m.trails.clone(); l,s=loss_sum(m,x,labels,False); l.backward(); l2,s2=loss_sum(m2,x,labels,True); l2.backward()
    assert torch.allclose(l,l2) and all(torch.equal(a,b) for a,b in zip(s,s2)); assert torch.equal(m.trails,t) and torch.equal(m2.trails,t)
    for (n,p),(_,q) in zip(m.named_parameters(),m2.named_parameters()):
        assert (p.grad is None)==(q.grad is None),n
        if p.grad is not None: assert torch.allclose(p.grad,q.grad,atol=2e-6,rtol=1e-5),n
    assert m.layers[0].moe.router.gate.weight.grad.abs().sum()>0 and m.layers[0].moe.router.utility_layer.weight.grad.abs().sum()>0
    m.advance(s[0],s[1]); assert not torch.equal(m.trails,t); print('PASS checkpoint gradient/state equivalence, router gradients and trail transition')
    rows=[]; hooks=[]
    for i,layer in enumerate(m.layers):
        for e in layer.moe.experts:hooks.append(e.register_forward_pre_hook(lambda mod,args,i=i:rows.append((i,len(args[0])))))
    m(x)
    for h in hooks:h.remove()
    assert all(sum(n for j,n in rows if j==i)==x.numel() for i in range(c.layers)); print('PASS real sparse expert token rows')
    with torch.device('meta'): full=Model(Config())
    assert full.counts()['total']==1342623744; print('PASS full meta parameter inventory',full.counts())
    with tempfile.TemporaryDirectory() as td:
        root=Path(td); source=root/'test.jsonl'; data=[]
        # Fabricated fixtures are deliberately restricted to this temporary diagnostic path.
        for d in MIX:
            # select deterministic validation examples plus training examples
            got=set(); i=0
            while len(got)<2:
                text=f'fixture {d} sample {i} '+('abcde '*15); h=hashlib.sha256(' '.join(text.split()).encode()).hexdigest(); split=int(h[:8],16)%100==0;i+=1
                if split in got: continue
                got.add(split); data.append(dict(id=f'{d}-{i}',text=text,mix_category=d,source_url='test:fixture',license='test-only',rights_reviewed=True,allow_training=True,allow_tokenized_redistribution=True))
        source.write_text(''.join(json.dumps(r)+'\n' for r in data+[data[0]])); manifest=root/'manifest.json'; atomic_json(manifest,dict(review_complete=True,files=[dict(path=str(source),sha256=sha(source),source_url='test:fixture',license='test-only',rights_reviewed=True,allow_training=True,allow_tokenized_redistribution=True)])); corpus=root/'corpus'; tok=ByteFixture()
        prepare(manifest,tok,'fixture',corpus,batch_docs=2,shard_targets=100,max_batches=1); first=prefix_signature(corpus); prepare(manifest,tok,'fixture',corpus,batch_docs=2,shard_targets=100); assert prefix_signature(corpus,first['max_id'])==first
        inv=inventory(corpus); assert sum(v['documents'] for v in inv.values())==12 and len(inv)==12; print('PASS corpus transactional resume, dedup, held-out split')
        device=torch.device('cpu'); model,opt,scaler=new_run(c,device,'adamw',.001,42,False); state=initial_state(optimizer='adamw',lr=.001,amp=False,horizon=100,warmup=0)
        identity={'run_id':'fixture'}; ckroot=root/'ck'; foundation(model,opt,scaler,state,corpus,40,context=16,tokens_per_update=20,max_steps=1,minutes=1,eval_every=0)
        p,manifest=save_checkpoint(ckroot,model,opt,scaler,state,identity)
        foundation(model,opt,scaler,state,corpus,40,context=16,tokens_per_update=20,max_steps=1,minutes=1,eval_every=0); target=copy.deepcopy(model.state_dict());
        restored,op,sc,sr=restore_checkpoint(p,manifest,device,identity); foundation(restored,op,sc,sr,corpus,40,context=16,tokens_per_update=20,max_steps=1,minutes=1,eval_every=0)
        assert sr['counts']==quotas(40) and sr['tokens']==40 and sr['cursor']==state['cursor']; assert all(torch.equal(t,restored.state_dict()[k]) for k,t in target.items()); print('PASS exact quota and resumed optimizer/weights/cursor equivalence')
        r=[{'prompt':'2+2?','response':'4'}]; st=initial_state('sft','adamw',.001,42,False,1000,0); sft(restored,op,sc,st,tok,r,max_steps=1,context=64); assert st['step']==1
        rr=[{'prompt':'2+3?','chosen':'5','rejected':'9'}]; ref=reference_scores(restored,tok,rr,64,root/'reference.json',{'test':True}); ds=initial_state('dpo','adamw',.001,42,False,1000,0); dpo(restored,op,sc,ds,tok,rr,ref,64,max_steps=1); assert ds['step']==1
        assert exact_integer(' 5 ',5)==1 and exact_integer('5 or 6',5)==0; print('PASS SFT, DPO and deterministic reward')
        tokdir=root/'tok'; tokdir.mkdir(); out=export_native(restored,tokdir,root/'export',Path(__file__).parent,{'test':True},shard_bytes=10000); loaded=load_native(out); restored.eval(); assert torch.equal(loaded(x)[0],restored(x)[0]); print('PASS native safetensors round-trip')
        q,metrics=cpu_int8_experiment(loaded,x); assert np.isfinite(metrics['mean_logit_absolute_error']); print('PASS CPU INT8 experiment',metrics)
    return 'ALL LOCAL SMOKE GATES PASSED (not full-scale GPU or HF verification)'
if __name__=='__main__':print(run_tests())
