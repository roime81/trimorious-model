"""Explicit optional post-training stages, frozen reference, evaluation and native export."""
from pathlib import Path
from dataclasses import asdict
import json,math,random,hashlib,time,copy,re
import numpy as np
import torch
import torch.nn.functional as F
from .model import Model,Config,generate,loss_sum
from .train import update,schedule,sync
from .data import sha,atomic_json,load_json

def reviewed_examples(path,kind):
    rows=[]; seen=set()
    with open(path,encoding='utf8') as f:
        for line in f:
            r=json.loads(line)
            if r.get('rights_reviewed') is not True or r.get('allow_training') is not True or not r.get('license') or not r.get('source_url'): raise ValueError('Post-training example requires approved provenance')
            fields=['prompt','response'] if kind=='sft' else ['prompt','chosen','rejected']
            if not all(isinstance(r.get(k),str) and r[k].strip() for k in fields): raise ValueError('Malformed example')
            if kind=='dpo' and r['chosen']==r['rejected']: raise ValueError('Identical preference pair')
            h=hashlib.sha256(r['prompt'].strip().encode()).hexdigest()
            if h in seen: raise ValueError('Duplicate prompt; deduplicate first')
            seen.add(h); rows.append(r)
    if not rows: raise ValueError('Empty examples')
    return rows

def pair(tok,prompt,response,context):
    prefix=[tok.token_to_id('<bos>')]+tok.encode('User: '+prompt+'\nAssistant: ',add_special_tokens=False).ids
    tail=tok.encode(response,add_special_tokens=False).ids+[tok.token_to_id('<eos>')]
    if len(prefix)+len(tail)-1>context: raise ValueError('Example exceeds context; curate it instead of silent truncation')
    ids=prefix+tail; x=np.array(ids[:-1],dtype=np.int64); y=np.array(ids[1:],dtype=np.int64); y[:len(prefix)-1]=-100
    return x,y

def sft(model,opt,scaler,state,tok,rows,max_steps=100,context=512,on_save=None):
    n=min(max_steps,len(rows)-state['step'])
    for _ in range(n):
        r=rows[state['step']]; x,y=pair(tok,r['prompt'],r['response'],context)
        m=update(model,opt,scaler,[(x,y)],state,True); state['step']+=1; state['tokens']+=m['targets']; state['history'].append(m); state['history']=state['history'][-256:]; print('SFT',state['step'],m['loss'],flush=True)
        if on_save and state['step']%10==0: on_save()
    if n and on_save: on_save()
    return state

def seq_logp(model,x,y,ckpt=False):
    device=next(model.parameters()).device; x=torch.as_tensor(x,device=device)[None]; y=torch.as_tensor(y,device=device)[None]
    with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
        loss,stats=loss_sum(model,x,y,ckpt)
    return -loss,stats

@torch.no_grad()
def reference_scores(model,tok,rows,context,path,identity):
    # Run on the frozen SFT parent before DPO updates; no second 1.34B model resident on GPU.
    p=Path(path)
    if p.exists():
        data=load_json(p)
        if data['identity']!=identity: raise ValueError('Reference cache mismatch')
        return data['scores']
    model.eval(); scores=[]
    for r in rows:
        a,b=[pair(tok,r['prompt'],r[k],context) for k in ('chosen','rejected')]
        scores.append([float(seq_logp(model,*a)[0]),float(seq_logp(model,*b)[0])])
    atomic_json(p,dict(identity=identity,scores=scores)); return scores

def objective_step(model,opt,scaler,state,terms,targets):
    # terms() returns differentiable objective and detached routing stats, evaluated inside the update.
    model.train(); opt.zero_grad(set_to_none=True)
    lr=schedule(state['tokens']+targets,state['lr'],state['horizon'],state['warmup'])
    for g in opt.param_groups:g['lr']=lr
    loss,stats=terms(); scaler.scale(loss).backward(); scaler.unscale_(opt)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False)
    good=bool(torch.isfinite(norm)) and bool(torch.isfinite(loss))
    if good: scaler.step(opt)
    scaler.update(); opt.zero_grad(set_to_none=True)
    if not good: raise FloatingPointError('Nonfinite post-training gradient; no state commit')
    model.advance(sum(s[0] for s in stats),sum(s[1] for s in stats)); state['step']+=1; state['tokens']+=targets
    m=dict(step=state['step'],tokens=state['tokens'],loss=float(loss.detach()),grad_norm=float(norm)); state['history'].append(m); state['history']=state['history'][-256:]; return m

def dpo(model,opt,scaler,state,tok,rows,reference,context=512,beta=.1,max_steps=100,on_save=None):
    n=min(max_steps,len(rows)-state['step'])
    for _ in range(n):
        i=state['step']; r=rows[i]; a,b=[pair(tok,r['prompt'],r[k],context) for k in ('chosen','rejected')]
        def terms():
            pa,sa=seq_logp(model,*a,True); pb,sb=seq_logp(model,*b,True)
            return -F.logsigmoid(beta*((pa-pb)-(reference[i][0]-reference[i][1]))),[sa,sb]
        m=objective_step(model,opt,scaler,state,terms,int((a[1]!=-100).sum()+(b[1]!=-100).sum())); print('DPO',m,flush=True)
        if on_save and state['step']%10==0:on_save()
    if n and on_save:on_save()
    return state

def exact_integer(text,answer):
    # Deterministic narrow reward; not a proof verifier for open scientific questions.
    m=re.fullmatch(r'\s*([+-]?\d+)\s*',text)
    return float(m is not None and int(m.group(1))==answer)
def arithmetic_problem(seed,step,lo=10,hi=999):
    r=random.Random(seed+step*7919); a,b=r.randint(lo,hi),r.randint(lo,hi)
    return f'Calculate {a} + {b}. Return only the integer.',a+b

def rl(model,opt,scaler,state,tok,max_steps=10,group=4,max_new=16,on_save=None):
    # On-policy REINFORCE with leave-one-out baseline; no claim of PPO/GRPO.
    assert group>=2
    device=next(model.parameters()).device
    for _ in range(max_steps):
        prompt,answer=arithmetic_problem(state['seed'],state['step']); prefix=[tok.token_to_id('<bos>')]+tok.encode('User: '+prompt+'\nAssistant: ',add_special_tokens=False).ids
        completions=[generate(model,prefix,max_new,1.,tok.token_to_id('<eos>')) for j in range(group)]
        if not all(completions): raise ValueError('Context exhausted')
        rewards=[exact_integer(tok.decode(c),answer) for c in completions]; adv=[r-(sum(rewards)-r)/(group-1) for r in rewards]
        batches=[]
        for c in completions:
            a=prefix+c; y=np.asarray(a[1:],dtype=np.int64); y[:len(prefix)-1]=-100; batches.append((np.asarray(a[:-1],dtype=np.int64),y))
        def terms():
            logps=[]; stats=[]
            for a,b in batches:
                lp,s=seq_logp(model,a,b,True); logps.append(lp);stats.append(s)
            return -(torch.stack(logps)*torch.tensor(adv,device=device)).mean(),stats
        # No useful policy gradient if all rewards equal. Record and stop rather than burn GPU or fabricate improvement.
        if not any(adv): print('RL stopped: no reward variation; improve SFT or use easier verified problems',rewards); break
        m=objective_step(model,opt,scaler,state,terms,sum(len(c) for c in completions)); m['reward']=sum(rewards)/group; print('RL',m,flush=True)
        if on_save:on_save()
    return state

@torch.no_grad()
def benchmark(model,tok,questions):
    # Frozen JSONL prompt/answer items. Exact string or integer matching only.
    rows=[]
    for q in questions:
        prefix=[tok.token_to_id('<bos>')]+tok.encode('User: '+q['prompt']+'\nAssistant: ',add_special_tokens=False).ids
        t=time.perf_counter(); pred=tok.decode(generate(model,prefix,q.get('max_new',32),0.,tok.token_to_id('<eos>'))).strip(); sync(next(model.parameters()).device)
        score=exact_integer(pred,q['answer']) if isinstance(q['answer'],int) else float(pred==str(q['answer']).strip())
        rows.append(dict(id=q['id'],domain=q.get('domain','unknown'),prediction=pred,score=score,seconds=time.perf_counter()-t))
    if not rows: raise ValueError('Empty benchmark')
    return dict(score=sum(r['score'] for r in rows)/len(rows),n=len(rows),rows=rows)

def compare_scores(candidate,baseline):
    a={r['id']:r['score'] for r in candidate['rows']}; b={r['id']:r['score'] for r in baseline['rows']}
    if not a or a.keys()!=b.keys(): raise ValueError('Benchmarks must have identical question IDs and protocol')
    x=sum(a.values())/len(a); y=sum(b.values())/len(b)
    return dict(candidate=x,baseline=y,absolute=x-y,relative=(x-y)/y if y else None)

def export_native(model,tokdir,out,source_dir,metadata,shard_bytes=512*2**20):
    from safetensors.torch import save_file
    import shutil
    out=Path(out); out.mkdir(parents=True,exist_ok=False); weight_map={}; group={}; size=0; number=0
    def flush():
        nonlocal group,size,number
        if not group:return
        number+=1; name=f'model-{number:05d}.safetensors'; save_file(group,str(out/name))
        weight_map.update({k:name for k in group});group={};size=0
    for key,t in model.state_dict().items():
        n=t.numel()*t.element_size()
        if size and size+n>shard_bytes:flush()
        group[key]=t.detach().cpu().contiguous();size+=n
    flush();atomic_json(out/'model.safetensors.index.json',{'weight_map':weight_map});atomic_json(out/'config.json',asdict(model.c));atomic_json(out/'training_metadata.json',metadata)
    for p in Path(tokdir).glob('*'):
        if p.is_file() and p.name in ('tokenizer.json','vocab.json','merges.txt','tokenizer_config.json','special_tokens_map.json'):shutil.copyfile(p,out/p.name)
    shutil.copyfile(Path(source_dir)/'model.py',out/'model.py')
    (out/'README.md').write_text('# Trimorious 2.2 BIO C2 — development snapshot\n\nNative PyTorch model; not AutoModel-compatible. Use model.py and load_native in post.py from the source repository. See training_metadata.json for actual completed tokens and evaluation. Not a final pretrained release unless explicitly validated.\n')
    atomic_json(out/'checksums.json',{p.name:sha(p) for p in out.iterdir() if p.is_file()})
    return out

def load_native(path,device='cpu'):
    from safetensors.torch import load_file
    path=Path(path); checks=load_json(path/'checksums.json')
    for name,h in checks.items():
        if sha(path/name)!=h:raise IOError('Artifact checksum mismatch '+name)
    model=Model(Config(**load_json(path/'config.json'))); idx=load_json(path/'model.safetensors.index.json')['weight_map']; missing=set(model.state_dict())
    for name in sorted(set(idx.values())):
        weights=load_file(str(path/name)); model.load_state_dict(weights,strict=False); missing-=weights.keys()
    if missing:raise ValueError('Missing tensors: '+str(missing))
    return model.to(device).eval()

def cpu_int8_experiment(model,example):
    # Optional CPU inference only; retain unquantized model as source of truth.
    import io
    model=model.cpu().eval(); q=torch.ao.quantization.quantize_dynamic(model,{torch.nn.Linear},dtype=torch.qint8,inplace=False)
    with torch.no_grad():
        a=model(example)[0]; b=q(example)[0]; error=float((a-b).abs().mean())
    def size(m):
        stream=io.BytesIO(); torch.save(m.state_dict(),stream);return stream.tell()
    return q,dict(fp32_bytes=size(model),int8_bytes=size(q),mean_logit_absolute_error=error)

def retrieve_approved(manifest,query,limit=5,max_docs=2000):
    # Lightweight, source-cited local retrieval experiment; never added to training score.
    from .data import source_manifest,reviewed_record
    from sklearn.feature_extraction.text import TfidfVectorizer
    docs=[]; metadata=[]
    for p,r,_ in source_manifest(manifest):
        with p.open('rb') as stream:
            for line in stream:
                text,m=reviewed_record(line,r)
                if m['mix_category'] not in ('scientific_literature','mathematics','engineering') or m['split']!='train':continue
                docs.append(text[:16000]); metadata.append(m)
                if len(docs)>=max_docs:break
        if len(docs)>=max_docs:break
    if not docs:raise ValueError('No approved scientific retrieval documents')
    vec=TfidfVectorizer(ngram_range=(1,2),max_features=100000); mat=vec.fit_transform(docs); scores=(mat@vec.transform([query]).T).toarray().ravel(); ids=np.argsort(-scores)[:limit]
    return [dict(source_url=metadata[i]['source_url'],id=metadata[i]['id'],score=float(scores[i]),excerpt=docs[i][:1500]) for i in ids if scores[i]>0]
