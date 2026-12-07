import os,random,time,copy,math,json,uuid
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from .model import Config,Model,loss_sum
from .data import MIX,TARGET,quotas,Stream,atomic_json,sha,prefix_signature,inventory

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
def restore_rng(s):
    random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch'])
    if torch.cuda.is_available() and s['cuda']: torch.cuda.set_rng_state_all(s['cuda'])
def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)
def make_optimizer(model,kind,lr):
    if kind=='sgd': return torch.optim.SGD(model.parameters(),lr=lr)
    if kind=='adamw': return torch.optim.AdamW(model.parameters(),lr=lr,foreach=False)
    if kind=='adamw8bit':
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(model.parameters(),lr=lr)
    raise ValueError(kind)
def schedule(tokens,lr,horizon,warmup):
    if tokens<warmup: return lr*max(0.01,tokens/max(1,warmup))
    frac=min(1,max(0,(tokens-warmup)/max(1,horizon-warmup)))
    return lr*(.1+.9*(1+math.cos(math.pi*frac))/2)

def new_run(c,device,optimizer='sgd',lr=.01,seed=42,amp=True):
    seed_all(seed); model=Model(c).to(device); opt=make_optimizer(model,optimizer,lr)
    scaler=torch.amp.GradScaler('cuda',enabled=amp and device.type=='cuda')
    return model,opt,scaler

def save_checkpoint(root,model,opt,scaler,state,identity):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    # Unique immutable filenames, never overwrite prior milestone.
    name=f"{state['phase']}-{state['step']:09d}-{state['tokens']:012d}-{uuid.uuid4().hex[:8]}.pt"; p=root/name; tmp=p.with_suffix('.tmp')
    payload=dict(schema=2,config=asdict(model.c),model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),state=copy.deepcopy(state),identity=identity,rng=rng_state())
    with tmp.open('wb') as f: torch.save(payload,f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p); manifest=dict(file=name,sha256=sha(p),bytes=p.stat().st_size,step=state['step'],tokens=state['tokens'],phase=state['phase'],identity=identity)
    atomic_json(root/'latest_checkpoint.json',manifest); return p,manifest

def restore_checkpoint(p,manifest,device,identity):
    p=Path(p)
    if sha(p)!=manifest['sha256'] or p.stat().st_size!=manifest['bytes']: raise IOError('Checkpoint integrity failure')
    # Only load trusted, own private checkpoints (pickle contains RNG/optimizer metadata).
    ck=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
    if ck['schema']!=2 or ck['identity']!=identity: raise ValueError('Incompatible checkpoint lineage')
    s=ck['state']; model,opt,scaler=new_run(Config(**ck['config']),device,s['optimizer'],s['lr'],s['seed'],s['amp'])
    model.load_state_dict(ck['model'],strict=True); opt.load_state_dict(ck['optimizer']); scaler.load_state_dict(ck['scaler']); restore_rng(ck['rng'])
    return model,opt,scaler,s

def initial_state(phase='foundation',optimizer='sgd',lr=.01,seed=42,amp=True,horizon=TARGET,warmup=100_000):
    return dict(phase=phase,optimizer=optimizer,lr=lr,seed=seed,amp=amp,horizon=horizon,warmup=warmup,step=0,tokens=0,counts={k:0 for k in MIX},cursor={k:[0,0] for k in MIX},history=[],corpus_prefix=None)

def update(model,opt,scaler,batches,state,ckpt=True,clip=1.):
    device=next(model.parameters()).device; amp=state['amp'] and device.type=='cuda'; model.train(); opt.zero_grad(set_to_none=True)
    total=sum(int((y!=-100).sum()) for _,y in batches)
    if total<=0: raise ValueError('No valid targets')
    counts=torch.zeros_like(model.trails); rewards=torch.zeros_like(counts); entropy=torch.zeros(model.c.layers,device=device); loss_value=0.
    lr=schedule(state['tokens']+total,state['lr'],state['horizon'],state['warmup'])
    for g in opt.param_groups: g['lr']=lr
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    sync(device); start=time.perf_counter()
    for x,y in batches:
        x=torch.as_tensor(x,device=device,dtype=torch.long).reshape(1,-1); y=torch.as_tensor(y,device=device,dtype=torch.long).reshape(1,-1)
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp): loss,stats=loss_sum(model,x,y,ckpt)
        scaler.scale(loss/total).backward(); loss_value+=float(loss.detach()); counts+=stats[0]; rewards+=stats[1]; entropy+=stats[2]
    scaler.unscale_(opt); norm=torch.nn.utils.clip_grad_norm_(model.parameters(),clip,foreach=False)
    good=bool(torch.isfinite(norm)) and math.isfinite(loss_value)
    if good: scaler.step(opt)
    scaler.update(); opt.zero_grad(set_to_none=True)
    if not good: raise FloatingPointError('Nonfinite gradient/loss: no optimizer or corpus cursor commit; resume last verified checkpoint')
    model.advance(counts,rewards); sync(device); elapsed=time.perf_counter()-start
    n=counts.sum(-1).clamp_min(1); frac=counts/n[:,None]
    metrics=dict(loss=loss_value/total,grad_norm=float(norm),lr=lr,targets=total,seconds=elapsed,tps=total/max(elapsed,1e-9),entropy=float((entropy/n).mean()),expert_fraction=frac.cpu().tolist(),allocated_gib=torch.cuda.max_memory_allocated(device)/2**30 if device.type=='cuda' else None,reserved_gib=torch.cuda.max_memory_reserved(device)/2**30 if device.type=='cuda' else None)
    return metrics

@torch.no_grad()
def evaluate(model,root,context=512,per_domain=4):
    model.eval(); device=next(model.parameters()).device; stream=Stream(root,'validation'); rows={}
    try:
        for d in MIX:
            count=0; total=0.
            for _ in range(per_domain):
                try: x,y=stream.take(d,context,stream.state)
                except EOFError: break
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                    loss,_=loss_sum(model,torch.tensor(x,device=device)[None],torch.tensor(y,device=device)[None])
                count+=len(y); total+=float(loss)
            rows[d]=dict(targets=count,loss=total/count if count else None)
    finally: stream.close()
    n=sum(r['targets'] for r in rows.values()); loss=sum(r['targets']*r['loss'] for r in rows.values() if r['targets'])/n if n else None
    return dict(domains=rows,loss=loss,perplexity=math.exp(min(100,loss)) if loss is not None else None,targets=n)

def foundation(model,opt,scaler,state,root,goal,context=512,tokens_per_update=2048,max_steps=100,minutes=60,save_every_minutes=30,on_save=None,eval_every=100,ckpt=True,log_path=None,mix=MIX):
    assert state['phase'] in ('foundation','science') and state['tokens']<=goal<=state['horizon']
    assert 0<context<=model.c.context and tokens_per_update>0 and max_steps>=0
    if state['corpus_prefix'] and prefix_signature(root,state['corpus_prefix']['max_id'])!=state['corpus_prefix']: raise ValueError('Existing corpus prefix changed; refusing unsafe resume')
    prefix=prefix_signature(root); target=quotas(goal,mix); inv=inventory(root)
    for d in MIX:
        if state['counts'][d]>target[d]: raise ValueError('Goal must not decrease domain quota')
        if inv.get(d+'/train',{}).get('targets',0)<target[d]: raise ValueError(f'Insufficient actual {d} corpus for milestone: {inv.get(d+"/train",{})} < {target[d]}')
        if not inv.get(d+'/validation',{}).get('targets',0): raise ValueError(f'Missing held-out {d} validation data')
    stream=Stream(root); begin=time.monotonic(); last_save=begin; done=0; last_saved_step=None
    try:
        while state['tokens']<goal and (not max_steps or done<max_steps) and time.monotonic()-begin<minutes*60:
            cursor=copy.deepcopy(state['cursor']); c=state['counts'].copy(); batches=[]; n=0
            while n<tokens_per_update and sum(c.values())<goal:
                choices=[d for d in MIX if c[d]<target[d]]
                d=min(choices,key=lambda k:c[k]/max(1,target[k]))
                size=min(context,tokens_per_update-n,target[d]-c[d]); x,y=stream.take(d,size,cursor)
                batches.append((x,y)); c[d]+=len(y); n+=len(y)
            metrics=update(model,opt,scaler,batches,state,ckpt); state.update(cursor=cursor,counts=c,tokens=state['tokens']+n,step=state['step']+1,corpus_prefix=prefix)
            done+=1; metrics.update(step=state['step'],tokens=state['tokens']); state['history'].append(metrics); state['history']=state['history'][-256:]
            if log_path:
                with open(log_path,'a') as f: f.write(json.dumps(metrics)+'\n')
            print(json.dumps({k:v for k,v in metrics.items() if k!='expert_fraction'}),flush=True)
            if eval_every and state['step']%eval_every==0: metrics['validation']=evaluate(model,root,context)
            if on_save and (time.monotonic()-last_save>=save_every_minutes*60 or state['tokens']==goal): on_save(); last_save=time.monotonic(); last_saved_step=state['step']
        if on_save and done and last_saved_step!=state['step']: on_save()
    finally: stream.close()
    return state
