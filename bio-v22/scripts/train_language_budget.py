"""GPU adaptation runner. Requires reviewed corpus; never publishes weights."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from candidate.language_adaptation import install_adapters
from candidate.universe_packing import causal_windows,sft_window,interleave
from candidate.universe_resume import advance
from candidate.universe_quotas import quotas,remaining,require_capacity
from train_language_smoke import REPO,REV,TOKENIZER_SHA256,load_verified_tokenizer
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--corpus",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--targets",type=int,default=9000000)
    p.add_argument("--seq",type=int,default=256)
    p.add_argument("--minutes",type=int,default=90)
    p.add_argument("--rank",type=int,default=8)
    p.add_argument("--train-token-interfaces",action="store_true",help="Also update the migrated embeddings and LM head; requires additional GPU memory.")
    a=p.parse_args()
    if not 1<=a.targets<=9000000 or not 32<=a.seq<=512 or not 1<=a.minutes<=720 or a.rank not in (4,8,16):raise ValueError("Invalid budget")
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    torch.manual_seed(7);torch.cuda.manual_seed_all(7)
    manifest_bytes=(a.corpus/"manifest.json").read_bytes()
    manifest=json.loads(manifest_bytes)
    approved={r["sha256"]:r for r in manifest["records"]}
    if len(approved)!=len(manifest["records"]):raise ValueError("Duplicate manifest records")
    seen=set()
    with (a.corpus/"documents.jsonl").open() as f:
        for line in f:
            r=json.loads(line);h=hashlib.sha256(r["text"].encode()).hexdigest()
            if h in seen or h!=r["sha256"] or approved.get(h)!={k:v for k,v in r.items() if k!="text"}:raise ValueError("Corpus integrity mismatch")
            if r.get("training_approved") is not True or r.get("benchmark_screened") is not True:raise ValueError("Clearance and screening required")
            if r.get("split") not in ("train","validation") or r.get("category") not in quotas(a.targets):raise ValueError("Invalid corpus partition")
            seen.add(h)
    if seen!=set(approved):raise ValueError("Manifest coverage mismatch")
    identity={"revision":REV,"tokenizer_sha256":TOKENIZER_SHA256,"manifest":hashlib.sha256(manifest_bytes).hexdigest(),"seq":a.seq,"rank":a.rank,"cursor_version":4,"target_budget":a.targets}
    if a.train_token_interfaces: identity["train_token_interfaces"]=True
    tok=load_verified_tokenizer()
    m,info=AutoModelForCausalLM.from_pretrained(REPO,revision=REV,trust_remote_code=True,torch_dtype=torch.float32,output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):raise RuntimeError(str(info))
    assert len(tok)==m.get_input_embeddings().weight.shape[0]
    m.to("cuda");stats=install_adapters(m,rank=a.rank,alpha=2*a.rank,train_token_interfaces=a.train_token_interfaces)
    named={n:v for n,v in m.named_parameters() if v.requires_grad}
    if a.train_token_interfaces:
        lexical=[p for n,p in named.items() if n in stats["token_interfaces"]]
        other=[p for n,p in named.items() if n not in stats["token_interfaces"]]
        opt=torch.optim.AdamW([{"params":other,"lr":1e-4},{"params":lexical,"lr":3e-4}],foreach=False)
    else:
        opt=torch.optim.AdamW(named.values(),lr=1e-4,foreach=False)
    scaler=torch.amp.GradScaler("cuda")
    a.out.mkdir(parents=True,exist_ok=True)
    ck=a.out/"resume.pt"; done=0; cursor=0; offset=0
    limits=quotas(a.targets);counts=dict.fromkeys(limits,0)
    if ck.exists():
        state=torch.load(ck,map_location="cpu",weights_only=True)
        if state["identity"]!=identity:raise ValueError("Resume identity mismatch")
        for n,v in named.items():v.data.copy_(state["adapters"][n])
        opt.load_state_dict(state["optimizer"]);scaler.load_state_dict(state["scaler"])
        done=state["targets"];cursor=state["cursor"];offset=state["offset"];counts=state["category_counts"]
        remaining(a.targets,counts)
        if sum(counts.values())!=done:raise ValueError("Checkpoint count mismatch")
        torch.set_rng_state(state["rng"]);torch.cuda.set_rng_state_all(state["cuda_rng"])
    def save():
        tmp=ck.with_suffix(".tmp")
        torch.save({"identity":identity,"adapters":{n:v.detach().cpu() for n,v in named.items()},"optimizer":opt.state_dict(),"scaler":scaler.state_dict(),"targets":done,"cursor":cursor,"offset":offset,"category_counts":counts,"rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all()},tmp)
        os.replace(tmp,ck)
    def category_windows(category):
        with (a.corpus/"documents.jsonl").open() as f:
            for line in f:
                r=json.loads(line);h=hashlib.sha256(r["text"].encode()).hexdigest()
                if h!=r["sha256"] or approved.get(h)!={k:v for k,v in r.items() if k!="text"}:raise ValueError("Manifest mismatch")
                if r["split"]!="train":continue
                if r.get("training_approved") is not True:raise ValueError("Explicit rights approval required")
                if r.get("category")!=category:continue
                if category in ("instruction","math"):
                    pair=json.loads(r["text"])
                    prefix=tok.encode("Question: "+pair["prompt"]+"\nAnswer: ",add_special_tokens=False)
                    answer=tok.encode(pair["answer"],add_special_tokens=False)
                    yield sft_window(prefix,answer,a.seq,tok.eos_token_id)
                else:
                    ids=tok.encode(r["text"],add_special_tokens=False,verbose=False)
                    yield from causal_windows(ids,a.seq)
    def windows():
        weights={"language":12,"science":5,"instruction":2,"math":1}
        yield from interleave({k:category_windows(k) for k in weights},weights)
    capacity={k:sum(w[2] for w in category_windows(k)) for k in limits}
    require_capacity(a.targets,capacity)
    start=time.monotonic();steps=0;m.train()
    for index,(category,window) in enumerate(windows()):
        if index<cursor:continue
        if done>=a.targets or time.monotonic()-start>=a.minutes*60:break
        budget=limits[category]-counts[category]
        if budget==0:
            cursor=index+1;offset=0;continue
        (ids,labels,count),next_cursor=advance(index,offset,window,budget)
        x=torch.tensor([ids],device="cuda")
        y=torch.tensor([labels],device="cuda")
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16):loss=m(input_ids=x,labels=y,use_cache=False).loss
        if not torch.isfinite(loss):raise RuntimeError("Nonfinite loss")
        scaler.scale(loss).backward();scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(named.values(),1.0,error_if_nonfinite=True)
        if not norm>0:raise RuntimeError("Zero gradient")
        scale=scaler.get_scale();scaler.step(opt);scaler.update()
        if scaler.get_scale()<scale:raise RuntimeError("Skipped optimizer step")
        done+=count;counts[category]+=count;cursor,offset=next_cursor;steps+=1
        if counts[category]==limits[category]:cursor=index+1;offset=0
        print(json.dumps({"targets":done,"category":category,"cursor":cursor,"loss":float(loss.detach()),"peak_bytes":torch.cuda.max_memory_allocated()}),flush=True)
        if steps%16==0:save()
    save()
    print(json.dumps({"targets":done,"category_counts":counts,"complete":done==a.targets,"session_steps":steps,"adaptation":stats,"release_approved":False}),flush=True)
if __name__=="__main__":main()
