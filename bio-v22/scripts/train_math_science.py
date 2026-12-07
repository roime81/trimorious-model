"""Bounded v2.2 scientific continuation and mathematical answer-only/rationale SFT.
CPU FP32 or CUDA FP32 master parameters with optional FP16 autocast. No benchmark
test examples used for training. Local resume is opt-in and fingerprint checked.
"""
import argparse,collections,hashlib,json,math,os,random,shutil,sys,time
from pathlib import Path
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT","60")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT","120")
import torch
from torch.nn import functional as F
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer,GenerationConfig
from multidisciplinary_pilot import REPO,sha,read,dump,TrimoriousBioForCausalLM,extract_number,normalize_num,benchmark_items
from math_curriculum import generate,prompt,completion,KINDS
from prepare_multidisciplinary import shingles
from full_benchmark import batch_gsm
PARENT="8e5926ad091e7310a51a48ba859692b5965cbd03"
WEIGHT_PARENT="6dfa6bfacb25a2009b70a7600205a98adf8d5c10"
SEED=20261209
def snapshot(rev):
    for attempt in range(3):
        try:return Path(snapshot_download(REPO,revision=rev,token=False,max_workers=2,etag_timeout=60))
        except Exception:
            if attempt==2:raise
            time.sleep(5*(attempt+1))
def pick_science(path,previous,tok,steps,seq):
    old={x["document_sha256"] for k in ("train_documents","validation_documents") for x in previous.get(k,[])}
    approved={r["sha256"]:(r["source"],r["revision"],r["path"]) for r in path["manifest"]["records"]}
    pools=collections.defaultdict(list)
    for line in path["file"].open():
        row=json.loads(line);h=row["sha256"]
        if h in old or h not in approved:continue
        assert hashlib.sha256(row["text"].encode()).hexdigest()==h
        assert (row["source"],row["revision"],row["path"])==approved[h]
        ids=tok.encode(row["text"],add_special_tokens=False,verbose=False)
        if len(ids)<seq+1:continue
        split="validation" if int(h[:8],16)%10==0 else "train"
        pools[split,row["source"]].append((row,ids))
    rng=random.Random(SEED);used=set()
    def choose(split,n):
        sources=sorted(k[1] for k in pools if k[0]==split)
        for s in sources:rng.shuffle(pools[split,s])
        result=[]
        while len(result)<n:
            changed=False
            for s in sources:
                if len(result)>=n:break
                pool=pools[split,s]
                while pool:
                    row,ids=pool.pop()
                    if row["sha256"] in used:continue
                    used.add(row["sha256"]);start=rng.randrange(len(ids)-seq)
                    result.append((ids[start:start+seq+1],{"source":s,"revision":row["revision"],"path":row["path"],"document_sha256":row["sha256"],"token_offset":start}))
                    changed=True;break
            if not changed:raise RuntimeError("Not enough fresh approved science documents: "+split)
        return result
    return choose("train",steps),choose("validation",32)
def science_batch(ids,device):
    x=torch.tensor([ids[:-1]],device=device);return x,torch.tensor([ids[1:]],device=device),torch.ones_like(x)
def sft_batch(tok,rows,device):
    xs=[];ys=[]
    for row,reason in rows:
        # Encode together so prompt/answer token boundaries match inference.
        pre=prompt(row,reason);suf=completion(row,reason)
        p=tok.encode(pre,add_special_tokens=False)
        full=tok.encode(pre+suf,add_special_tokens=False)+[tok.eos_token_id]
        # Byte-level BPE may merge across boundary. Exclude a merged prefix token.
        common=0
        for a,b in zip(p,full):
            if a!=b:break
            common+=1
        if common!=len(p):raise RuntimeError("Prompt boundary mismatch")
        assert len(full)<=256 and len(full)>common
        xs.append(full[:-1]);ys.append([-100]*(common-1)+full[common:])
    width=max(map(len,xs))
    x=torch.tensor([v+[tok.pad_token_id]*(width-len(v)) for v in xs],device=device)
    y=torch.tensor([v+[-100]*(width-len(v)) for v in ys],device=device)
    mask=torch.tensor([[1]*len(v)+[0]*(width-len(v)) for v in xs],device=device)
    assert x.shape==y.shape==mask.shape
    return x,y,mask
def objective(model,batch,amp=False):
    x,y,mask=batch
    with torch.autocast("cuda",dtype=torch.float16,enabled=amp):
        logits,stats=model.model(x,mask)
        loss=F.cross_entropy(logits.float().flatten(0,1),y.flatten(),ignore_index=-100)
    return loss,stats,int((y!=-100).sum().item())
def validation(model,tok,science,mathval,device):
    model.eval()
    with torch.inference_mode():
        n=0;loss=0.
        for ids,_ in science:
            l,_,t=objective(model,science_batch(ids,device));loss+=float(l)*t;n+=t
        science_loss=loss/n
        n=0;loss=0.
        for i in range(0,len(mathval),4):
            l,_,t=objective(model,sft_batch(tok,[(r,False) for r in mathval[i:i+4]],device));loss+=float(l)*t;n+=t
        m_loss=loss/n
        answers=[]
        # Same strict numeric-answer protocol, independent generated holdout.
        for i in range(0,min(64,len(mathval)),4):
            group=mathval[i:i+4]
            seqs=[tok.encode(prompt(r),add_special_tokens=False) for r in group]
            w=max(map(len,seqs))
            x=torch.tensor([[tok.pad_token_id]*(w-len(s))+s for s in seqs],device=device)
            mask=torch.tensor([[0]*(w-len(s))+[1]*len(s) for s in seqs],device=device)
            out=model.generate(x,attention_mask=mask,max_new_tokens=8,do_sample=False,use_cache=False,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
            for row,seq in zip(group,out):
                raw=tok.decode(seq[w:],skip_special_tokens=True)
                pred=extract_number(raw);gold=normalize_num(row["answer"])
                answers.append({"id":row["id"],"kind":row["kind"],"gold":gold,"prediction":pred,"correct":pred==gold,"invalid":pred is None,"generated_text":raw})
    return {"science_loss":science_loss,"math_answer_loss":m_loss,"math_exact":sum(r["correct"] for r in answers),"math_valid":sum(not r["invalid"] for r in answers),"math_n":len(answers),"math_predictions":answers}
def main():
    p=argparse.ArgumentParser();p.add_argument("--corpus",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--progress",type=Path,required=True);p.add_argument("--science-steps",type=int,default=384);p.add_argument("--sft-steps",type=int,default=192);p.add_argument("--seq",type=int,default=256);p.add_argument("--batch",type=int,default=4);p.add_argument("--device",choices=["cpu","cuda"],default="cpu");p.add_argument("--fp16",action="store_true");p.add_argument("--resume",type=Path);p.add_argument("--checkpoint-every",type=int,default=64);p.add_argument("--budget-minutes",type=float,default=60);a=p.parse_args()
    assert 0<a.science_steps and 0<a.sft_steps and 16<=a.seq<=512 and 1<=a.batch<=8 and a.sft_steps*a.batch<=4096
    assert not a.fp16 or a.device=="cuda"
    torch.set_num_threads(4);torch.manual_seed(SEED);random.seed(SEED)
    device=torch.device(a.device)
    if device.type=="cuda":assert torch.cuda.is_available()
    started=time.monotonic();a.progress.mkdir(parents=True,exist_ok=True)
    source=snapshot(PARENT);manifest=read(source/"release_manifest.json")
    assert manifest["version"]=="2.2" and manifest["full_evaluation"]["evaluated_weight_revision"]==WEIGHT_PARENT
    assert all(sha(source/n)==v for n,v in manifest["files"].items())
    local=Path(__file__).resolve().parents[1]/"candidate"
    assert all(sha(source/n)==sha(local/n) for n in ("configuration_trimorious.py","modeling_trimorious.py"))
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
    model,info=TrimoriousBioForCausalLM.from_pretrained(source,local_files_only=True,torch_dtype=torch.float32,output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    model.to(device);model.generation_config=GenerationConfig(pad_token_id=tok.pad_token_id,bos_token_id=tok.bos_token_id,eos_token_id=tok.eos_token_id,use_cache=False,do_sample=False)
    previous=read(source/"training_manifest.json")
    science,valid=pick_science({"file":a.corpus/"documents.jsonl","manifest":read(source/"corpus_manifest.json")},previous,tok,a.science_steps,a.seq)
    tr,va=generate()
    # Exact overlap filter against public evaluation prompts, not answers.
    items,_=benchmark_items(0);forbidden=set()
    for group in items.values():
        for item in group:forbidden.update(shingles(item["prompt"]))
    def clear(r):return not any(s in forbidden for s in shingles(r["question"]))
    tr=[r for r in tr if clear(r)];va=[r for r in va if clear(r)]
    assert len(tr)>=a.sft_steps*a.batch and len(va)>=64
    rng=random.Random(SEED);rng.shuffle(tr);rng.shuffle(va)
    curriculum={"seed":SEED,"kinds":list(KINDS),"train_available":len(tr),"validation_available":len(va),"train_used":[r for r in tr[:a.sft_steps*a.batch]],"validation":va,"note":"Original synthetic exact arithmetic templates; disjoint question hashes, shared template families. Not independent real-world math competence. Exact benchmark overlap screening cannot rule out paraphrase."}
    dump(a.progress/"math_curriculum.json",curriculum)
    batches=[("science",ids) for ids,_ in science]
    for i in range(a.sft_steps):
        # 75% direct answers, 25% concise solutions. Interleave with continuation.
        batch=[(r,(i*a.batch+j)%4==3) for j,r in enumerate(tr[i*a.batch:(i+1)*a.batch])]
        batches.append(("sft",batch))
    # Deterministic interleaving prevents an SFT-only final block.
    rng.shuffle(batches)
    baseline=validation(model,tok,valid,va,device)
    dump(a.progress/"before.json",baseline)
    print("BASELINE",json.dumps({k:v for k,v in baseline.items() if k!="math_predictions"}),flush=True)
    selected=[]
    for n,param in model.named_parameters():
        train=n in ("model.embeddings.weight","model.lm_head.weight","model.final_ln.weight") or ".router." in n or n.endswith((".ln1.weight",".ln2.weight"))
        param.requires_grad_(train)
        if train:selected.append((n,param))
    opt=torch.optim.AdamW([v for _,v in selected],lr=1e-4,betas=(0.9,0.95),weight_decay=0.01,foreach=False)
    scaler=torch.amp.GradScaler("cuda",enabled=a.fp16)
    fingerprint=hashlib.sha256(json.dumps({"parent":PARENT,"science":[m for _,m in science],"validation":[m for _,m in valid],"math":[r["id"] for r in tr[:a.sft_steps*a.batch]],"math_validation":[r["id"] for r in va],"seq":a.seq,"batch":a.batch,"steps":[a.science_steps,a.sft_steps],"device":a.device,"fp16":a.fp16,"lr":1e-4},sort_keys=True).encode()).hexdigest()
    metrics=[]
    if a.resume and a.resume.exists():
        state=torch.load(a.resume,map_location="cpu",weights_only=True)
        assert state["fingerprint"]==fingerprint
        with torch.no_grad():
            for (n,v),w in zip(selected,state["weights"]):assert n==w[0];v.copy_(w[1].to(device))
            model.model.trails.copy_(state["trails"].to(device))
        opt.load_state_dict(state["optimizer"]);scaler.load_state_dict(state["scaler"])
        metrics=state["metrics"];torch.set_rng_state(state["rng"])
        if device.type=="cuda":torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state
    for i,(kind,content) in enumerate(batches,1):
        if i<=len(metrics):continue
        t=time.monotonic();model.train();opt.zero_grad(set_to_none=True)
        batch=science_batch(content,device) if kind=="science" else sft_batch(tok,content,device)
        l,stats,targets=objective(model,batch,a.fp16)
        assert torch.isfinite(l)
        scaler.scale(l).backward();scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_([v for _,v in selected],1.,error_if_nonfinite=True)
        scaler.step(opt);scaler.update()
        with torch.no_grad():model.model.advance(stats[0],stats[1])
        row={"step":i,"kind":kind,"loss":float(l.detach()),"targets":targets,"gradient_norm":float(norm),"expert_assignments":stats[0].sum(0).tolist(),"routing_entropy":float(stats[2].sum()/max(1,float(stats[0].sum()/2))),"seconds":time.monotonic()-t}
        metrics.append(row)
        if i%10==0 or i==1 or i==len(batches):
            dump(a.progress/"steps.json",metrics);print("MIXED_TRAIN",json.dumps(row),flush=True)
        if a.resume and (i%a.checkpoint_every==0 or i==len(batches)):
            a.resume.parent.mkdir(parents=True,exist_ok=True);tmp=a.resume.with_suffix(".tmp")
            torch.save({"fingerprint":fingerprint,"weights":[(n,v.detach().cpu()) for n,v in selected],"trails":model.model.trails.detach().cpu(),"optimizer":opt.state_dict(),"scaler":scaler.state_dict(),"metrics":metrics,"rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if device.type=="cuda" else []},tmp);tmp.replace(a.resume)
        if i%10==0 and a.budget_minutes:
            elapsed=time.monotonic()-started;avg=sum(x["seconds"] for x in metrics)/len(metrics)
            projected=elapsed+avg*(len(batches)-i)+180
            if projected>a.budget_minutes*60:
                print("BUDGET_WARNING",round(projected/60,2),flush=True)
            if elapsed+avg*2+180>a.budget_minutes*60:
                raise RuntimeError("Actual compute budget approaching; resume from latest saved checkpoint")
    del opt,scaler
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        for _,v in selected:v.copy_(v.to(torch.bfloat16).float())
    after=validation(model,tok,valid,va,device)
    dump(a.progress/"after.json",after)
    totals={kind:sum(x["targets"] for x in metrics if x["kind"]==kind) for kind in ("science","sft")}
    assert totals["science"]==a.science_steps*a.seq and totals["sft"]>0
    gate={"finite":all(math.isfinite(after[k]) for k in ("science_loss","math_answer_loss")),"science_nonregression":after["science_loss"]<=baseline["science_loss"],"math_loss_improved":after["math_answer_loss"]<baseline["math_answer_loss"],"math_valid_nonregression":after["math_valid"]>=baseline["math_valid"],"math_exact_nonregression":after["math_exact"]>=baseline["math_exact"]}
    eligible=all(gate.values())
    report={"status":"bounded_scientific_continuation_and_synthetic_math_sft","parent_revision":PARENT,"weight_parent":WEIGHT_PARENT,"optimizer_steps":len(metrics),"new_training_targets":totals,"previous_measured_targets":previous["cumulative_training_tokens"],"cumulative_measured_targets":previous["cumulative_training_tokens"]+sum(totals.values()),"trainable_parameters":sum(v.numel() for _,v in selected),"science_documents":[m for _,m in science],"validation_documents":[m for _,m in valid],"before":baseline,"after":after,"metrics":metrics,"gate":gate,"eligible_for_full_benchmark":eligible,"full_pretraining":False,"resume_option_implemented":True,"cuda_execution_verified":device.type=="cuda","limitations":"Partial parameter continuation, synthetic template arithmetic (not proof of broad mathematical ability), no independent official benchmark training examples. Prior corpus licensing metadata and inherited contamination limitations remain. Scientific holdout excludes previous pilot document IDs."}
    dump(a.progress/"math_science_training.json",report)
    print("MIXED_RESULT",json.dumps({k:v for k,v in report.items() if k not in ("science_documents","validation_documents","metrics","before","after")}),flush=True)
    print("MIXED_AFTER",json.dumps({k:v for k,v in after.items() if k!="math_predictions"}),flush=True)
    if not eligible:raise RuntimeError("Internal measured learning gate failed; preserve main")
    a.out.mkdir(parents=True,exist_ok=False)
    for name in manifest["files"]:
        if name.endswith(".safetensors") or name in ("config.json","generation_config.json","README.md","training_manifest.json"):continue
        target=a.out/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/name,target)
    # Previous full benchmark report is retained as historical parent evidence.
    shutil.copy2(source/"training_manifest.json",a.out/"previous_training_manifest.json")
    trails=model.model.trails.detach().float().clone();model.to(torch.bfloat16);model.model.trails=trails
    model.save_pretrained(a.out,safe_serialization=True,max_shard_size="5GB");tok.save_pretrained(a.out)
    dump(a.out/"math_science_training.json",report);dump(a.out/"math_curriculum.json",curriculum)
    dump(a.out/"training_manifest.json",{"status":report["status"],"start_revision":PARENT,"post_migration_training_tokens":sum(totals.values()),"post_migration_optimizer_steps":len(metrics),"cumulative_training_tokens":report["cumulative_measured_targets"],"train_documents":report["science_documents"],"validation_documents":report["validation_documents"],"details":"math_science_training.json","full_pretraining":False})
    card=(source/"README.md").read_text();header=card.split("---",2)[1]
    card="---"+header+"---\n\n# TRIMORIOUS BIO v2.2 — scientific and mathematical continuation candidate\n\nResearch checkpoint, not a production scientific assistant. Parent weight revision: "+WEIGHT_PARENT+". Previous evaluation_full.json applies ONLY to the parent, not these new weights.\n\n"
    card+=f"New measured scientific targets: {totals['science']:,}; answer-supervised targets: {totals['sft']:,}; cumulative measured targets: {report['cumulative_measured_targets']:,}. Held-out science loss {baseline['science_loss']:.4f} to {after['science_loss']:.4f}; synthetic held-out answer loss {baseline['math_answer_loss']:.4f} to {after['math_answer_loss']:.4f}. Synthetic exact answers {baseline['math_exact']}/{baseline['math_n']} to {after['math_exact']}/{after['math_n']}; valid answers {baseline['math_valid']} to {after['math_valid']}. Full independent evaluation required before main promotion.\n\n"
    card+="Architecture unchanged, 1.229B parameters, 32K tokenizer, GQA/RMSNorm/RoPE/Top-2 C2, 2048 context, no KV cache. Partial-parameter continuation and original synthetic SFT. See math_science_training.json and math_curriculum.json. Earlier corpus provenance retained. Historical pilot and full-test results refer to earlier revisions. Review custom model code and pin the exact revision before trust_remote_code=True.\n"
    (a.out/"README.md").write_text(card,encoding="utf-8")
    dump(a.out/"release_manifest.json",{"model":REPO,"version":"2.2","status":"math_science_candidate","parent_candidate":PARENT,"github_commit":os.environ.get("GITHUB_SHA"),"files":{str(f.relative_to(a.out)):sha(f) for f in sorted(a.out.rglob("*")) if f.is_file()}})
if __name__=="__main__":main()
