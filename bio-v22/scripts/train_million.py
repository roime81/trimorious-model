"""One-million measured targets on the existing research lineage.
Four deterministic segments, persistent selected weights/optimizer/RNG state.
No KV-cache changes, benchmark test training, paid GPU or full-pretraining claim.
"""
import argparse,collections,hashlib,json,math,os,random,shutil,time
from pathlib import Path
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT","60")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT","120")
import torch
from transformers import AutoTokenizer,GenerationConfig
from huggingface_hub import hf_hub_download
from train_math_science import snapshot,science_batch,objective
from multidisciplinary_pilot import REPO,sha,read,dump,TrimoriousBioForCausalLM,extract_number,normalize_num,benchmark_items
from prepare_multidisciplinary import shingles
from advanced_curriculum import generate,prompt,completion,KINDS,SEED
TRAIN_PARENT="f3d68be5c4323411fb98352187efd538960f03f2"
MAIN_PARENT="8e5926ad091e7310a51a48ba859692b5965cbd03"
PREVIOUS=139800
TARGET=1000000
def encode_row(tok,row,reason):
    prefix=tok.encode(prompt(row,reason),add_special_tokens=False)
    answer=tok.encode(completion(row,reason),add_special_tokens=False)+[tok.eos_token_id]
    assert prefix and answer and len(prefix)+len(answer)<=512
    return prefix+answer,[-100]*(len(prefix)-1)+answer
def pack_sft(tok,rows,device):
    pairs=[encode_row(tok,r,reason) for r,reason in rows]
    width=max(len(x)-1 for x,y in pairs)
    x=torch.tensor([ids[:-1]+[tok.pad_token_id]*(width-len(ids)+1) for ids,y in pairs],device=device)
    y=torch.tensor([labels+[-100]*(width-len(labels)) for ids,labels in pairs],device=device)
    mask=torch.tensor([[1]*(len(ids)-1)+[0]*(width-len(ids)+1) for ids,labels in pairs],device=device)
    assert x.shape==y.shape==mask.shape
    return x,y,mask
def science_windows(path,tok,budget,seq):
    manifest=read(path/"source_manifest.json")
    approved={r["sha256"]:(r["source"],r["revision"],r["path"],r["split"]) for r in manifest["records"]}
    buckets=collections.defaultdict(list);seen=set()
    for line in (path/"documents.jsonl").open():
        r=json.loads(line);h=r["sha256"]
        assert h not in seen and h in approved and hashlib.sha256(r["text"].encode()).hexdigest()==h
        seen.add(h)
        assert (r["source"],r["revision"],r["path"],r["split"])==approved[h]
        ids=tok.encode(r["text"],add_special_tokens=False,verbose=False)
        if len(ids)<2:continue
        buckets[r["split"],r["source"]].append((r,ids))
    assert seen==set(approved)
    rng=random.Random(SEED);train=[];valid=[]
    sources=sorted(s for split,s in buckets if split=="train")
    pools={}
    for s in sources:
        pool=buckets["train",s];rng.shuffle(pool)
        windows=[]
        for r,ids in pool:
            # Disjoint target positions within each document; shared boundary input is harmless.
            for start in range(0,len(ids)-1,seq):
                chunk=ids[start:start+seq+1]
                if len(chunk)>1:
                    windows.append((chunk,{"source":s,"revision":r["revision"],"path":r["path"],"document_sha256":r["sha256"],"token_offset":start}))
        rng.shuffle(windows);pools[s]=iter(windows)
    remaining=budget
    while remaining:
        changed=False
        for s in sources:
            if not remaining:break
            item=next(pools[s],None)
            if item is None:continue
            ids,m=item;n=min(len(ids)-1,remaining)
            train.append((ids[:n+1],dict(m,targets=n)));remaining-=n;changed=True
        if not changed:raise RuntimeError("Insufficient cleared science token capacity")
    vs=sorted(s for split,s in buckets if split=="validation")
    for s in vs:rng.shuffle(buckets["validation",s])
    pos={s:0 for s in vs}
    while len(valid)<32:
        changed=False
        for s in vs:
            if len(valid)==32:break
            pool=buckets["validation",s]
            while pos[s]<len(pool):
                r,ids=pool[pos[s]];pos[s]+=1
                if len(ids)<=seq:continue
                start=rng.randrange(len(ids)-seq)
                valid.append((ids[start:start+seq+1],{"source":s,"revision":r["revision"],"path":r["path"],"document_sha256":r["sha256"],"token_offset":start,"targets":seq}));changed=True;break
        if not changed:raise RuntimeError("Insufficient held-out documents")
    assert not ({m["document_sha256"] for _,m in train}&{m["document_sha256"] for _,m in valid})
    assert sum(m["targets"] for _,m in train)==budget
    return train,valid,manifest
def evaluate(model,tok,science,rows,device):
    model.eval()
    with torch.inference_mode():
        nt=0;loss=0.
        for ids,_ in science:
            l,_,n=objective(model,science_batch(ids,device));loss+=float(l)*n;nt+=n
        sci=loss/nt
        numeric=[r for r in rows if r["numeric"]];instruction=[r for r in rows if not r["numeric"]]
        def answer_loss(group):
            total=0.;n=0
            for i in range(0,len(group),4):
                l,_,t=objective(model,pack_sft(tok,[(r,False) for r in group[i:i+4]],device));total+=float(l)*t;n+=t
            return total/n
        ml=answer_loss(numeric);il=answer_loss(instruction)
        pred=[]
        for i in range(0,64,4):
            g=numeric[i:i+4];seqs=[tok.encode(prompt(r),add_special_tokens=False) for r in g];w=max(map(len,seqs))
            x=torch.tensor([[tok.pad_token_id]*(w-len(s))+s for s in seqs],device=device)
            mask=torch.tensor([[0]*(w-len(s))+[1]*len(s) for s in seqs],device=device)
            out=model.generate(x,attention_mask=mask,max_new_tokens=8,do_sample=False,use_cache=False,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
            for r,y in zip(g,out):
                raw=tok.decode(y[w:],skip_special_tokens=True);p=extract_number(raw);gold=normalize_num(r["answer"])
                pred.append({"id":r["id"],"gold":gold,"prediction":p,"correct":p==gold,"invalid":p is None,"generated_text":raw})
    return {"science_loss":sci,"math_answer_loss":ml,"instruction_answer_loss":il,"math_n":len(pred),"math_exact":sum(x["correct"] for x in pred),"math_valid":sum(not x["invalid"] for x in pred),"math_predictions":pred}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--corpus",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--progress",type=Path,required=True);p.add_argument("--state",type=Path,required=True)
    p.add_argument("--segment",type=int,required=True);p.add_argument("--segments",type=int,default=4);p.add_argument("--device",choices=["cpu","cuda"],default="cpu");p.add_argument("--fp16",action="store_true");p.add_argument("--budget-minutes",type=float,default=120);p.add_argument("--seq",type=int,default=512)
    a=p.parse_args();assert 1<=a.segment<=a.segments and 64<=a.seq<=512 and (not a.fp16 or a.device=="cuda")
    device=torch.device(a.device);torch.set_num_threads(4);torch.manual_seed(SEED);random.seed(SEED)
    if a.device=="cuda":assert torch.cuda.is_available()
    start=time.monotonic();a.progress.mkdir(parents=True,exist_ok=True);a.state.parent.mkdir(parents=True,exist_ok=True)
    source=snapshot(TRAIN_PARENT);m=read(source/"release_manifest.json")
    assert m["version"]=="2.2" and all(sha(source/n)==h for n,h in m["files"].items())
    prior=read(source/"training_manifest.json");assert prior["cumulative_training_tokens"]==PREVIOUS
    local=Path(__file__).resolve().parents[1]/"candidate"
    assert all(sha(source/n)==sha(local/n) for n in ("configuration_trimorious.py","modeling_trimorious.py"))
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
    model,info=TrimoriousBioForCausalLM.from_pretrained(source,local_files_only=True,torch_dtype=torch.float32,output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    model.to(device);model.generation_config=GenerationConfig(pad_token_id=tok.pad_token_id,bos_token_id=tok.bos_token_id,eos_token_id=tok.eos_token_id,use_cache=False,do_sample=False)
    tr,va=generate();items,_=benchmark_items(0);forbidden=set()
    for group in items.values():
        for x in group:forbidden.update(shingles(x["prompt"]))
    def clear(r):return not any(s in forbidden for s in shingles(r["question"]))
    tr=[r for r in tr if clear(r)];va=[r for r in va if clear(r)]
    old=read(source/"math_curriculum.json");prior_ids={r["question"] for k in ("train_used","validation") for r in old.get(k,[])}
    tr=[r for r in tr if r["question"] not in prior_ids];va=[r for r in va if r["question"] not in prior_ids]
    rng=random.Random(SEED);rng.shuffle(tr);rng.shuffle(va)
    # Explicit instruction allocation prevents finite-support instruction templates being ignored.
    math_rows=[r for r in tr if r["numeric"]][:1792];inst=[r for r in tr if not r["numeric"]][:128]
    assert len(math_rows)==1792 and len(inst)>=64
    training=math_rows+inst;rng.shuffle(training)
    sft=[[(r,r["numeric"] and (i+j)%2==0) for j,r in enumerate(training[i:i+4])] for i in range(0,len(training),4)]
    sft_targets=sum(sum(y!=-100 for y in encode_row(tok,r,reason)[1]) for rows in sft for r,reason in rows)
    val_numeric=[r for r in va if r["numeric"]][:128];val_inst=[r for r in va if not r["numeric"]][:32]
    assert len(val_numeric)>=64 and len(val_inst)>=8
    val=val_numeric+val_inst
    science,valid,corpus=science_windows(a.corpus,tok,TARGET-PREVIOUS-sft_targets,a.seq)
    batches=[("science",ids,meta) for ids,meta in science]+[("sft",rows,{"ids":[r["id"] for r,_ in rows]}) for rows in sft]
    rng.shuffle(batches)
    plan={"parent":TRAIN_PARENT,"target":TARGET,"previous":PREVIOUS,"science_targets":TARGET-PREVIOUS-sft_targets,"sft_targets":sft_targets,"steps":len(batches),"sequence":a.seq,"segments":a.segments,"device":a.device,"fp16":a.fp16,"science_documents":[m for _,m in science],"validation_documents":[m for _,m in valid],"sft_examples":training,"validation_examples":val,"sft_order":[[r["id"],reason] for rows in sft for r,reason in rows],"ordered_updates":[[kind,meta] for kind,_,meta in batches],"corpus_hash":sha(a.corpus/"source_manifest.json"),"lr":5e-5,"training_code_sha":sha(Path(__file__))}
    fingerprint=hashlib.sha256(json.dumps(plan,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    dump(a.progress/"million_plan.json",plan)
    selected=[]
    for n,w in model.named_parameters():
        # Conservative partial-parameter continuation; freeze router to retain parent routing and trails.
        train=n in ("model.embeddings.weight","model.lm_head.weight","model.final_ln.weight") or n.endswith((".ln1.weight",".ln2.weight"))
        w.requires_grad_(train)
        if train:selected.append((n,w))
    opt=torch.optim.AdamW([w for _,w in selected],lr=5e-5,betas=(.9,.95),weight_decay=.01,foreach=False)
    scaler=torch.amp.GradScaler("cuda",enabled=a.fp16)
    metrics=[];baseline=None
    if a.state.exists():
        state=torch.load(a.state,map_location="cpu",weights_only=True)
        assert state["fingerprint"]==fingerprint and len(state["weights"])==len(selected)
        with torch.no_grad():
            for (name,w),(saved,v) in zip(selected,state["weights"]):assert name==saved;w.copy_(v.to(device))
        assert torch.equal(model.model.trails.cpu(),state["trails"])
        opt.load_state_dict(state["optimizer"]);scaler.load_state_dict(state["scaler"]);metrics=state["metrics"];baseline=state["baseline"];torch.set_rng_state(state["rng"])
        if a.device=="cuda":torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state
    elif a.segment!=1:raise RuntimeError("Missing previous segment checkpoint")
    if baseline is None:baseline=evaluate(model,tok,valid,val,device)
    dump(a.progress/"before.json",baseline)
    print("MILLION_BASELINE",json.dumps({k:v for k,v in baseline.items() if k!="math_predictions"}),flush=True)
    lo=len(batches)*(a.segment-1)//a.segments;hi=len(batches)*a.segment//a.segments
    assert lo<=len(metrics)<=hi,(lo,len(metrics),hi)
    frozen_trails=model.model.trails.detach().cpu().clone()
    def checkpoint():
        tmp=a.state.with_suffix(".tmp")
        torch.save({"fingerprint":fingerprint,"weights":[(n,w.detach().cpu()) for n,w in selected],"trails":frozen_trails,"optimizer":opt.state_dict(),"scaler":scaler.state_dict(),"metrics":metrics,"baseline":baseline,"rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if a.device=="cuda" else []},tmp);tmp.replace(a.state)
    print("MILLION_SEGMENT",a.segment,lo,hi,"resuming",len(metrics),"targets",PREVIOUS+sum(r["targets"] for r in metrics),flush=True)
    for idx in range(len(metrics),hi):
        if a.budget_minutes and time.monotonic()-start>a.budget_minutes*60:
            checkpoint();raise RuntimeError("Segment budget reached; saved recoverable checkpoint")
        kind,data,meta=batches[idx];t=time.monotonic()
        model.train();opt.zero_grad(set_to_none=True)
        batch=science_batch(data,device) if kind=="science" else pack_sft(tok,data,device)
        loss,stats,n=objective(model,batch,a.fp16);assert torch.isfinite(loss)
        scaler.scale(loss).backward();scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_([w for _,w in selected],1.,error_if_nonfinite=True)
        scaler.step(opt);scaler.update()
        # Preserve routing prior: do not update C2 trail state during this experiment.
        row={"step":idx+1,"kind":kind,"targets":n,"loss":float(loss.detach()),"gradient_norm":float(norm),"seconds":time.monotonic()-t,"expert_assignments":stats[0].sum(0).tolist(),"routing_entropy":float(stats[2].sum()/max(1.,float(stats[0].sum()/2)))}
        metrics.append(row)
        if (idx+1)%10==0 or idx+1==hi:
            dump(a.progress/"steps.json",metrics);print("MILLION_TRAIN",json.dumps(dict(row,cumulative=PREVIOUS+sum(x["targets"] for x in metrics))),flush=True)
        if (idx+1)%32==0 or idx+1==hi:checkpoint()
    assert torch.equal(model.model.trails.cpu(),frozen_trails)
    measured=PREVIOUS+sum(x["targets"] for x in metrics)
    dump(a.progress/"segment.json",{"segment":a.segment,"steps_completed":len(metrics),"steps_total":len(batches),"cumulative_measured_targets":measured,"fingerprint":fingerprint})
    print("MILLION_SEGMENT_COMPLETE",a.segment,len(metrics),measured,flush=True)
    if a.segment<a.segments:return
    assert len(metrics)==len(batches) and measured==TARGET
    del opt,scaler;model.zero_grad(set_to_none=True)
    with torch.no_grad():
        for _,w in selected:w.copy_(w.to(torch.bfloat16).float())
    after=evaluate(model,tok,valid,val,device);dump(a.progress/"after.json",after)
    gate={"finite":all(math.isfinite(after[k]) for k in ("science_loss","math_answer_loss","instruction_answer_loss")),"science_nonregression":after["science_loss"]<=baseline["science_loss"],"math_loss_improved":after["math_answer_loss"]<baseline["math_answer_loss"],"instruction_nonregression":after["instruction_answer_loss"]<=baseline["instruction_answer_loss"],"math_valid_nonregression":after["math_valid"]>=baseline["math_valid"],"math_exact_nonregression":after["math_exact"]>=baseline["math_exact"]}
    eligible=all(gate.values())
    totals={k:sum(r["targets"] for r in metrics if r["kind"]==k) for k in ("science","sft")}
    assert totals["sft"]==sft_targets and sum(totals.values())==TARGET-PREVIOUS
    report={"status":"one_million_measured_partial_parameter_continuation","parent_revision":TRAIN_PARENT,"main_parent":MAIN_PARENT,"optimizer_steps":len(metrics),"new_training_targets":totals,"previous_measured_targets":PREVIOUS,"cumulative_measured_targets":measured,"trainable_parameters":sum(w.numel() for _,w in selected),"before":baseline,"after":after,"gate":gate,"eligible_for_full_benchmark":eligible,"metrics":metrics,"scientific_windows":plan["science_documents"],"validation_windows":plan["validation_documents"],"curriculum_kinds":list(KINDS),"resume_verified":a.segments>1,"cuda_execution_verified":a.device=="cuda","routing_policy":"Frozen gate, utility, experts, attention and C2 trails; embeddings, LM head and norms trained. No claim of full pretraining.","limitations":"Synthetic exact-rule math and science tasks, shared template families; benchmark prompts not used for training; contamination screening exact 13-word overlap on three existing test sets, not proof against near matches or inherited contamination. Public benchmarks reused for release screening. No clinical or scientific competence claim."}
    dump(a.progress/"million_training.json",report)
    print("MILLION_RESULT",json.dumps({k:v for k,v in report.items() if k not in ("metrics","scientific_windows","validation_windows","before","after")}),flush=True)
    print("MILLION_AFTER",json.dumps({k:v for k,v in after.items() if k!="math_predictions"}),flush=True)
    if not eligible:raise RuntimeError("Million-target training completed but internal release gate failed; preserve main and checkpoint")
    a.out.mkdir(parents=True,exist_ok=False)
    for name in m["files"]:
        if name.endswith(".safetensors") or name in ("config.json","generation_config.json","README.md","training_manifest.json"):continue
        dest=a.out/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/name,dest)
    shutil.copy2(source/"training_manifest.json",a.out/"pre_million_training_manifest.json")
    trails=model.model.trails.detach().float().clone();model.to(torch.bfloat16);model.model.trails=trails
    model.save_pretrained(a.out,safe_serialization=True,max_shard_size="5GB");tok.save_pretrained(a.out)
    dump(a.out/"million_training.json",report);dump(a.out/"million_curriculum.json",{"training":training,"validation":val,"seed":SEED,"kinds":list(KINDS)})
    dump(a.out/"million_corpus_manifest.json",corpus)
    dump(a.out/"training_manifest.json",{"status":report["status"],"start_revision":TRAIN_PARENT,"post_migration_training_tokens":sum(totals.values()),"post_migration_optimizer_steps":len(metrics),"cumulative_training_tokens":measured,"train_documents":plan["science_documents"],"validation_documents":plan["validation_documents"],"details":"million_training.json","full_pretraining":False})
    card=(source/"README.md").read_text();head=card.split("---",2)[1]
    card="---"+head+"---\n\n# TRIMORIOUS BIO v2.2 — one-million-target research candidate\n\nResearch checkpoint, not validated for scientific or clinical use. Parent research revision: "+TRAIN_PARENT+". Prior benchmark reports refer to their pinned earlier checkpoints.\n\n"
    card+=f"Measured cumulative next-token/answer-supervised targets: {measured:,}. New science: {totals['science']:,}; SFT: {totals['sft']:,}. {len(metrics)} optimizer updates. Scientific held-out loss {baseline['science_loss']:.4f} to {after['science_loss']:.4f}; mathematical answer loss {baseline['math_answer_loss']:.4f} to {after['math_answer_loss']:.4f}; scientific instruction loss {baseline['instruction_answer_loss']:.4f} to {after['instruction_answer_loss']:.4f}. Full matched evaluation required before promotion. Existing 1.229B architecture retained. Router and C2 trails frozen during this continuation experiment. See million_training.json, million_curriculum.json and million_corpus_manifest.json.\n"
    (a.out/"README.md").write_text(card,encoding="utf-8")
    dump(a.out/"release_manifest.json",{"model":REPO,"version":"2.2","status":"million_research_candidate","parent_candidate":TRAIN_PARENT,"github_commit":os.environ.get("GITHUB_SHA"),"files":{str(f.relative_to(a.out)):sha(f) for f in sorted(a.out.rglob("*")) if f.is_file()}})
if __name__=="__main__":main()
