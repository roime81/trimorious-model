"""Bounded continuation experiment; NOT full scientific pretraining.
Only embeddings, LM head, RMSNorm and router weights are optimized; frozen blocks
still participate in forward/backward. Data and benchmarks are disjoint by source.
"""
import argparse,csv,hashlib,io,json,math,os,random,re,shutil,sys,time
from pathlib import Path
import requests,torch
from torch.nn import functional as F
from transformers import AutoTokenizer,GenerationConfig
from huggingface_hub import snapshot_download
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from candidate.configuration_trimorious import TrimoriousBioConfig
from candidate.modeling_trimorious import TrimoriousBioForCausalLM

REPO="roime81/trimorious-22-bio-TRIMORIOUS_BIO_v2.2"
START="9c2878807ce493d3363965c11e9913180fc18671"
SEED=20261208
PUB="https://raw.githubusercontent.com/pubmedqa/pubmedqa/1cbae8e92f72f20c8d3747cbb3bf5bc53554d997/data/"
GSM="https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl"
GPQA="https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv"
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()
def dump(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def download(url):
    r=requests.get(url,timeout=90)
    r.raise_for_status()
    return r.content,hashlib.sha256(r.content).hexdigest()
def normalize_num(s):
    from decimal import Decimal,InvalidOperation
    s=s.strip().replace(",","").replace("$","")
    try:return str(Decimal(s).normalize()) if Decimal(s).is_finite() else None
    except InvalidOperation:return None
def extract_number(text):
    # Only a standalone numeric answer is accepted, not a random last number.
    match=re.fullmatch(r"\s*(?:Answer:\s*)?\$?([+-]?(?:\d[\d,]*)(?:\.\d+)?)\s*\.?\s*",text,re.I)
    return normalize_num(match.group(1)) if match else None
def benchmark_items(n, exclude=None):
    exclude=exclude or {}
    rng=random.Random(SEED)
    raw,ph=download(PUB+"ori_pqal.json");truth,th=download(PUB+"test_ground_truth.json")
    pqa=json.loads(raw);answers=json.loads(truth)
    keys=sorted(set(pqa)&set(answers))
    keys=[k for k in keys if k not in exclude.get("PubMedQA",set())]
    assert len(keys)>=n
    pub=[]
    for key in (rng.sample(keys,n) if n else keys):
        r=pqa[key];gold=answers[key].lower()
        choices=["yes","no","maybe"];assert gold in choices
        prompt="Research abstract:\n"+"\n".join(r["CONTEXTS"])+"\nQuestion: "+r["QUESTION"]+"\nAnswer yes, no, or maybe.\nAnswer:"
        pub.append({"id":key,"prompt":prompt,"choices":choices,"gold":gold})
    raw,gh=download(GPQA);rows=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))));assert len(rows)>=n
    gp_total=len(rows)
    gp=[]
    def options(r):return [r["Correct Answer"]]+[r["Incorrect Answer "+str(j)] for j in (1,2,3)]
    def valid_options(r):
        v=[(x or "").strip().casefold() for x in options(r)]
        return all(v) and len(set(v))==4
    malformed=sum(not valid_options(r) for r in rows)
    pool=[i for i,r in enumerate(rows) if str(r.get("Record ID") or i) not in exclude.get("GPQA Diamond",set()) and (not n or valid_options(r))]
    assert len(pool)>=n
    for i in (rng.sample(pool,n) if n else pool):
        r=rows[i];choices=[v or "" for v in options(r)]
        correct=choices[0];rng.shuffle(choices)
        labels=list("ABCD")
        prompt="Question: "+r["Question"]+"\n"+"\n".join(k+". "+v for k,v in zip(labels,choices))+"\nAnswer with A, B, C, or D.\nAnswer:"
        gp.append({"id":r.get("Record ID") or str(i),"prompt":prompt,"choices":labels,"gold":labels[choices.index(correct)]})
    raw,mh=download(GSM);rows=[json.loads(line) for line in raw.splitlines() if line]
    math_items=[]
    pool=[i for i in range(len(rows)) if str(i) not in exclude.get("GSM8K",set())]
    assert len(pool)>=n
    for i in (rng.sample(pool,n) if n else pool):
        r=rows[i];gold=normalize_num(r["answer"].split("####")[-1]);assert gold is not None
        math_items.append({"id":str(i),"prompt":"Question: "+r["question"]+"\nGive only the final number.\nAnswer:","gold":gold})
    meta={"PubMedQA":{"source":PUB,"split":"official test IDs","data_sha256":ph,"test_ids_sha256":th,"total_available":len(keys),"random_choice_accuracy":1/3},"GPQA Diamond":{"source":GPQA,"split":"Diamond","data_sha256":gh,"total_available":gp_total,"malformed_duplicate_or_blank_options":malformed,"malformed_excluded_from_scoring":bool(n),"random_choice_accuracy":0.25},"GSM8K":{"source":GSM,"split":"test","data_sha256":mh,"total_available":len(rows)}}
    return {"PubMedQA":pub,"GPQA Diamond":gp,"GSM8K":math_items},meta
def encode(tok,text):
    return tok.encode(text,add_special_tokens=False)
def score_options(model,tok,item,device):
    ids=encode(tok,item["prompt"])
    assert len(ids)>0 and len(ids)<model.config.max_position_embeddings-16
    prefix=torch.tensor([ids],device=device)
    scores={}
    suffixes={label:encode(tok," "+label) for label in item["choices"]}
    assert all(suffixes.values())
    if all(len(v)==1 for v in suffixes.values()):
        logits=F.log_softmax(model(prefix).logits[0,-1].float(),-1)
        scores={k:float(logits[v[0]]) for k,v in suffixes.items()}
    else:
        for label,suffix in suffixes.items():
            allids=torch.tensor([ids+suffix],device=device)
            logits=model(allids).logits[0,len(ids)-1:len(ids)+len(suffix)-1].float()
            targets=torch.tensor(suffix,device=device)
            scores[label]=float(F.log_softmax(logits,-1).gather(1,targets[:,None]).sum().item())
    assert all(math.isfinite(v) for v in scores.values())
    return max(scores,key=scores.get),scores
def evaluate(model,tok,items,device):
    model.eval();results={}
    with torch.inference_mode():
        for name,examples in items.items():
            records=[]
            for item in examples:
                if "choices" in item:
                    pred,scores=score_options(model,tok,item,device)
                    record={"id":item["id"],"gold":item["gold"],"prediction":pred,"scores":scores}
                else:
                    ids=encode(tok,item["prompt"])
                    x=torch.tensor([ids],device=device)
                    out=model.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=8,do_sample=False,use_cache=False)
                    raw=tok.decode(out[0,len(ids):],skip_special_tokens=True)
                    pred=extract_number(raw)
                    record={"id":item["id"],"gold":item["gold"],"prediction":pred,"generated_text":raw}
                record["correct"]=pred==item["gold"]
                records.append(record)
            results[name]={"n":len(records),"correct":sum(r["correct"] for r in records),"accuracy":sum(r["correct"] for r in records)/len(records),"invalid":sum(r["prediction"] is None for r in records),"predictions":records}
            print("BENCHMARK",name,{k:v for k,v in results[name].items() if k!="predictions"},flush=True)
    return results
def chunks(docs,tok,steps,seq):
    buckets={}
    for line in docs.open(encoding="utf-8"):
        d=json.loads(line)
        split="validation" if int(d["sha256"][:8],16)%10==0 else "train"
        buckets.setdefault((split,d["source"]),[]).append(d)
    sources=sorted({k[1] for k in buckets})
    rng=random.Random(SEED)
    used=set()
    def pick(split,count):
        output=[]
        pools={}
        for src in sources:
            pool=list(buckets.get((split,src),[]))
            rng.shuffle(pool)
            pools[src]=iter(pool)
        while len(output)<count:
            progress=False
            for src in sources:
                if len(output)>=count:break
                for d in pools[src]:
                    if d["sha256"] in used:continue
                    ids=encode(tok,d["text"])
                    if len(ids)<seq+1:continue
                    offset=rng.randrange(len(ids)-seq)
                    used.add(d["sha256"])
                    output.append((ids[offset:offset+seq+1],{"source":src,"path":d["path"],"document_sha256":d["sha256"],"token_offset":offset}))
                    progress=True
                    break
            if not progress:
                raise RuntimeError(f"Only {len(output)} eligible unique {split} documents; require {count}")
        from collections import Counter
        print("DOCUMENT_SPLIT",split,dict(Counter(m["source"] for _,m in output)),flush=True)
        return output
    return pick("train",steps),pick("validation",max(24,len(sources)*4))
def loss_for(model,ids,device):
    x=torch.tensor([ids[:-1]],device=device)
    y=torch.tensor(ids[1:],device=device)
    logits,stats=model.model(x)
    loss=F.cross_entropy(logits[0].float(),y)
    return loss,stats
def val_loss(model,items,device):
    model.eval()
    with torch.inference_mode():
        values=[float(loss_for(model,x,device)[0]) for x,_ in items]
    return sum(values)/len(values)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--corpus",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=32)
    p.add_argument("--seq",type=int,default=128)
    p.add_argument("--samples",type=int,default=12)
    p.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    p.add_argument("--progress-dir",type=Path)
    p.add_argument("--research-dir",type=Path,required=True)
    p.add_argument("--resume-file",type=Path,help="Trusted local optimizer checkpoint only; never load unknown files")
    p.add_argument("--checkpoint-every",type=int,default=50)
    p.add_argument("--budget-minutes",type=float,default=0,help="Abort early if measured runtime cannot fit; zero disables")
    a=p.parse_args()
    if a.progress_dir:
        a.progress_dir.mkdir(parents=True,exist_ok=True)
    def progress(name,obj):
        if a.progress_dir:
            temp=a.progress_dir/(name+".tmp")
            dump(temp,obj)
            temp.replace(a.progress_dir/name)
    assert a.steps>=1 and 16<=a.seq<=512 and a.samples>=1
    torch.manual_seed(SEED);random.seed(SEED)
    torch.set_num_threads(4)
    device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no GPU is available")
    # CPU BF16 backward took ~660 seconds/step on the hosted runner. Use
    # native FP32 BLAS on CPU; GPU retains BF16 with FP32 optimizer masters.
    compute_dtype=torch.float32 if device.type=="cpu" else torch.bfloat16
    print("COMPUTE",{"device":str(device),"dtype":str(compute_dtype),"threads":torch.get_num_threads(),"mkldnn":torch.backends.mkldnn.is_available()},flush=True)
    start=time.monotonic()
    source=Path(snapshot_download(REPO,revision=START,token=False))
    manifest=read(source/"release_manifest.json")
    assert manifest["version"]=="2.2"
    assert all(sha(source/name)==digest for name,digest in manifest["files"].items())
    local=Path(__file__).resolve().parents[1]/"candidate"
    for f in ("configuration_trimorious.py","modeling_trimorious.py"):
        assert sha(source/f)==sha(local/f),"Pinned source differs from reviewed local code"
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
    assert len(tok)==32768
    model,info=TrimoriousBioForCausalLM.from_pretrained(source,local_files_only=True,torch_dtype=compute_dtype,output_loading_info=True)
    for key in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"):assert not info.get(key),info
    model.to(device)
    previous=read(source/"training_manifest.json")
    previous_eval=read(source/"evaluation_results.json")
    excluded={k:{str(x["id"]) for x in v["predictions"]} for k,v in previous_eval["after"].items()}
    model.eval()
    observed={}
    handles=[]
    def hook(name):
        def record(_,inp,out): observed[name]=list(out.shape)
        return record
    for name in ("q_proj","k_proj","v_proj"):
        handles.append(getattr(model.model.layers[0].attn,name).register_forward_hook(hook(name)))
    with torch.inference_mode():
        x=torch.tensor([list(range(16))],device=device)
        trails=model.model.trails.clone()
        logits,stats=model.model(x)
        assert torch.isfinite(logits).all() and logits.shape==(1,16,32768)
        assert observed["q_proj"][-1]==2048 and observed["k_proj"][-1]==observed["v_proj"][-1]==512
        assert (stats[0].sum(-1)==32).all() and torch.equal(trails,model.model.trails)
        assert model.config.num_attention_heads==16 and model.config.num_key_value_heads==4
        assert model.config.num_experts_per_tok==2
        for layer in model.model.layers:
            assert layer.ln1.__class__.__name__=="RMSNorm" and layer.ln2.__class__.__name__=="RMSNorm"
        for h in handles:h.remove()
        limit=model.config.max_position_embeddings
        long_ids=torch.arange(limit,device=device).unsqueeze(0)%32768
        long_logits,_=model.model(long_ids)
        assert long_logits.shape==(1,limit,32768) and torch.isfinite(long_logits).all()
        del long_logits
    phase3={"revision":START,"strict_load":True,"projection_shapes":observed,"top2_assignments_per_layer":stats[0].sum(-1).tolist(),"rmsnorm":True,"context_length_forward_tested":limit,"context_reasoning_not_evaluated":True,"inference_trails_unchanged":True,"kv_cache":False}
    dump(a.research_dir/"phase3_validation.json",phase3)
    print("PHASE3",json.dumps(phase3),flush=True)
    model.generation_config=GenerationConfig(pad_token_id=tok.pad_token_id,bos_token_id=tok.bos_token_id,eos_token_id=tok.eos_token_id,use_cache=False,do_sample=False)
    train,valid=chunks(a.corpus/"documents.jsonl",tok,a.steps,a.seq)
    items,meta=benchmark_items(a.samples,excluded)
    assert all(not ({str(x["id"]) for x in v}&excluded.get(k,set())) for k,v in items.items())
    assert extract_number("42")==normalize_num("42") and extract_number("noise 42") is None
    eval_start=time.monotonic()
    before=val_loss(model,valid,device)
    print("HELD OUT BEFORE",before,flush=True)
    baseline=evaluate(model,tok,items,device)
    eval_seconds=time.monotonic()-eval_start
    progress("baseline.json",{"start_revision":START,"validation_loss":before,"benchmarks":baseline,"sources":meta,"elapsed_s":eval_seconds,"compute_dtype":str(compute_dtype)})
    print("BASELINE_SECONDS",eval_seconds,flush=True)
    selected=[]
    for name,param in model.named_parameters():
        optimize=name in ("model.embeddings.weight","model.lm_head.weight","model.final_ln.weight") or ".router." in name or name.endswith((".ln1.weight",".ln2.weight"))
        param.requires_grad_(optimize)
        if optimize:selected.append((name,param))
    # Optimize native FP32 parameters directly on CPU (no redundant masters).
    # GPU keeps explicit FP32 master weights for the BF16 parameters.
    separate_masters=device.type=="cuda"
    masters=[torch.nn.Parameter(p.detach().float().clone()) for _,p in selected] if separate_masters else [p for _,p in selected]
    opt=torch.optim.AdamW(masters,lr=2e-4,betas=(0.9,0.95),weight_decay=0.01,foreach=False)
    metrics=[]
    fingerprint=hashlib.sha256(json.dumps({"start":START,"corpus":sha(a.corpus/"source_manifest.json"),"train":[m for _,m in train],"steps":a.steps,"seq":a.seq,"dtype":str(compute_dtype)},sort_keys=True).encode()).hexdigest()
    if a.resume_file and a.resume_file.exists():
        state=torch.load(a.resume_file,map_location="cpu",weights_only=True)
        assert state["fingerprint"]==fingerprint,"Resume data/config mismatch"
        assert len(state["weights"])==len(selected)
        with torch.no_grad():
            for (_,param),master,w in zip(selected,masters,state["weights"]):
                master.copy_(w.to(device=device,dtype=master.dtype))
                param.copy_(master.to(param.dtype))
            model.model.trails.copy_(state["trails"].to(device))
        opt.load_state_dict(state["optimizer"])
        metrics=state["metrics"]
        torch.set_rng_state(state["rng"])
        del state
    for step,(ids,provenance) in enumerate(train,1):
        if step<=len(metrics):continue
        step_start=time.monotonic()
        model.train();opt.zero_grad(set_to_none=True);model.zero_grad(set_to_none=True)
        loss,stats=loss_for(model,ids,device)
        assert torch.isfinite(loss)
        loss.backward()
        if separate_masters:
            for (_,param),master in zip(selected,masters):
                if param.grad is not None:
                    master.grad=param.grad.detach().float()
        norm=torch.nn.utils.clip_grad_norm_(masters,1.0,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            if separate_masters:
                for (_,param),master in zip(selected,masters):param.copy_(master.to(param.dtype))
            model.model.advance(stats[0],stats[1])
        row={"step":step,"loss":float(loss.detach()),"grad_norm":float(norm),"targets":a.seq,"mean_router_entropy":float(stats[2].mean()/a.seq),"expert_assignments":stats[0].sum(0).tolist(),"elapsed_s":round(time.monotonic()-start,2)}
        row["step_seconds"]=round(time.monotonic()-step_start,2)
        metrics.append(row);print("TRAIN",json.dumps(row),flush=True)
        progress("training_progress.json",{"status":"partial_not_checkpointed","steps_completed":step,"target_steps":a.steps,"training_targets":sum(m["targets"] for m in metrics),"metrics":metrics,"compute_dtype":str(compute_dtype)})
        if a.resume_file and (step%a.checkpoint_every==0 or step==a.steps):
            a.resume_file.parent.mkdir(parents=True,exist_ok=True)
            tmp=a.resume_file.with_suffix(".tmp")
            torch.save({"fingerprint":fingerprint,"weights":[m.detach().cpu() for m in masters],"trails":model.model.trails.detach().cpu(),"optimizer":opt.state_dict(),"metrics":metrics,"rng":torch.get_rng_state()},tmp)
            tmp.replace(a.resume_file)
        if a.budget_minutes and step<a.steps:
            mean_step=sum(m["step_seconds"] for m in metrics)/len(metrics)
            projected=time.monotonic()-start+mean_step*(a.steps-step)+eval_seconds+60
            print("RUNTIME_PROJECTION",{"projected_seconds":round(projected,1),"budget_seconds":a.budget_minutes*60},flush=True)
            if projected>a.budget_minutes*60:
                raise RuntimeError("Measured compute budget insufficient for the complete paired pilot. Use CUDA with the same script; no partial checkpoint will be published.")
    del opt,masters
    model.zero_grad(set_to_none=True)
    # Evaluate CPU weights after rounding to the intended BF16 export precision,
    # while retaining FP32 computation. The trail buffer stays FP32.
    if device.type=="cpu":
        with torch.no_grad():
            for _,param in selected: param.copy_(param.to(torch.bfloat16).float())
    after=val_loss(model,valid,device)
    print("HELD OUT AFTER",after,flush=True)
    final=evaluate(model,tok,items,device)
    progress("post_training_evaluation.json",{"validation_loss":after,"benchmarks":final,"steps":len(metrics)})
    assert math.isfinite(before) and math.isfinite(after)
    trainable=sum(p.numel() for _,p in selected)
    improvement=after<before
    # Same fresh examples before and after, never optimize against benchmark labels.
    before_correct=sum(v["correct"] for v in baseline.values())
    after_correct=sum(v["correct"] for v in final.values())
    # Small-sample release gate: learning improvement and no aggregate regression.
    # No claim of scientific competence or statistically meaningful superiority.
    eligible=improvement and after_correct>=before_correct and all(v["n"]==a.samples for v in final.values()) and all(final[k]["correct"]>=baseline[k]["correct"] for k in final)
    report={"status":"bounded_multidisciplinary_continuation_pilot","start_revision":START,"previous_training_tokens":previous.get("cumulative_training_tokens",previous["post_migration_training_tokens"]),"cumulative_training_tokens":previous.get("cumulative_training_tokens",previous["post_migration_training_tokens"])+sum(r["targets"] for r in metrics),"optimizer":"AdamW FP32 master weights" if separate_masters else "AdamW native FP32 parameters","compute_dtype":str(compute_dtype),"export_dtype":"bfloat16","learning_rate":2e-4,"post_migration_optimizer_steps":len(metrics),"post_migration_training_tokens":sum(r["targets"] for r in metrics),"sequence_targets":a.seq,"trainable_parameters":trainable,"total_parameters":sum(p.numel() for p in model.parameters()),"trainable_names":[n for n,_ in selected],"frozen_backbone":True,"validation_loss_before":before,"validation_loss_after":after,"validation_perplexity_before":math.exp(before),"validation_perplexity_after":math.exp(after),"validation_targets":len(valid)*a.seq,"train_documents":[m for _,m in train],"validation_documents":[m for _,m in valid],"metrics":metrics,"corpus_manifest_sha256":sha(a.corpus/"source_manifest.json"),"limitations":"Document holdout, prior pilot documents excluded, exact 13-word benchmark-overlap filter. Some software documents were seen during tokenizer training. Partial parameter training; inherited contamination and near-duplicates remain possible."}
    evaluation={"status":"sampled_scientific_benchmarks","samples_per_benchmark":a.samples,"seed":SEED,"protocol":"Zero-shot summed conditional log-likelihood of answer label for PubMedQA and GPQA; greedy max 8 new tokens and strict numeric extraction for GSM8K. Not official full benchmark protocols.","sources":meta,"before":baseline,"after":final,"aggregate_correct_before":before_correct,"aggregate_correct_after":after_correct,"limitations":"Fresh deterministic samples exclude prior pilot IDs. No statistical superiority claimed. Exact overlap screening on new corpus does not rule out paraphrase or inherited contamination."}
    a.out.mkdir(parents=True,exist_ok=False)
    for name in manifest["files"]:
        if name.endswith(".safetensors") or name in ("config.json","generation_config.json","README.md","training_manifest.json","evaluation_results.json"):continue
        target=a.out/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/name,target)
    # Keep FP32 C2 trail state; save weights as BF16 for the same release format.
    trails=model.model.trails.detach().float().clone()
    model.to(torch.bfloat16)
    model.model.trails=trails
    model.save_pretrained(a.out,safe_serialization=True,max_shard_size="5GB")
    for name in ("phase3_validation.json","router_ablation.json","dataset_audit.json","corpus_manifest.json"):
        shutil.copy2(a.research_dir/name,a.out/name)
    # Save the previous measured report, without duplicating previous weights.
    dump(a.out/"previous_pilot_summary.json",{"revision":START,"training":{k:v for k,v in previous.items() if k not in ("metrics","train_documents","validation_documents","trainable_names")},"evaluation":{side:{k:{x:y for x,y in v.items() if x!="predictions"} for k,v in previous_eval[side].items()} for side in ("before","after")}})
    tok.save_pretrained(a.out)
    dump(a.out/"training_manifest.json",report)
    dump(a.out/"evaluation_results.json",evaluation)
    dump(a.out/"pilot_release_gate.json",{"eligible_for_research_main":eligible,"heldout_loss_improved":improvement,"aggregate_benchmark_nonregression":after_correct>=before_correct,"each_benchmark_nonregression":all(final[k]["correct"]>=baseline[k]["correct"] for k in final),"full_pretraining":False,"scientific_competence_established":False})
    card=(source/"README.md").read_text()
    header=card.split("---",2)[1]
    table="\n".join(f"| {k} | {baseline[k]['correct']}/{baseline[k]['n']} | {v['correct']}/{v['n']} |" for k,v in final.items())
    card="---"+header+"---\n\n# TRIMORIOUS BIO v2.2 — multidisciplinary continuation pilot\n\n**Research checkpoint only. Not a production scientific or clinical assistant. Version remains 2.2.**\n\n"
    card+=f"Architecture: 1.229B total parameters, 32,768 byte-level BPE tokens, 16 Q / 4 KV heads, 18 layers, RMSNorm, RoPE and Top-2 SwiGLU C2. BF16 weights, 2,048 configured context, no KV cache. Starting checkpoint: {START}. The token embeddings/head and C2 state were initialized during migration and then trained in the preceding pilot.\n\n"
    card+=f"Post-migration pilot: {len(metrics)} optimizer steps, {report['post_migration_training_tokens']:,} target tokens, {trainable:,} trainable parameters; frozen expert/attention backbone. Compute precision {compute_dtype}, BF16 export. Scientific software documentation and openly licensed full-text papers, pinned and documented. Cumulative measured targets: {report['cumulative_training_tokens']:,}. Held-out loss {before:.4f} → {after:.4f} on {report['validation_targets']:,} targets. The tokenizer previously saw the software-documentation corpus; the paper collection is new. Prior pilot documents were excluded. This is not large-scale pretraining.\n\n"
    card+="## Sampled benchmark results\n\n| Benchmark | Before | After |\n|---|---:|---:|\n"+table+"\n\n"
    card+="These are small deterministic samples, not full official benchmark scores. PubMedQA/GPQA score answer-label likelihood; GSM8K uses greedy numeric generation. No claim of scientific competence or superiority to Galactica. See evaluation_results.json for source hashes, protocol, predictions and invalid outputs; training_manifest.json for measured learning and provenance.\n\n"
    card+="## Research engineering evidence\n\nSee phase3_validation.json for the parent checkpoint context and architecture tests, router_ablation.json for small-scale controlled B/C1/C2 comparisons, dataset_audit.json for legacy dataset audit, and corpus_manifest.json for sources, document-level provenance and token counts. The router experiment is on a small proxy, not proof of improvement at full scale.\n\n"
    card+="## Loading\n\nReview the custom modeling code and pin the exact published commit before enabling trust_remote_code.\n\n```python\nfrom transformers import AutoTokenizer, AutoModelForCausalLM\nrepo = 'roime81/trimorious-22-bio-TRIMORIOUS_BIO_v2.2'\nrevision = '<verified commit SHA>'\ntok = AutoTokenizer.from_pretrained(repo, revision=revision)\nmodel = AutoModelForCausalLM.from_pretrained(repo, revision=revision, trust_remote_code=True)\n```\n\n"
    card+="## Limitations\n\nInsufficient training for dependable research or clinical use. Inherited data and weight provenance remain unverified. Further multidisciplinary pretraining, scientific benchmarks, independent validation and safety evaluation are required. Source notices are retained. No blanket commercial rights guarantee.\n"
    (a.out/"README.md").write_text(card,encoding="utf-8")
    dump(a.out/"release_manifest.json",{"model":REPO,"version":"2.2","status":"scientific_pilot","parent_candidate":START,"github_commit":os.environ.get("GITHUB_SHA"),"files":{str(f.relative_to(a.out)):sha(f) for f in sorted(a.out.rglob("*")) if f.is_file()}})
    print("PILOT_RESULT",json.dumps({"steps":len(metrics),"tokens":report["post_migration_training_tokens"],"trainable_parameters":trainable,"validation_before":before,"validation_after":after,"benchmark_before":before_correct,"benchmark_after":after_correct,"eligible":eligible}),flush=True)
if __name__=="__main__":main()
