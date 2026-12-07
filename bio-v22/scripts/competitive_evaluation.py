"""Full-source comparison of pinned Trimorious and Galactica research baseline.
Strict bounded protocols, not official leaderboard reproduction. No training.
HumanEval generated code executes ONLY in isolated, resource-limited containers.
"""
import argparse,ast,collections,gzip,hashlib,json,math,os,re,subprocess,time,uuid
from decimal import Decimal,InvalidOperation
from pathlib import Path
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT","60")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT","120")
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download,snapshot_download
from transformers import AutoTokenizer,AutoModelForCausalLM,GenerationConfig
from train_math_science import snapshot
from multidisciplinary_pilot import REPO,sha,read,dump,download,score_options,encode,TrimoriousBioForCausalLM
import full_benchmark as legacy
MODELS={"trimorious":(REPO,"f3d68be5c4323411fb98352187efd538960f03f2"),"galactica":("facebook/galactica-1.3b","241c2933133be42da3bfbf11388af23a629f7b7c")}
MATH=("HuggingFaceH4/MATH-500","33b8b6415e2c3765cb6b0ac1a63b550167e7eb87")
MMLU=("TIGER-Lab/MMLU-Pro","9126953e3e196ff1073499437322f9e2c51ed79a")
SCI=("xw27/scibench","93931252bc1b71d495e67390235940643d926958")
SCI_FILES=("atkins","calculus","chemmc","class","diff","fund","matter","quan","stat","thermo")
HUMAN="https://raw.githubusercontent.com/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz"
SHARDS=16
PROTOCOL={"legacy":legacy.PROTOCOL,"MMLU-Pro":"Zero-shot conditional answer-label log likelihood; all test items; no CoT or demonstrations.","MATH-500":"Greedy answer-only, 32 tokens; whitespace/dollar/outer boxed normalization and exact string comparison. No symbolic equivalence: conservative lower-bound proxy, not official score.","SciBench":"All ten pinned non-solution text files; numeric-only greedy 32 tokens; finite scalar reference and prediction, relative tolerance 5% with absolute tolerance 1e-8; reference not parseable marked unscorable and counted incorrect in full denominator.","HumanEval":"One greedy code completion, max 128 new tokens, standard tests in restricted no-network non-root Docker container; syntax-invalid and timeouts fail; no host code execution. Bounded pass@1 proxy."}
def hubfile(repo,rev,name):
    return Path(hf_hub_download(repo,name,repo_type="dataset",revision=rev,token=False,etag_timeout=60))
def hash_rows(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def items():
    data={};meta={}
    f=hubfile(*MATH,"test.jsonl");rows=[json.loads(x) for x in f.read_text().splitlines() if x]
    assert len(rows)==500
    data["MATH-500"]=[{"id":str(i),"prompt":"Question: "+r["problem"]+"\nGive only the final mathematical answer.\nAnswer:","gold":str(r["answer"])} for i,r in enumerate(rows)]
    meta["MATH-500"]={"repo":MATH[0],"revision":MATH[1],"file_sha256":sha(f),"total":len(rows)}
    rows=list(load_dataset(MMLU[0],revision=MMLU[1],split="test",trust_remote_code=False))
    assert len(rows)==12032
    m=[]
    for r in rows:
        options=r["options"];labels=list("ABCDEFGHIJ")[:len(options)]
        assert 2<=len(labels)<=10 and r["answer"] in labels
        assert labels[r["answer_index"]]==r["answer"]
        m.append({"id":str(r["question_id"]),"prompt":"Question: "+r["question"]+"\n"+"\n".join(k+". "+str(v) for k,v in zip(labels,options))+"\nAnswer with one option letter.\nAnswer:","choices":labels,"gold":r["answer"],"category":r["category"]})
    data["MMLU-Pro"]=m;meta["MMLU-Pro"]={"repo":MMLU[0],"revision":MMLU[1],"row_sha256":hash_rows(rows),"total":len(m)}
    sc=[];hashes={}
    for name in SCI_FILES:
        f=hubfile(*SCI,name+".json");rows=json.loads(f.read_text());assert isinstance(rows,list) and rows
        hashes[name+".json"]=sha(f)
        for i,r in enumerate(rows):
            sc.append({"id":name+":"+str(i),"prompt":"Question: "+r["problem_text"]+"\nRequired answer unit: "+str(r.get("unit",""))+"\nGive only the final numerical value in the required unit.\nAnswer:","gold":str(r["answer_number"]),"category":name})
    data["SciBench"]=sc;meta["SciBench"]={"repo":SCI[0],"revision":SCI[1],"file_hashes":hashes,"total":len(sc),"split":"all ten non-solution text files"}
    raw,h=download(HUMAN);rows=[json.loads(x) for x in gzip.decompress(raw).splitlines() if x]
    assert len(rows)==164
    data["HumanEval"]=[{"id":r["task_id"],"prompt":r["prompt"],"test":r["test"],"entry_point":r["entry_point"]} for r in rows]
    meta["HumanEval"]={"source":HUMAN,"sha256":h,"total":len(rows)}
    for k,v in data.items():assert len({r["id"] for r in v})==len(v),k
    return data,meta
def load_model(key):
    name,rev=MODELS[key]
    if key=="trimorious":
        root=snapshot(rev);m=read(root/"release_manifest.json")
        assert all(sha(root/n)==v for n,v in m["files"].items())
        local=Path(__file__).resolve().parents[1]/"candidate"
        assert all(sha(root/n)==sha(local/n) for n in ("configuration_trimorious.py","modeling_trimorious.py"))
        model,info=TrimoriousBioForCausalLM.from_pretrained(root,local_files_only=True,torch_dtype=torch.float32,output_loading_info=True)
    else:
        root=Path(snapshot_download(name,revision=rev,token=False,max_workers=2,etag_timeout=60))
        # Standard OPT architecture only; PyTorch 2.7.1 weights-only load, no remote code.
        model,info=AutoModelForCausalLM.from_pretrained(root,trust_remote_code=False,local_files_only=True,torch_dtype=torch.float32,output_loading_info=True,weights_only=True)
    assert all(not info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")),info
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    assert tok.eos_token_id is not None and tok.pad_token_id is not None
    model.eval()
    model.generation_config=GenerationConfig(pad_token_id=tok.pad_token_id,bos_token_id=tok.bos_token_id,eos_token_id=tok.eos_token_id,use_cache=False,do_sample=False)
    return model,tok,{"repo":name,"revision":rev,"parameters":sum(p.numel() for p in model.parameters())}
def norm_math(s):
    s=s.strip().strip("$").strip()
    if s.startswith(r"\boxed{") and s.endswith("}"):s=s[7:-1]
    return re.sub(r"\s+","",s).replace(r"\left","").replace(r"\right","").rstrip(".")
def number(s):
    s=s.strip().replace(",","")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?",s):return None
    try:
        v=float(Decimal(s));return v if math.isfinite(v) else None
    except (ValueError,OverflowError,InvalidOperation):return None
def batch_generate(model,tok,group,new):
    ids=[encode(tok,r["prompt"]) for r in group];w=max(map(len,ids))
    x=torch.tensor([[tok.pad_token_id]*(w-len(s))+s for s in ids])
    mask=torch.tensor([[0]*(w-len(s))+[1]*len(s) for s in ids])
    # Native OPT cache is allowed for inference speed, identical greedy protocol.
    cache=model.config.model_type=="opt"
    out=model.generate(x,attention_mask=mask,max_new_tokens=new,do_sample=False,use_cache=cache,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
    return [tok.decode(y[w:],skip_special_tokens=True) for y in out]
def choice_batch(model,tok,group):
    suffixes=[{label:encode(tok," "+label) for label in r["choices"]} for r in group]
    if not all(len(v)==1 for d in suffixes for v in d.values()):
        return [score_options(model,tok,r,"cpu")[0] for r in group]
    ids=[encode(tok,r["prompt"]) for r in group];w=max(map(len,ids))
    x=torch.tensor([[tok.pad_token_id]*(w-len(s))+s for s in ids])
    mask=torch.tensor([[0]*(w-len(s))+[1]*len(s) for s in ids])
    logits=model(x,attention_mask=mask,use_cache=False).logits[:,-1,:].float()
    assert torch.isfinite(logits).all()
    return [max(d,key=lambda k:float(logits[i,d[k][0]])) for i,d in enumerate(suffixes)]
def sandbox(prompt,completion,test,entry,image):
    # Stop at subsequent top-level definitions/comments, like a bounded function completion.
    completion=re.split(r"\n(?:def |class |if __name__|#|from |import |"+chr(96)*3+r")",completion,maxsplit=1)[0]
    code=prompt+completion
    try:ast.parse(code)
    except SyntaxError:return False,"syntax_invalid"
    # No credentials, host mounts, networking, privileges or writeable root.
    marker="TESTS_PASSED_"+uuid.uuid4().hex
    combined=code+"\n\n"+test+"\ncheck("+entry+")\nprint("+repr(marker)+")\n"
    name="human-eval-"+uuid.uuid4().hex
    args=["docker","run","--rm","--name",name,"--network","none","--read-only","--tmpfs","/tmp:rw,noexec,nosuid,size=16m","--cap-drop","ALL","--security-opt","no-new-privileges","--pids-limit","32","--memory","256m","--cpus","0.5","--user","65534:65534","--workdir","/tmp","-i",image,"python","-I","-"]
    try:
        result=subprocess.run(args,input=combined,text=True,capture_output=True,timeout=10)
        if result.returncode==125:raise RuntimeError("Sandbox infrastructure error: "+result.stderr[:300])
        ok=result.returncode==0 and marker in result.stdout.splitlines()
        return ok,"passed" if ok else "tests_failed"
    except subprocess.TimeoutExpired:return False,"timeout"
    finally:subprocess.run(["docker","rm","-f",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=15)
def evaluate(model,tok,name,group,image):
    results={};valid=[]
    new=128 if name=="HumanEval" else 32
    limit=min(2048,model.config.max_position_embeddings)
    for r in group:
        if len(encode(tok,r["prompt"]))+(16 if name=="MMLU-Pro" else new)>limit:
            results[r["id"]]={"id":r["id"],"prediction":None,"correct":False,"status":"context_limit"}
        else:valid.append(r)
    valid.sort(key=lambda r:len(encode(tok,r["prompt"])))
    with torch.inference_mode():
        i=0
        while i<len(valid):
            size=1 if len(encode(tok,valid[i]["prompt"]))>512 else 4
            batch=valid[i:i+size]
            if name=="MMLU-Pro":
                preds=choice_batch(model,tok,batch)
                for r,p in zip(batch,preds):results[r["id"]]={"id":r["id"],"gold":r["gold"],"prediction":p,"correct":p==r["gold"],"status":"scored","category":r["category"]}
            else:
                preds=batch_generate(model,tok,batch,new)
                for r,p in zip(batch,preds):
                    if name=="MATH-500":
                        g=norm_math(r["gold"]);pred=norm_math(p);ok=bool(pred) and pred==g;status="scored" if pred else "invalid_generation"
                    elif name=="SciBench":
                        g=number(r["gold"]);pred=number(p);ok=g is not None and pred is not None and math.isclose(g,pred,rel_tol=.05,abs_tol=1e-8)
                        status="unscorable_reference" if g is None else "invalid_generation" if pred is None else "scored"
                    else:
                        ok,status=sandbox(r["prompt"],p,r["test"],r["entry_point"],image);g=None;pred=p
                    results[r["id"]]={"id":r["id"],"gold":g,"prediction":pred,"correct":bool(ok),"status":status}
            i+=len(batch)
            if i%100<4 or i==len(valid):print("EXT_PROGRESS",name,i,len(valid),flush=True)
    assert set(results)=={r["id"] for r in group}
    return [results[r["id"]] for r in group]
def main():
    p=argparse.ArgumentParser();p.add_argument("--model",choices=list(MODELS),required=True);p.add_argument("--shard",type=int,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();assert 0<=a.shard<SHARDS
    torch.set_num_threads(4);torch.manual_seed(20261210)
    data,meta=items();model,tok,model_meta=load_model(a.model)
    image=subprocess.check_output(["docker","image","inspect","python:3.11-slim","--format","{{.Id}}"],text=True).strip()
    assert image.startswith("sha256:")
    # Sanity-check harness before running any model completions.
    assert sandbox("def f():\n","    return 2","def check(candidate):\n    assert candidate()==2","f",image)==(True,"passed")
    if a.model=="galactica":
        d,m=legacy.items();data.update(d);meta.update(m)
    results={}
    for k,v in data.items():
        group=v[a.shard::SHARDS]
        if k in ("PubMedQA","GPQA Diamond","GSM8K"):
            with torch.inference_mode():results[k]=legacy.evaluate(model,tok,group,k)
        else:results[k]=evaluate(model,tok,k,group,image)
        print("EXT_SHARD",a.model,a.shard,k,len(group),sum(r["correct"] for r in results[k]),flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    dump(a.out,{"model_key":a.model,"model":model_meta,"shard":a.shard,"shards":SHARDS,"source_metadata":meta,"expected_ids":{k:[r["id"] for r in v] for k,v in data.items()},"protocol":PROTOCOL,"sandbox_image_id":image,"results":results})
if __name__=="__main__":main()
