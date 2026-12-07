"""Full available test split evaluation on three immutable v2.2 checkpoints.

Same zero-shot answer-label / eight-token numeric generation protocol as pilots.
Not the official leaderboard harness. Malformed GPQA items are explicitly
accounted for, never silently discarded. No training or weight modification.
"""
import argparse,csv,hashlib,io,json,math,random,sys,time
from pathlib import Path
import torch
from transformers import AutoTokenizer,GenerationConfig
from huggingface_hub import snapshot_download
from multidisciplinary_pilot import (REPO,PUB,GSM,GPQA,download,normalize_num,extract_number,encode,score_options,sha,dump,read,TrimoriousBioForCausalLM)

REVISIONS={
    "before":"676e22128634cc795d12bc6fa8f6e3acd8525e2d",
    "after_first_pilot":"9c2878807ce493d3363965c11e9913180fc18671",
    "current":"6dfa6bfacb25a2009b70a7600205a98adf8d5c10",
}
EXPECTED={"PubMedQA":500,"GPQA Diamond":198,"GSM8K":1319}
SHARDS=8
SEED=20261207
PROTOCOL="Full test-set coverage, zero-shot conditional answer-label log likelihood (PubMedQA/GPQA Diamond), greedy final-number-only generation with at most 8 new tokens and strict numeric parsing (GSM8K). Same protocol family as the pilots, not official leaderboard settings. FP32 CPU compute on published BF16 weights. No tools or training."
def items():
    raw,ph=download(PUB+"ori_pqal.json");truth,th=download(PUB+"test_ground_truth.json")
    data=json.loads(raw);gold=json.loads(truth)
    assert set(gold)<=set(data),"Missing PubMedQA test IDs"
    pub=[]
    for key in sorted(gold):
        row=data[key];answer=gold[key].lower()
        assert answer in ("yes","no","maybe")
        pub.append({"id":str(key),"prompt":"Research abstract:\n"+"\n".join(row["CONTEXTS"])+"\nQuestion: "+row["QUESTION"]+"\nAnswer yes, no, or maybe.\nAnswer:","choices":["yes","no","maybe"],"gold":answer})
    raw,gh=download(GPQA);rows=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))));gp=[]
    for i,row in enumerate(rows):
        opts=[row["Correct Answer"]]+[row["Incorrect Answer "+str(k)] for k in (1,2,3)]
        vals=[(v or "").strip().casefold() for v in opts]
        valid=all(vals) and len(set(vals))==4
        # Index is unique even if upstream Record ID is duplicated.
        record={"id":str(i),"source_id":row.get("Record ID"),"malformed":not valid}
        if valid:
            order=list(range(4));random.Random(SEED+i).shuffle(order)
            labels=list("ABCD")
            record.update(prompt="Question: "+row["Question"]+"\n"+"\n".join(k+". "+opts[j] for k,j in zip(labels,order))+"\nAnswer with A, B, C, or D.\nAnswer:",choices=labels,gold=labels[order.index(0)])
        gp.append(record)
    raw,mh=download(GSM);rows=[json.loads(line) for line in raw.splitlines() if line];gsm=[]
    for i,row in enumerate(rows):
        answer=normalize_num(row["answer"].split("####")[-1]);assert answer is not None
        gsm.append({"id":str(i),"prompt":"Question: "+row["question"]+"\nGive only the final number.\nAnswer:","gold":answer})
    data={"PubMedQA":pub,"GPQA Diamond":gp,"GSM8K":gsm}
    counts={k:len(v) for k,v in data.items()}
    assert counts==EXPECTED,("Unexpected full test counts",counts,EXPECTED)
    for k,v in data.items():assert len({r["id"] for r in v})==len(v),k
    meta={"PubMedQA":{"source":PUB,"data_sha256":ph,"test_ids_sha256":th,"total":len(pub)},"GPQA Diamond":{"source":GPQA,"data_sha256":gh,"total":len(gp),"malformed":sum(r["malformed"] for r in gp)},"GSM8K":{"source":GSM,"data_sha256":mh,"total":len(gsm)}}
    return data,meta
def batch_gsm(model,tok,examples):
    # Left-pad to a common width and supply attention masks; EOS stops each row.
    # For causal attention, padding positions are masked and RoPE uses mask cumsum.
    seqs=[encode(tok,x["prompt"]) for x in examples]
    width=max(map(len,seqs))
    ids=torch.tensor([[tok.pad_token_id]*(width-len(s))+s for s in seqs])
    mask=torch.tensor([[0]*(width-len(s))+[1]*len(s) for s in seqs])
    out=model.generate(ids,attention_mask=mask,max_new_tokens=8,do_sample=False,use_cache=False,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
    results=[]
    for item,row in zip(examples,out):
        raw=tok.decode(row[width:],skip_special_tokens=True)
        pred=extract_number(raw)
        results.append({"id":item["id"],"gold":item["gold"],"prediction":pred,"generated_text":raw,"correct":pred==item["gold"],"status":"scored" if pred is not None else "invalid_generation"})
    return results
def evaluate(model,tok,group,benchmark):
    results=[];valid=[]
    for item in group:
        if item.get("malformed"):
            results.append({"id":item["id"],"source_id":item.get("source_id"),"status":"malformed_source","prediction":None,"correct":False});continue
        if not 0<len(encode(tok,item["prompt"]))<=model.config.max_position_embeddings-16:
            results.append({"id":item["id"],"gold":item["gold"],"status":"context_limit","prediction":None,"correct":False});continue
        valid.append(item)
    if benchmark=="GSM8K":
        # Length sorting reduces padding overhead; order is restored by ID.
        valid.sort(key=lambda x:len(encode(tok,x["prompt"])))
        for i in range(0,len(valid),4):
            results.extend(batch_gsm(model,tok,valid[i:i+4]))
            if i%40==0:print("GSM8K progress",i,len(valid),flush=True)
    else:
        for i,item in enumerate(valid):
            pred,scores=score_options(model,tok,item,"cpu")
            results.append({"id":item["id"],"gold":item["gold"],"prediction":pred,"scores":scores,"correct":pred==item["gold"],"status":"scored"})
            if i%25==0:print(benchmark,"progress",i,len(valid),flush=True)
    assert len(results)==len(group) and {r["id"] for r in results}=={r["id"] for r in group}
    byid={r["id"]:r for r in results}
    return [byid[r["id"]] for r in group]
def main():
    p=argparse.ArgumentParser();p.add_argument("--revision",choices=list(REVISIONS),required=True);p.add_argument("--shard",type=int,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    assert 0<=a.shard<SHARDS
    torch.set_num_threads(4);torch.manual_seed(SEED)
    started=time.monotonic()
    data,meta=items()
    print("FULL_TEST_COUNTS",json.dumps(meta),flush=True)
    rev=REVISIONS[a.revision]
    source=Path(snapshot_download(REPO,revision=rev,token=False))
    manifest=read(source/"release_manifest.json")
    assert manifest["version"]=="2.2"
    assert all(sha(source/name)==h for name,h in manifest["files"].items())
    local=Path(__file__).resolve().parents[1]/"candidate"
    for f in ("configuration_trimorious.py","modeling_trimorious.py"):
        assert sha(source/f)==sha(local/f),"Reviewed source mismatch: "+f
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
    model,info=TrimoriousBioForCausalLM.from_pretrained(source,local_files_only=True,torch_dtype=torch.float32,output_loading_info=True)
    for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"):assert not info.get(k),info
    assert len(tok)==model.config.vocab_size==32768
    model.eval()
    model.generation_config=GenerationConfig(pad_token_id=tok.pad_token_id,bos_token_id=tok.bos_token_id,eos_token_id=tok.eos_token_id,use_cache=False,do_sample=False)
    # Check that batch padding preserves last-position logits for real inputs.
    with torch.inference_mode():
        x=torch.tensor([[5,6,7]]);pad=torch.tensor([[tok.pad_token_id,5,6,7]])
        torch.testing.assert_close(model(x).logits[0,-1],model(pad,attention_mask=torch.tensor([[0,1,1,1]])).logits[0,-1],rtol=1e-3,atol=1e-3)
        results={}
        for k,v in data.items():
            group=v[a.shard::SHARDS]
            results[k]=evaluate(model,tok,group,k)
            print("SHARD_RESULT",a.revision,a.shard,k,len(group),sum(r["correct"] for r in results[k]),flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    dump(a.out,{"revision_key":a.revision,"revision":rev,"shard":a.shard,"shards":SHARDS,"protocol":PROTOCOL,"sources":meta,"expected_ids":{k:[r["id"] for r in v] for k,v in data.items()},"results":results,"seconds":time.monotonic()-started})
if __name__=="__main__":main()
