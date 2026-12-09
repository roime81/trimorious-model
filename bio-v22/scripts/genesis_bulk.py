"""Acquire actual candidate text, never infer rights clearance."""
import argparse, hashlib, json, math, random
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer
from universe_prepare_candidates import MODEL, REV
from universe_curriculum import examples

def main():
    p=argparse.ArgumentParser()
    p.add_argument("category",choices=["language","science","math","instruction"])
    p.add_argument("--budget",type=int,required=True)
    a=p.parse_args()
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,trust_remote_code=True)
    out=Path("genesis-"+a.category);out.mkdir()
    seen=set();counts={"train":0,"validation":0};rows=0
    def source():
        if a.category in ("math","instruction"):
            for cat,g,q,ans in examples():
                if cat==a.category:
                    yield {"text":json.dumps({"prompt":q,"answer":ans}),"group":g,"source":"original-procedural-universe","reported_license":"original","answer":ans}
            return
        repo,rev=("common-pile/project_gutenberg","01dc90a5002f8977c7fb03a372c14bca29c65cf1") if a.category=="language" else ("common-pile/arxiv_papers","963fe980c55b353980653f1a27c1dc0c8a2d7058")
        for i,r in enumerate(load_dataset(repo,revision=rev,split="train",streaming=True)):
            if i>=20000:return
            m=r.get("metadata",{})
            if isinstance(m,str):m=json.loads(m)
            if not isinstance(m,dict):continue
            lic=str(m.get("license",""))
            if a.category=="language":
                if lic!="Public Domain" or str(m.get("language","")).lower() not in ("en","english"):continue
            elif not any(x in lic for x in ("creativecommons.org/licenses/by/4.0","creativecommons.org/licenses/by/3.0","creativecommons.org/publicdomain/zero/1.0")):continue
            t=r.get("text");doc=str(r.get("id") or "")
            if not isinstance(t,str) or len(t)<200 or not doc or not m.get("url"):continue
            yield {"text":t,"group":repo+":"+doc,"source":repo,"revision":rev,"document_id":doc,"reported_license":lic,"metadata":m}
    with (out/"documents.jsonl").open("w") as f:
        for r in source():
            if counts["train"]>=a.budget:break
            t=r["text"]
            h=hashlib.sha256(" ".join(t.casefold().split()).encode()).hexdigest()
            if h in seen:continue
            seen.add(h)
            split="validation" if int(hashlib.sha256(r["group"].encode()).hexdigest()[:8],16)%10==0 else "train"
            n=len(tok.encode(r.pop("answer",t),add_special_tokens=False,verbose=False))
            n=max(0,n-1) if a.category in ("language","science") else n+1
            if not n:continue
            r.update(category=a.category,split=split,sha256=hashlib.sha256(t.encode()).hexdigest(),candidate_targets=n,training_approved=False,benchmark_screened=False)
            f.write(json.dumps(r,ensure_ascii=False)+"\n");counts[split]+=n;rows+=1
    report={"category":a.category,"rows":rows,"candidate_targets":counts,"budget":a.budget,"met":counts["train"]>=a.budget,"approved_targets":0}
    (out/"summary.json").write_text(json.dumps(report,indent=2))
    print("GENESIS_BULK",json.dumps(report))
if __name__=="__main__":main()
