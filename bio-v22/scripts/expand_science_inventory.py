"""Candidate inventory only; no training clearance."""
import hashlib,json
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer
from huggingface_hub import HfApi
from build_review_inventory import MODEL,REV
REPO="common-pile/peS2o"
SOURCE_REV="2caeba1585aaafa3c965410d80af85b09ed11cd9"
TARGET=3000000
def main():
    assert HfApi().dataset_info(REPO,revision=SOURCE_REV).sha==SOURCE_REV
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,trust_remote_code=True)
    seen=set(); total=0; count=0
    with Path("science-expanded-inventory.jsonl").open("x") as f:
        for i,r in enumerate(load_dataset(REPO,revision=SOURCE_REV,split="train",streaming=True)):
            if i>=10000:break
            m=r.get("metadata",{})
            if isinstance(m,str):m=json.loads(m)
            t=r.get("text")
            if not isinstance(m,dict) or not isinstance(t,str) or len(t)<200 or "\ufffd" in t:continue
            if m.get("oa_license") not in ("CCBY","pd") or not m.get("oa_url") or not r.get("id"):continue
            h=hashlib.sha256(" ".join(t.casefold().split()).encode()).hexdigest()
            if h in seen:continue
            seen.add(h)
            n=max(0,len(tok.encode(t[:32768],add_special_tokens=False,verbose=False))-1)
            if not n:continue
            total+=n;count+=1
            f.write(json.dumps({"source":REPO,"revision":SOURCE_REV,"id":r["id"],"sha256":hashlib.sha256(t.encode()).hexdigest(),"normalized_sha256":h,"url":m["oa_url"],"reported_license":m["oa_license"],"prefix_next_token_capacity":n,"training_approved":False,"review_required":["license_version","language","attribution","jurisdiction"]})+"\n")
            if total>=TARGET:break
    report={"documents":count,"prefix_next_token_capacity":total,"target":TARGET,"training_approved":False,"tokenizer_revision":REV}
    Path("science-expanded-summary.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
    if total<TARGET:raise RuntimeError("Candidate budget not reached")
if __name__=="__main__":main()
