"""Materialize candidate corpus, not training approval. No automatic rights clearance."""
import hashlib,json,re
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer
from huggingface_hub import HfApi
MODEL="roime81/trimorious-22-bio-TRIMORIOUS_BIO_v2.2"
REV="0f44fe35163cfbe98b61a8076cd209fbcb9509c0"
SOURCES=[
 ("common-pile/project_gutenberg","01dc90a5002f8977c7fb03a372c14bca29c65cf1",5400000,"language"),
 ("common-pile/peS2o","2caeba1585aaafa3c965410d80af85b09ed11cd9",2250000,"science")]
def main():
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,trust_remote_code=True)
    api=HfApi();out=Path("universe-candidates");out.mkdir(exist_ok=False)
    seen=set();summary={}
    with (out/"review-registry.jsonl").open("w") as f:
        for repo,rev,budget,category in SOURCES:
            assert api.dataset_info(repo,revision=rev).sha==rev
            count=0;capacity=0
            for i,row in enumerate(load_dataset(repo,revision=rev,split="train",streaming=True)):
                if i>=20000 or capacity>=budget:break
                meta=row.get("metadata",{})
                if isinstance(meta,str):meta=json.loads(meta)
                if not isinstance(meta,dict):continue
                text=row.get("text");doc=str(row.get("id") or "")
                if not isinstance(text,str) or len(text)<200 or not doc or "\ufffd" in text:continue
                if category=="language":
                    if str(meta.get("language","")).lower() not in ("en","english") or meta.get("license")!="Public Domain":continue
                    url=meta.get("url");lic=meta.get("license")
                else:
                    lic=meta.get("oa_license");url=meta.get("oa_url")
                    if lic not in ("CCBY","pd"):continue
                if not url:continue
                h=hashlib.sha256(text.encode()).hexdigest()
                n=hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()
                if n in seen:continue
                seen.add(n)
                prefix=text[:32768]
                ids=tok.encode(prefix,add_special_tokens=False,verbose=False)
                targets=max(0,len(ids)-1)
                if not targets:continue
                group=hashlib.sha256((repo+"\0"+doc).encode()).hexdigest()
                record={"source":repo,"revision":rev,"id":doc,"sha256":h,"normalized_sha256":n,"reported_license":lic,"source_url":url,"title":meta.get("title"),"category":category,"prefix_targets":targets,"split":"validation" if int(group[:8],16)%10==0 else "train","training_approved":False,"review_required":["original rights and jurisdiction","attribution","language","benchmark contamination"]}
                f.write(json.dumps(record,ensure_ascii=False)+"\n")
                capacity+=targets;count+=1
            summary[category]={"documents":count,"candidate_prefix_targets":capacity,"target":budget,"met":capacity>=budget}
    (out/"summary.json").write_text(json.dumps({"sources":summary,"training_approved":False,"approved_targets":0},indent=2))
    print("UNIVERSE_CANDIDATES",json.dumps(summary))
if __name__=="__main__":main()
