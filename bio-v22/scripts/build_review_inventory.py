"""Metadata-only review inventory. No training approval or text publication."""
import hashlib,json
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer
from huggingface_hub import HfApi
from stage_b_language_review import SOURCES
MODEL="roime81/trimorious-22-bio-TRIMORIOUS_BIO_v2.2"
REV="0f44fe35163cfbe98b61a8076cd209fbcb9509c0"
def main():
    api=HfApi()
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,trust_remote_code=True)
    seen=set()
    totals={}
    with Path("review-inventory.jsonl").open("x") as f:
        for repo,rev,limit in SOURCES:
            assert api.dataset_info(repo,revision=rev).sha==rev
            count=targets=0
            for i,row in enumerate(load_dataset(repo,revision=rev,split="train",streaming=True)):
                if i>=10000:break
                meta=row.get("metadata",{})
                if isinstance(meta,str):meta=json.loads(meta)
                t=row.get("text")
                if not isinstance(meta,dict) or not isinstance(t,str) or len(t)<200 or "\ufffd" in t:continue
                h=hashlib.sha256(" ".join(t.casefold().split()).encode()).hexdigest()
                if h in seen:continue
                if repo.endswith("project_gutenberg") and (meta.get("license")!="Public Domain" or str(meta.get("language","")).lower() not in ("en","english") or not meta.get("url") or not meta.get("title")):continue
                seen.add(h)
                # Bound tokenization to first 32768 characters per document.
                n=len(tok.encode(t[:32768],add_special_tokens=False,verbose=False))
                targets+=max(0,n-1)
                record={"source":repo,"revision":rev,"id":row.get("id"),"sha256":hashlib.sha256(t.encode()).hexdigest(),"normalized_sha256":h,"title":meta.get("title"),"url":meta.get("url") or meta.get("oa_url"),"reported_license":meta.get("license") or meta.get("oa_license"),"reported_language":meta.get("language"),"prefix_tokens":n,"prefix_characters":min(len(t),32768),"training_approved":False}
                f.write(json.dumps(record,ensure_ascii=False)+"\n")
                count+=1
                if count>=limit:break
            assert count==limit
            totals[repo]={"documents":count,"prefix_next_token_capacity":targets}
    Path("inventory-summary.json").write_text(json.dumps({"tokenizer_revision":REV,"sources":totals,"training_approved":False},indent=2))
    print(json.dumps(totals),flush=True)
if __name__=="__main__":main()
