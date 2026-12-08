"""Acquire candidate documents, not legally certified or publication-ready data."""
import argparse,json,re
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--sources",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--limit",type=int,default=100)
    p.add_argument("--scan-limit",type=int,default=10000)
    a=p.parse_args()
    if not 1<=a.limit<=10000 or not a.limit<=a.scan_limit<=1000000:raise ValueError("Invalid acquisition bounds")
    sources=json.loads(a.sources.read_text())
    api=HfApi()
    with a.out.open("x",encoding="utf-8") as f:
        for s in sources:
            if s.get("approved") is not True:raise ValueError("Source review required")
            rev=s["revision"]
            if not re.fullmatch("[0-9a-f]{40}",rev) or api.dataset_info(s["repo"],revision=rev).sha!=rev:raise ValueError("Invalid pinned revision")
            ds=load_dataset(s["repo"],name=s.get("config"),revision=rev,split=s.get("split","train"),streaming=True)
            count=0
            for i,row in enumerate(ds):
                if i>=a.scan_limit:break
                meta=row.get("metadata",{})
                if isinstance(meta,str):
                    try:meta=json.loads(meta)
                    except ValueError:continue
                if not isinstance(meta,dict):continue
                def field(key):
                    path=s["fields"][key].split(".")
                    val=row
                    for part in path:
                        if not isinstance(val,dict):return None
                        val=(meta if part=="metadata" and val is row else val.get(part))
                    return val
                r={k:field(k) for k in ("text","license","document_id","attribution","language")}
                if not all(isinstance(v,str) and v.strip() for v in r.values()):continue
                license_id=s.get("license_map",{}).get(r["license"],r["license"].lower())
                if license_id not in {"cc0-1.0","cc-by-4.0","cc-by-3.0","public-domain"} or r["language"]!="en":continue
                r.update(source=s["repo"],revision=rev,license=license_id,original_license=r["license"],source_review=s["review_reference"])
                f.write(json.dumps(r,ensure_ascii=False)+"\n")
                count+=1
                if count>=a.limit:break
            print(json.dumps({"source":s["repo"],"revision":rev,"accepted":count}),flush=True)
            if count<a.limit:raise RuntimeError("Insufficient eligible records; inspect metadata and source review")
if __name__=="__main__":main()
