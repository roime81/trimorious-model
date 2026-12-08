"""Stage B candidate acquisition. Not approved training data."""
import json,hashlib
from collections import Counter
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi
SOURCES=[
("common-pile/project_gutenberg","01dc90a5002f8977c7fb03a372c14bca29c65cf1",1000),
("common-pile/peS2o","2caeba1585aaafa3c965410d80af85b09ed11cd9",100)]
def main():
    api=HfApi()
    report=[]
    seen=set()
    for repo,rev,limit in SOURCES:
        if api.dataset_info(repo,revision=rev).sha!=rev:raise RuntimeError("Revision mismatch")
        ds=load_dataset(repo,revision=rev,split="train",streaming=True)
        counts=Counter()
        for i,row in enumerate(ds):
            if i>=10000:break
            meta=row.get("metadata",{})
            if isinstance(meta,str):meta=json.loads(meta)
            if not isinstance(meta,dict):continue
            t=row.get("text")
            if not isinstance(t,str) or len(t)<200 or "\ufffd" in t:continue
            h=hashlib.sha256(" ".join(t.casefold().split()).encode()).hexdigest()
            if h in seen:continue
            if repo.endswith("project_gutenberg"):
                if meta.get("license")!="Public Domain" or str(meta.get("language","")).lower() not in ("en","english"):continue
                if not meta.get("url") or not meta.get("title"):continue
                status="jurisdiction_and_edition_review_required"
            else:
                status="license_version_language_and_attribution_review_required"
            seen.add(h)
            counts[status]+=1
            counts["characters"]+=len(t)
            counts["documents"]+=1
            if counts["documents"]>=limit:break
        if counts["documents"]!=limit:raise RuntimeError(f"Insufficient candidates: {repo}: {counts}")
        report.append({"source":repo,"revision":rev,"counts":dict(counts),"training_approved":False})
    Path("stage-b-review.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
if __name__=="__main__":main()
