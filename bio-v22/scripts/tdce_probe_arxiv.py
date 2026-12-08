"""Bounded source evidence probe; never grants clearance from metadata alone."""
import argparse,json,hashlib,time,urllib.request,urllib.parse,xml.etree.ElementTree as ET
from pathlib import Path
from datasets import load_dataset
REV="963fe980c55b353980653f1a27c1dc0c8a2d7058"
def main():
    p=argparse.ArgumentParser();p.add_argument("--limit",type=int,default=20);a=p.parse_args()
    if not 1<=a.limit<=100:raise ValueError("bounded probe")
    out=[]
    for row in load_dataset("common-pile/arxiv_papers",revision=REV,split="train",streaming=True):
        if len(out)>=a.limit:break
        meta=row.get("metadata",{})
        if isinstance(meta,str):
            try:meta=json.loads(meta)
            except ValueError:meta={}
        out.append({"id":str(row.get("id")),"metadata":meta,"fields":sorted(row),"text_sha256":hashlib.sha256(row["text"].encode()).hexdigest(),"training_approved":False})
    Path("tdce-arxiv-probe.json").write_text(json.dumps(out,indent=2,default=str))
    print("TDCE_PROBE",json.dumps({"records":len(out),"metadata_keys":sorted({k for r in out for k in r["metadata"]})}))
if __name__=="__main__":main()
