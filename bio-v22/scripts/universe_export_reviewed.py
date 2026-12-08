"""Fail-closed export; review decisions must be supplied independently."""
import argparse,json,hashlib,sqlite3,collections
from pathlib import Path
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--ledger",type=Path,required=True)
    p.add_argument("--curriculum",type=Path,required=True)
    p.add_argument("--decisions",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    decisions=json.loads(a.decisions.read_text())
    if not decisions:raise ValueError("No explicit review decisions")
    records=[];seen=set();counts=collections.Counter()
    def accept(r):
        h=hashlib.sha256(r["text"].encode()).hexdigest()
        d=decisions.get(h)
        if not d or d.get("training_approved") is not True:return
        if not d.get("review_reference") or not d.get("attribution") or d.get("license") not in ("cc0-1.0","cc-by-4.0","cc-by-3.0","public-domain"):raise ValueError("Incomplete rights decision")
        if r.get("benchmark_screened") is not True or r.get("overlap_matches"):raise ValueError("Screening evidence missing")
        if h in seen:raise ValueError("Duplicate text")
        if r.get("category") not in ("language","science","math","instruction") or r.get("split") not in ("train","validation"):raise ValueError("Invalid category/split")
        seen.add(h);r.update(d,sha256=h,training_approved=True)
        records.append(r);counts[r["category"]+":"+r["split"]]+=1
    with sqlite3.connect(a.ledger) as db:
        for (raw,) in db.execute("SELECT record FROM corpus ORDER BY hash"):accept(json.loads(raw))
    for line in a.curriculum.open():
        r=json.loads(line);r["text"]=json.dumps({"prompt":r["prompt"],"answer":r["answer"]},sort_keys=True,ensure_ascii=False);accept(r)
    if not records:raise ValueError("No cleared records")
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/"documents.jsonl").open("w") as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False)+"\n")
    (a.out/"manifest.json").write_text(json.dumps({"records":[{k:v for k,v in r.items() if k!="text"} for r in records],"counts":dict(counts),"decisions_sha256":hashlib.sha256(a.decisions.read_bytes()).hexdigest(),"capacity_verified":False},indent=2))
    print(json.dumps(dict(counts)))
if __name__=="__main__":main()
