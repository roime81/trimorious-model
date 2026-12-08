"""Assemble only explicitly reviewed documents; bounded, resumable SQLite ledger."""
import argparse,hashlib,json,sqlite3
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--registry",required=True)
    p.add_argument("--ledger",required=True)
    p.add_argument("--limit",type=int,default=1000)
    p.add_argument("--scan-limit",type=int,default=10000)
    a=p.parse_args()
    if not 1<=a.limit<=100000 or not a.limit<=a.scan_limit<=1000000:raise ValueError("invalid bounds")
    rows=json.loads(Path(a.registry).read_text())
    approved={}
    for r in rows:
        if r.get("training_approved") is not True:continue
        for k in ("source","revision","id","sha256","license","attribution","review_reference"):
            if not r.get(k):raise ValueError("missing "+k)
        if r["license"] not in ("cc0-1.0","cc-by-3.0","cc-by-4.0","public-domain"):raise ValueError("unsupported license")
        approved.setdefault((r["source"],r["revision"]),{})[str(r["id"])]=r
    if not approved:raise ValueError("No reviewed documents")
    db=sqlite3.connect(a.ledger)
    db.execute("CREATE TABLE IF NOT EXISTS corpus (hash TEXT PRIMARY KEY, normalized_hash TEXT UNIQUE, record TEXT NOT NULL)")
    api=HfApi(); added=0
    for (repo,rev),records in approved.items():
        if api.dataset_info(repo,revision=rev).sha!=rev:raise ValueError("revision mismatch")
        for i,row in enumerate(load_dataset(repo,revision=rev,split="train",streaming=True)):
            if i>=a.scan_limit or added>=a.limit:break
            r=records.get(str(row.get("id")))
            if r is None:continue
            t=row.get("text")
            if not isinstance(t,str):raise ValueError("invalid text")
            h=hashlib.sha256(t.encode()).hexdigest()
            if h!=r["sha256"]:raise ValueError("content changed")
            norm=hashlib.sha256(" ".join(t.casefold().split()).encode()).hexdigest()
            cur=db.execute("INSERT OR IGNORE INTO corpus VALUES (?,?,?)",(h,norm,json.dumps(dict(r,text=t),ensure_ascii=False)))
            added+=cur.rowcount
            db.commit()
    print(json.dumps({"added":added,"total":db.execute("SELECT COUNT(*) FROM corpus").fetchone()[0],"release_approved":False}))
if __name__=="__main__":main()
