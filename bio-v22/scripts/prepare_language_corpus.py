"""Prepare local licensed English documents; no network acquisition or publication."""
import argparse, hashlib, json, re, unicodedata
from pathlib import Path

LICENSES={"cc0-1.0","cc-by-4.0","cc-by-3.0","public-domain"}
def normalize(s):
    return " ".join(unicodedata.normalize("NFKC",s).casefold().split())
def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()
def shingles(s,n=13):
    w=re.findall(r"\w+",normalize(s))
    return {" ".join(w[i:i+n]) for i in range(len(w)-n+1)}
def prepare(rows, blocked):
    seen=set()
    for row in rows:
        if not all(isinstance(row.get(k),str) and row[k].strip() for k in ("source","revision","document_id","license","text","attribution")):
            raise ValueError("Missing source provenance")
        if not re.fullmatch(r"[0-9a-f]{40,64}",row["revision"]):
            raise ValueError("Immutable source revision required")
        if row["license"].lower() not in LICENSES:
            raise ValueError("License not allowlisted")
        if row.get("language")!="en":
            continue
        t=row["text"].strip()
        if len(t)<200 or len(t)>300000 or "\ufffd" in t or sum(c.isalpha() for c in t)/len(t)<0.55:
            continue
        h=digest(normalize(t))
        if h in seen or shingles(t)&blocked:
            continue
        seen.add(h)
        # Keep all chunks of a source document together.
        group=digest(row["source"]+"\0"+row["document_id"])
        yield dict(row,text=t,sha256=digest(t),normalized_sha256=h,split="validation" if int(group[:8],16)%10==0 else "train")
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--blocked-prompts",type=Path,required=True,help="JSON array of all development and benchmark prompts")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    prompts=json.loads(a.blocked_prompts.read_text())
    if not isinstance(prompts,list) or not prompts or not all(isinstance(x,str) and x.strip() for x in prompts):
        raise ValueError("Nonempty benchmark exclusion list required")
    blocked=set().union(*(shingles(x) for x in prompts))
    # Short prompts require exact normalized substring exclusion too.
    short=[normalize(x) for x in prompts if len(normalize(x).split())<13]
    with a.input.open(encoding="utf-8") as f:
        rows=list(prepare((r for r in map(json.loads,f) if not any(x in normalize(r.get("text","")) for x in short)),blocked))
    counts={s:sum(r["split"]==s for r in rows) for s in ("train","validation")}
    if not all(counts.values()):
        raise ValueError("Both document-disjoint splits required")
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/"documents.jsonl").open("w",encoding="utf-8") as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+"\n")
    manifest={"counts":counts,"input_sha256":hashlib.sha256(a.input.read_bytes()).hexdigest(),"blocked_sha256":hashlib.sha256(a.blocked_prompts.read_bytes()).hexdigest(),"records":[{k:v for k,v in r.items() if k!="text"} for r in rows],"limitations":"Metadata license and language claims require upstream verification; exact dedup and overlap only, no near-duplicate guarantee; token budgets not measured here."}
    (a.out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
if __name__=="__main__":main()
