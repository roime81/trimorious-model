import sys,json,hashlib,collections
from pathlib import Path
from datasets import load_dataset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from candidate.universe_contamination import Exclusion
from multidisciplinary_pilot import benchmark_items
def main():
    groups,meta=benchmark_items(0)
    expected={"PubMedQA":500,"GPQA Diamond":198,"GSM8K":1319}
    if {k:len(v) for k,v in groups.items()}!=expected:raise ValueError("benchmark coverage")
    index=Exclusion([{"benchmark":k,"revision":meta[k]["data_sha256"],"id":str(r["id"]),"prompt":p} for k,items in groups.items() for r in items for p in {r["prompt"],r["prompt"].split("Question: ",1)[-1].split("\n",1)[0]}])
    registry=Path("inputs/review-registry.jsonl")
    pools=collections.defaultdict(dict)
    for line in registry.open():
        r=json.loads(line);pools[(r["source"],r["revision"])][r["id"]]=r
    counts=collections.Counter()
    with Path("universe-document-screening.jsonl").open("w") as out:
        for (source,rev),pending in pools.items():
            for i,row in enumerate(load_dataset(source,revision=rev,split="train",streaming=True)):
                if not pending or i>=20000:break
                doc=str(row.get("id") or "")
                if doc not in pending:continue
                r=pending.pop(doc);t=row["text"]
                if hashlib.sha256(t.encode()).hexdigest()!=r["sha256"]:raise ValueError("document hash mismatch")
                hits=index.matches(t)
                r.update(benchmark_screened=True,overlap_matches=hits,training_approved=False)
                counts[r["category"]+(":rejected" if hits else ":retained")]+=1
                out.write(json.dumps(r)+"\n")
            if pending:raise ValueError("missing registered documents: "+str(len(pending)))
    Path("universe-document-screening-report.json").write_text(json.dumps({"counts":dict(counts),"benchmark_sources":meta,"registry_sha256":hashlib.sha256(registry.read_bytes()).hexdigest(),"training_approved":False,"limitations":"Full text lexical screening only; no rights clearance or raw text redistribution."},indent=2))
    print("UNIVERSE_DOCUMENT_SCREEN",json.dumps(dict(counts)),flush=True)
if __name__=="__main__":main()
