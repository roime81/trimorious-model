import json,sys,hashlib,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from candidate.universe_contamination import Exclusion
from multidisciplinary_pilot import benchmark_items
def main():
    groups,meta=benchmark_items(0)
    expected={"PubMedQA":500,"GPQA Diamond":198,"GSM8K":1319}
    if {k:len(v) for k,v in groups.items()}!=expected:raise ValueError("Unexpected benchmark coverage")
    rows=[]
    for k,items in groups.items():
        for r in items:
            prompt=r["prompt"]
            question=prompt.split("Question: ",1)[-1].split("\n",1)[0]
            for variant in {prompt,question}:
                rows.append({"benchmark":k,"revision":meta[k]["data_sha256"],"id":str(r["id"]),"prompt":variant})
    index=Exclusion(rows)
    src=Path("inputs/universe-curriculum.jsonl")
    counts=collections.Counter(); rejected=[]
    with Path("universe-screened-curriculum.jsonl").open("w") as out:
        for line in src.open():
            r=json.loads(line)
            hits=index.matches(r["prompt"]+"\n"+r["answer"])
            if hits:
                rejected.append({"prompt_sha256":hashlib.sha256(r["prompt"].encode()).hexdigest(),"matches":hits});continue
            r["benchmark_screened"]=True
            r["training_approved"]=False
            out.write(json.dumps(r)+"\n");counts[r["category"]+":"+r["split"]]+=1
    if sum(counts.values())+len(rejected)!=60000:raise ValueError("Unexpected curriculum size")
    report={"benchmark_counts":expected,"benchmark_sources":meta,"accepted":dict(counts),"rejected":rejected,"input_sha256":hashlib.sha256(src.read_bytes()).hexdigest(),"training_approved":False,"limitations":"Lexical screening only; benchmark hashes recorded, not independently pinned; no semantic or inherited leakage guarantee; independent curriculum review pending."}
    Path("universe-screening-report.json").write_text(json.dumps(report,indent=2))
    print("UNIVERSE_SCREEN",json.dumps({"accepted":dict(counts),"rejected":len(rejected),"benchmark_counts":expected}),flush=True)
if __name__=="__main__":main()
