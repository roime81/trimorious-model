"""Integrate existing candidate artifacts; never convert candidate rights into approval."""
import json,hashlib
from pathlib import Path
from collections import Counter
def main():
    root=Path("inputs")
    counts=Counter();docs=Counter();hashes={};seen=set()
    for name in ("registry/review-registry.jsonl","curriculum/universe-curriculum.jsonl"):
        path=root/name
        hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        for line in path.open():
            r=json.loads(line)
            if r.get("training_approved") is not False:raise ValueError("unexpected approval")
            key=r["category"]+":"+r["split"]
            n=r.get("prefix_targets",r.get("answer_targets"))
            if not isinstance(n,int) or n<1:raise ValueError("invalid targets")
            identity=r.get("normalized_sha256") or hashlib.sha256(r["prompt"].encode()).hexdigest()
            if identity in seen:raise ValueError("duplicate identity")
            seen.add(identity);counts[key]+=n;docs[key]+=1
    qa=json.loads((root/"qa/universe-curriculum-qa.json").read_text())
    if not qa["mechanical_pass"]:raise ValueError("QA failed")
    budgets={"language":5400000,"science":2250000,"instruction":900000,"math":450000}
    gaps={k:max(0,v-counts[k+":train"]) for k,v in budgets.items()}
    report={"candidate_targets":dict(counts),"records":dict(docs),"input_sha256":hashes,"candidate_train_gaps":gaps,"approved_targets":0,"training_ready":False,"blockers":["Document-level rights and attribution review","Independent curriculum diversity and content review","Benchmark contamination screening","Materialize cleared documents and tokenize full training windows","SFT answer masking and category mixing validation"]}
    Path("universe-package-preflight.json").write_text(json.dumps(report,indent=2))
    print("UNIVERSE_PACKAGE_PREFLIGHT",json.dumps(report))
if __name__=="__main__":main()
