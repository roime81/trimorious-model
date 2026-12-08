"""Package actual screened original text for pipeline testing, not training clearance."""
import hashlib,json
from pathlib import Path
from transformers import AutoTokenizer
from universe_prepare_candidates import MODEL,REV
from candidate.universe_packing import sft_window
def main():
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,trust_remote_code=True)
    out=Path("universe-pilot");out.mkdir(exist_ok=False)
    records=[];counts={};seen=set()
    with (out/"documents.jsonl").open("x") as f:
        for line in Path("inputs/universe-screened-curriculum.jsonl").open():
            r=json.loads(line)
            assert r["benchmark_screened"] is True and r["training_approved"] is False
            raw=json.dumps({"prompt":r["prompt"],"answer":r["answer"]},sort_keys=True,ensure_ascii=False)
            h=hashlib.sha256(raw.encode()).hexdigest()
            assert h not in seen;seen.add(h)
            prefix=tok.encode("Question: "+r["prompt"]+"\nAnswer: ",add_special_tokens=False)
            answer=tok.encode(r["answer"],add_special_tokens=False)
            _,_,n=sft_window(prefix,answer,256,tok.eos_token_id)
            meta={"sha256":h,"category":r["category"],"split":r["split"],"source":"original-procedural-universe","group":r["group"],"benchmark_screened":True,"training_approved":False,"purpose":"pipeline qualification only"}
            records.append(meta);f.write(json.dumps(dict(meta,text=raw))+"\n")
            k=r["category"]+":"+r["split"];counts[k]=counts.get(k,0)+n
    assert len(records)==60000
    manifest={"records":records,"documents_sha256":hashlib.file_digest((out/"documents.jsonl").open("rb"),"sha256").hexdigest(),"measured_answer_targets":counts,"training_ready":False}
    (out/"manifest.json").write_text(json.dumps(manifest))
    print("UNIVERSE_MATERIALIZED",json.dumps({"records":len(records),"targets":counts,"approved_targets":0}))
if __name__=="__main__":main()
