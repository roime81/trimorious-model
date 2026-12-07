"""Compare only verified complete pinned test-set results."""
import argparse,collections,json
from pathlib import Path
from huggingface_hub import hf_hub_download
REPO="roime81/trimorious-22-bio-TRIMORIOUS_BIO_v2.2"
REV="f3d68be5c4323411fb98352187efd538960f03f2"
def main():
    p=argparse.ArgumentParser();p.add_argument("--reports",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    runs=[json.loads(f.read_text()) for f in a.reports.rglob("*.json")]
    assert len(runs)==32
    models={}
    for key in ("trimorious","galactica"):
        group=sorted((r for r in runs if r["model_key"]==key),key=lambda x:x["shard"]);assert [x["shard"] for x in group]==list(range(16))
        ref=group[0]
        assert all(x["model"]==ref["model"] and x["source_metadata"]==ref["source_metadata"] and x["expected_ids"]==ref["expected_ids"] and x["protocol"]==ref["protocol"] and x["shards"]==16 for x in group)
        stats={}
        for k,ids in ref["expected_ids"].items():
            assert len(ids)==ref["source_metadata"][k]["total"] and len(set(ids))==len(ids)
            records=[]
            for r in group:
                got=r["results"][k];assert [x["id"] for x in got]==ids[r["shard"]::16]
                records.extend(got)
            byid={x["id"]:x for x in records};assert len(byid)==len(records)==len(ids)
            rows=[byid[i] for i in ids];correct=sum(x["correct"] for x in rows);status=collections.Counter(x["status"] for x in rows)
            stats[k]={"total":len(rows),"correct":correct,"accuracy":correct/len(rows),"status_counts":dict(status),"predictions":rows}
        models[key]={"model":ref["model"],"source_metadata":ref["source_metadata"],"benchmarks":stats,"sandbox_image_ids":sorted({x["sandbox_image_id"] for x in group})}
    for k in ("MATH-500","MMLU-Pro","SciBench","HumanEval"):
        a0=models["trimorious"];a1=models["galactica"]
        assert a0["source_metadata"][k]==a1["source_metadata"][k]
        assert [r["id"] for r in a0["benchmarks"][k]["predictions"]]==[r["id"] for r in a1["benchmarks"][k]["predictions"]]
    # Reuse the already completed full evaluation of the identical Trimorious weights.
    old=json.loads(Path(hf_hub_download(REPO,"evaluation_math_science_full.json",revision=REV,token=False)).read_text())
    assert old["coverage_verified"] and old["candidate"]=="95202979c292312dd1aec0dbeb6c32fc84ac8d66"
    for k in ("PubMedQA","GPQA Diamond","GSM8K"):
        assert old["sources"][k]==models["galactica"]["source_metadata"][k]
        x=old["after"][k]
        models["trimorious"]["benchmarks"][k]={"total":x["total"],"correct":x["correct"],"accuracy":x["accuracy_full"],"status_counts":x["status_counts"],"predictions":x["predictions"],"reused_verified_report_revision":REV}
        assert [r["id"] for r in x["predictions"]]==[r["id"] for r in models["galactica"]["benchmarks"][k]["predictions"]]
    report={"status":"complete_pinned_research_comparison","models":models,"protocol":runs[0]["protocol"],"limitations":"Galactica noncommercial research comparison only; no incorporation of its weights or generated outputs into Trimorious. Prompt protocols and generation caps not official leaderboard settings. MATH strict string score not symbolic equivalence. SciBench text subset only. HumanEval bounded sandbox test; image IDs recorded. Inherited benchmark contamination unknown for both models. Evaluates 139,800-target Trimorious candidate, not future million checkpoint."}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    print("COMPETITIVE_RESULT",json.dumps({k:{b:{x:y for x,y in v.items() if x!="predictions"} for b,v in m["benchmarks"].items()} for k,m in models.items()}),flush=True)
if __name__=="__main__":main()
