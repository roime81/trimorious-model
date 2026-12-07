"""Complete matched benchmark candidate gate. No model loading or secrets."""
import argparse,collections,json,math,re
from pathlib import Path
from huggingface_hub import hf_hub_download
REPO="roime81/trimorious-22-bio-TRIMORIOUS_BIO_v2.2"
PARENT="8e5926ad091e7310a51a48ba859692b5965cbd03"
WEIGHT_PARENT="6dfa6bfacb25a2009b70a7600205a98adf8d5c10"
COUNTS={"PubMedQA":500,"GPQA Diamond":198,"GSM8K":1319}
def main():
    p=argparse.ArgumentParser();p.add_argument("--candidate",required=True);p.add_argument("--reports",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    assert re.fullmatch(r"[0-9a-f]{40}",a.candidate)
    old=json.loads(Path(hf_hub_download(REPO,"evaluation_full.json",revision=PARENT,token=False)).read_text())
    assert old["coverage_verified"] and old["models"]["current"]["revision"]==WEIGHT_PARENT and old["test_counts"]==COUNTS
    prior=old["models"]["current"]["benchmarks"]
    runs=sorted([json.loads(x.read_text()) for x in a.reports.rglob("*.json")],key=lambda x:x["shard"])
    assert [x["shard"] for x in runs]==list(range(8))
    ids={k:[r["id"] for r in prior[k]["predictions"]] for k in COUNTS}
    assert all(x["revision"]==a.candidate and x["revision_key"]=="math_candidate" and x["sources"]==old["sources"] and x["protocol"]==old["protocol"] and x["expected_ids"]==ids and x["shards"]==8 for x in runs)
    result={}
    for k,n in COUNTS.items():
        rows=[]
        for x in runs:
            group=x["results"][k];assert [v["id"] for v in group]==ids[k][x["shard"]::8]
            rows.extend(group)
        assert len(rows)==n and len({r["id"] for r in rows})==n
        mapping={r["id"]:r for r in rows};rows=[mapping[i] for i in ids[k]]
        assert all(x.get("gold")==y.get("gold") and (x["status"]=="malformed_source")== (y["status"]=="malformed_source") for x,y in zip(rows,prior[k]["predictions"]))
        assert all(x["correct"]==(x.get("prediction") is not None and x.get("prediction")==x.get("gold")) for x in rows)
        status=collections.Counter(x["status"] for x in rows)
        correct=sum(x["correct"] for x in rows)
        result[k]={"total":n,"correct":correct,"accuracy_full":correct/n,"eligible":n-status["malformed_source"],"accuracy_excluding_malformed":correct/(n-status["malformed_source"]),"status_counts":dict(status),"predictions":rows}
    gate={"PubMedQA_nonregression":result["PubMedQA"]["correct"]>=prior["PubMedQA"]["correct"],"GPQA_nonregression":result["GPQA Diamond"]["correct"]>=prior["GPQA Diamond"]["correct"],"GSM8K_positive_gain":result["GSM8K"]["correct"]>prior["GSM8K"]["correct"],"GSM8K_invalid_reduced":result["GSM8K"]["status_counts"].get("invalid_generation",0)<prior["GSM8K"]["status_counts"].get("invalid_generation",0)}
    report={"status":"full_test_set_math_candidate","version":"2.2","candidate":a.candidate,"parent_weight_revision":WEIGHT_PARENT,"parent_report_revision":PARENT,"coverage_verified":True,"protocol":old["protocol"],"sources":old["sources"],"test_counts":COUNTS,"before":{k:{x:y for x,y in v.items() if x!="predictions"} for k,v in prior.items()},"after":result,"gate":gate,"eligible_for_main":all(gate.values()),"limitations":"Reuses public test sets for release screening; not an independent future holdout. Strict eight-token numeric protocol is not standard chain-of-thought GSM8K. No claim of broad reasoning or clinical competence."}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    print("MATH_FULL_GATE",json.dumps({"gate":gate,"eligible":report["eligible_for_main"],"after":{k:{x:y for x,y in v.items() if x!="predictions"} for k,v in result.items()}}),flush=True)
if __name__=="__main__":main()
