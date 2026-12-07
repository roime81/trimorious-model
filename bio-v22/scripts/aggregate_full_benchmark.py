"""Verify complete shard coverage and create a full evaluation report.
No remote model code execution or authenticated access.
"""
import argparse,json,collections
from pathlib import Path
REVISIONS={"before":"676e22128634cc795d12bc6fa8f6e3acd8525e2d","after_first_pilot":"9c2878807ce493d3363965c11e9913180fc18671","current":"6dfa6bfacb25a2009b70a7600205a98adf8d5c10"}
EXPECTED={"PubMedQA":500,"GPQA Diamond":198,"GSM8K":1319}
SHARDS=8
def main():
    p=argparse.ArgumentParser();p.add_argument("--reports",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    rows=[json.loads(x.read_text()) for x in sorted(a.reports.rglob("*.json"))]
    assert len(rows)==len(REVISIONS)*SHARDS
    ref=rows[0];ids=ref["expected_ids"];sources=ref["sources"];protocol=ref["protocol"]
    assert {k:len(v) for k,v in ids.items()}==EXPECTED
    assert all(len(set(v))==len(v) for v in ids.values())
    result={}
    for key,rev in REVISIONS.items():
        runs=sorted((r for r in rows if r["revision_key"]==key),key=lambda r:r["shard"])
        assert [r["shard"] for r in runs]==list(range(SHARDS))
        assert all(r["revision"]==rev and r["sources"]==sources and r["expected_ids"]==ids and r["protocol"]==protocol and r["shards"]==SHARDS for r in runs)
        stats={}
        for k,expected in ids.items():
            records=[]
            for r in runs:
                got=r["results"][k]
                assert [v["id"] for v in got]==expected[r["shard"]::SHARDS]
                records.extend(got)
            assert len(records)==len(expected) and len({v["id"] for v in records})==len(expected)
            mapping={v["id"]:v for v in records};records=[mapping[i] for i in expected]
            status=collections.Counter(v["status"] for v in records)
            correct=sum(v["correct"] for v in records)
            assert all(v["correct"]==(v.get("prediction") is not None and v.get("prediction")==v.get("gold")) for v in records)
            eligible=len(records)-status["malformed_source"]
            stats[k]={"total":len(records),"correct":correct,"accuracy_full":correct/len(records),"eligible":eligible,"accuracy_excluding_malformed":correct/eligible,"status_counts":dict(status),"predictions":records}
        result[key]={"revision":rev,"benchmarks":stats}
    # Check exact same golds and source-invalid statuses across checkpoints.
    for k in EXPECTED:
        a0=result["before"]["benchmarks"][k]["predictions"]
        for key in ("after_first_pilot","current"):
            a1=result[key]["benchmarks"][k]["predictions"]
            assert all(x["id"]==y["id"] and x.get("gold")==y.get("gold") and (x["status"]=="malformed_source")== (y["status"]=="malformed_source") for x,y in zip(a0,a1))
    report={"status":"full_test_set_evaluation","version":"2.2","protocol":protocol,"sources":sources,"test_counts":EXPECTED,"total_items_per_checkpoint":sum(EXPECTED.values()),"coverage_verified":True,"shards_per_checkpoint":SHARDS,"models":result,"limitations":"All test items accounted for. Malformed source rows are unscorable and counted as not correct in the conservative full denominator; eligible-only accuracy also recorded. Context-limit and invalid generation count as incorrect. Eight-token strict numeric generation is not the official chain-of-thought GSM8K protocol. Prior sampled results remain separate. Inherited data contamination unknown; full sets include previous pilot items."}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    for key,r in result.items():
        print("FULL_RESULT",key,r["revision"],json.dumps({k:{x:y for x,y in v.items() if x!="predictions"} for k,v in r["benchmarks"].items()}),flush=True)
if __name__=="__main__":main()
