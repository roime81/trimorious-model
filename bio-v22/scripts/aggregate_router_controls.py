import argparse,json,statistics
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument("--reports",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    runs=[json.loads(f.read_text()) for f in a.reports.rglob("*.json")]
    assert {(r["variant"],r["seed"]) for r in runs}=={(v,s) for v in ("B","C1","C2") for s in (17,29,41)} and len(runs)==9
    for seed in (17,29,41):
        group=[r for r in runs if r["seed"]==seed];r=group[0]
        assert all(x["train_documents"]==r["train_documents"] and x["validation_documents"]==r["validation_documents"] and x["corpus_sha256"]==r["corpus_sha256"] and x["parent"]==r["parent"] and x["training_targets"]==8192 for x in group)
    summary={}
    for v in ("B","C1","C2"):
        g=[x for x in runs if x["variant"]==v];loss=[x["after"] for x in g]
        summary[v]={"mean_loss":statistics.mean(loss),"stdev":statistics.stdev(loss),"mean_change":statistics.mean(x["after"]-x["before"] for x in g),"mean_final_entropy":statistics.mean(x["metrics"][-1]["mean_entropy"] for x in g)}
    result={"status":"matched_full_architecture_limited_continuation","summary":summary,"runs":runs,"limitations":"Three data orders and 64 updates per run; no statistical superiority or promotion claim."}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2));print("FULL_ROUTER_SUMMARY",json.dumps(summary))
if __name__=="__main__":main()
