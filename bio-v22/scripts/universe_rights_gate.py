import json,collections
from pathlib import Path
def main():
    rows=[json.loads(l) for l in Path("inputs/universe-document-screening.jsonl").open()]
    if len(rows)!=905:raise ValueError("unexpected registry size")
    counts=collections.Counter()
    with Path("universe-rights-review.jsonl").open("w") as out:
        for r in rows:
            if not r.get("benchmark_screened") or r.get("overlap_matches"):continue
            if r["category"]=="language":
                missing=["author identity and death date or other applicable public-domain basis","jurisdiction","original edition and attribution"]
            else:
                missing=["original publication rights evidence","exact license version or public-domain basis","author and title attribution","English language verification"]
            r.update(required_evidence=missing,training_approved=False,rights_status="unverified")
            counts[r["category"]]+=1
            out.write(json.dumps(r,ensure_ascii=False)+"\n")
    report={"review_queue":dict(counts),"approved_documents":0,"approved_targets":0,"training_ready":False}
    Path("universe-rights-report.json").write_text(json.dumps(report,indent=2))
    print("UNIVERSE_RIGHTS",json.dumps(report),flush=True)
if __name__=="__main__":main()
