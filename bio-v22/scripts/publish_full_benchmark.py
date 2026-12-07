"""Publish evidence and model card only, with expected parent and hash checks."""
import argparse,hashlib,json,os
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download,CommitOperationAdd
REPO="roime81/trimorious-22-bio-TRIMORIOUS_BIO_v2.2"
BASE="6dfa6bfacb25a2009b70a7600205a98adf8d5c10"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    report=json.loads(a.report.read_text())
    assert report["coverage_verified"] and report["status"]=="full_test_set_evaluation"
    assert report["models"]["current"]["revision"]==BASE
    assert report["test_counts"]=={"PubMedQA":500,"GPQA Diamond":198,"GSM8K":1319}
    api=HfApi(token=os.environ["HF_TOKEN"]);api.whoami()
    before=api.model_info(REPO,revision="main",files_metadata=True)
    assert before.sha==BASE,"Main changed: stop to avoid attaching evaluation to a different model"
    a.out.mkdir(parents=True,exist_ok=False)
    oldcard=Path(hf_hub_download(REPO,"README.md",revision=BASE,token=False))
    oldmanifest=Path(hf_hub_download(REPO,"release_manifest.json",revision=BASE,token=False))
    manifest=json.loads(oldmanifest.read_text())
    assert manifest["version"]=="2.2" and manifest["files"]["README.md"]==sha(oldcard)
    card=oldcard.read_text()
    heading="## Full-test-set benchmark results"
    assert heading not in card
    table=["| Benchmark | Before initial pilot | After initial pilot | Current v2.2 |","|---|---:|---:|---:|"]
    for k,n in report["test_counts"].items():
        values=[]
        for key in ("before","after_first_pilot","current"):
            b=report["models"][key]["benchmarks"][k];assert b["total"]==n
            values.append(f"{b['correct']}/{n} ({b['accuracy_full']:.2%})")
        table.append("| "+k+" | "+" | ".join(values)+" |")
    malformed=report["sources"]["GPQA Diamond"]["malformed"]
    section="\n\n"+heading+"\n\n"+"\n".join(table)+"\n\n"
    section+=f"All {report['total_items_per_checkpoint']:,} source test items per checkpoint are accounted for. {malformed} malformed GPQA source rows are reported separately and counted as not correct in the full denominator; eligible-only scores are in evaluation_full.json. Context-limit failures and invalid generations count as incorrect. The full sets include previously sampled evaluation IDs; this is not a fresh held-out comparison.\n\n"
    section+=report["protocol"]+"\n\n"
    section+="Pinned weight revisions: before initial pilot `"+report["models"]["before"]["revision"]+"`, after initial pilot `"+report["models"]["after_first_pilot"]["revision"]+"`, current `"+BASE+"`. This documentation-only update does not modify weights, tokenizer or model code. The earlier sample table above is retained as historical pilot evidence. No leaderboard or Galactica superiority claim.\n\n"
    section+="See [evaluation_full.json](evaluation_full.json) for all item-level predictions, source hashes, coverage checks, exclusions and invalid outputs.\n"
    # Place full results before loading instructions, preserving prior sampled results.
    if "\n## Loading\n" in card:card=card.replace("\n## Loading\n",section+"\n## Loading\n",1)
    else:card+=section
    (a.out/"README.md").write_text(card,encoding="utf-8")
    (a.out/"evaluation_full.json").write_bytes(a.report.read_bytes())
    manifest["files"]["README.md"]=sha(a.out/"README.md")
    manifest["files"]["evaluation_full.json"]=sha(a.out/"evaluation_full.json")
    manifest["full_evaluation"]={"evaluated_weight_revision":BASE,"coverage_verified":True,"report":"evaluation_full.json","github_commit":os.environ.get("GITHUB_SHA")}
    (a.out/"release_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    names={"README.md","evaluation_full.json","release_manifest.json"}
    result=api.create_commit(REPO,revision="main",parent_commit=BASE,operations=[CommitOperationAdd(path_in_repo=n,path_or_fileobj=str(a.out/n)) for n in sorted(names)],commit_message="TRIMORIOUS BIO v2.2 full-test-set benchmark evidence (weights unchanged)")
    after=api.model_info(REPO,revision=result.oid,files_metadata=True)
    b={f.rfilename:f for f in before.siblings};c={f.rfilename:f for f in after.siblings}
    assert set(c)==set(b)|{"evaluation_full.json"}
    for name in set(b)-names:
        assert b[name].blob_id==c[name].blob_id and b[name].size==c[name].size,name
    for n in names:
        remote=Path(hf_hub_download(REPO,n,revision=result.oid,token=False))
        assert sha(remote)==sha(a.out/n),n
    assert api.model_info(REPO,revision="main").sha==result.oid
    print("FULL_BENCHMARK_PUBLISHED_MAIN_SHA",result.oid,flush=True)
if __name__=="__main__":main()
