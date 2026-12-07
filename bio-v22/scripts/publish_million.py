"""Trusted publishing only; stage candidate, verify evidence, optionally promote.
Weights never changed on main without the complete, matched release gate.
"""
import argparse,hashlib,json,os,re
from pathlib import Path
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT","60")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT","120")
from huggingface_hub import HfApi,hf_hub_download,CommitOperationAdd,snapshot_download
REPO="roime81/trimorious-22-bio-TRIMORIOUS_BIO_v2.2"
PARENT="8e5926ad091e7310a51a48ba859692b5965cbd03"
TRAIN_PARENT="f3d68be5c4323411fb98352187efd538960f03f2"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
def check(root):
    m=read(root/"release_manifest.json")
    assert m["model"]==REPO and m["version"]=="2.2" and m["parent_candidate"]==TRAIN_PARENT
    assert all(sha(root/n)==h for n,h in m["files"].items())
    t=read(root/"million_training.json")
    assert t["eligible_for_full_benchmark"] and t["cumulative_measured_targets"]==1000000 and sum(t["new_training_targets"].values())==860200
    assert read(root/"million_native_reload.json")["passed"]
    return m
def verify(api,revision,root,m):
    info=api.model_info(REPO,revision=revision,files_metadata=True)
    names=set(m["files"])|{"release_manifest.json",".gitattributes"}
    assert {v.rfilename for v in info.siblings}==names
    for f in info.siblings:
        n=f.rfilename
        if n==".gitattributes":continue
        digest=getattr(f.lfs,"sha256",None) if f.lfs else None
        if not digest:digest=sha(Path(hf_hub_download(REPO,n,revision=revision,token=False)))
        assert digest==sha(root/n),n
def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=["stage","finalize"],required=True);p.add_argument("--folder",type=Path,required=True);p.add_argument("--candidate");p.add_argument("--report",type=Path);a=p.parse_args()
    api=HfApi(token=os.environ["HF_TOKEN"]);api.whoami()
    assert api.model_info(REPO,revision="main").sha==PARENT,"Main moved; preserve concurrent changes"
    branch="research/million-v2.2-"+os.environ["GITHUB_RUN_ID"]
    if a.mode=="stage":
        m=check(a.folder)
        names=set(m["files"])|{"release_manifest.json"}
        parent_names={x.rfilename for x in api.model_info(REPO,revision=TRAIN_PARENT).siblings}
        assert not parent_names-names-{".gitattributes"}
        api.create_branch(REPO,branch=branch,revision=TRAIN_PARENT,exist_ok=True)
        assert api.model_info(REPO,revision=branch).sha==TRAIN_PARENT
        result=api.create_commit(REPO,revision=branch,parent_commit=TRAIN_PARENT,operations=[CommitOperationAdd(path_in_repo=n,path_or_fileobj=str(a.folder/n)) for n in sorted(names)],commit_message="Stage measured one-million-target continuation v2.2")
        verify(api,result.oid,a.folder,m)
        with open(os.environ["GITHUB_OUTPUT"],"a") as o:o.write("sha="+result.oid+"\n")
        print("MILLION_CANDIDATE_SHA",result.oid,flush=True)
        return
    assert re.fullmatch(r"[0-9a-f]{40}",a.candidate) and api.model_info(REPO,revision=branch).sha==a.candidate
    report=read(a.report);assert report["coverage_verified"] and report["candidate"]==a.candidate and report["parent_report_revision"]==PARENT
    assert report["test_counts"]=={"PubMedQA":500,"GPQA Diamond":198,"GSM8K":1319}
    root=Path(snapshot_download(REPO,revision=a.candidate,token=False,local_dir=a.folder,max_workers=2,etag_timeout=60))
    m=check(root);verify(api,a.candidate,root,m)
    old=read(root/"evaluation_full.json")
    assert old["models"]["current"]["revision"]==report["parent_weight_revision"]
    gate={}
    for k,n in report["test_counts"].items():
        after=report["after"][k];prior=old["models"]["current"]["benchmarks"][k]
        assert after["total"]==n and len(after["predictions"])==n and sum(r["correct"] for r in after["predictions"])==after["correct"]
        assert prior["correct"]==report["before"][k]["correct"]
        if k!="GSM8K":gate[k]=after["correct"]>=prior["correct"]
        else:gate[k]=after["correct"]>prior["correct"] and after["status_counts"].get("invalid_generation",0)<prior["status_counts"].get("invalid_generation",0)
    eligible=all(gate.values())
    assert eligible==report["eligible_for_main"]
    write(root/"evaluation_million_full.json",report)
    card=(root/"README.md").read_text()
    card+="\n## Full-test-set results (same evaluation protocol)\n\n| Benchmark | Parent | New candidate |\n|---|---:|---:|\n"
    for k,n in report["test_counts"].items():
        before=report["before"][k]["correct"];after=report["after"][k]["correct"]
        card+=f"| {k} | {before}/{n} ({before/n:.2%}) | {after}/{n} ({after/n:.2%}) |\n"
    card+="\nCandidate weight revision: "+a.candidate+". All 2,017 source items accounted for. Three malformed GPQA source rows count as incorrect; numeric generation limited to eight tokens. This is a release screen, not a fresh independent holdout. See evaluation_million_full.json for per-item evidence. "
    card+=("Release gate passed; eligible for research main promotion." if eligible else "Release gate failed; not promoted to main.")
    (root/"README.md").write_text(card,encoding="utf-8")
    m["files"]["README.md"]=sha(root/"README.md");m["files"]["evaluation_million_full.json"]=sha(root/"evaluation_million_full.json")
    m["million_full_evaluation"]={"weight_revision":a.candidate,"eligible":eligible,"report":"evaluation_million_full.json"}
    write(root/"release_manifest.json",m)
    changed=["README.md","evaluation_million_full.json","release_manifest.json"]
    stage=api.create_commit(REPO,revision=branch,parent_commit=a.candidate,operations=[CommitOperationAdd(path_in_repo=n,path_or_fileobj=str(root/n)) for n in changed],commit_message="Record complete candidate evaluation and release decision")
    verify(api,stage.oid,root,m)
    print("MILLION_EVIDENCE_SHA",stage.oid,flush=True)
    if not eligible:
        print("MILLION_MAIN_NOT_PROMOTED",json.dumps(gate),flush=True);return
    assert api.model_info(REPO,revision="main").sha==PARENT
    names=set(m["files"])|{"release_manifest.json"}
    result=api.create_commit(REPO,revision="main",parent_commit=PARENT,operations=[CommitOperationAdd(path_in_repo=n,path_or_fileobj=str(root/n)) for n in sorted(names)],commit_message="Promote v2.2 million-target checkpoint after full benchmark gate")
    verify(api,result.oid,root,m);assert api.model_info(REPO,revision="main").sha==result.oid
    print("MILLION_PROMOTED_MAIN_SHA",result.oid,flush=True)
if __name__=="__main__":main()
