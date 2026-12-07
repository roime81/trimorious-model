"""Publish trained v2.2 pilot to the existing candidate branch, then promote only
after independent validation and the documented research-only gate. No model
code is executed in this script; write token only supplied to upload step."""
import argparse,hashlib,json,os,re
from pathlib import Path
from huggingface_hub import HfApi,CommitOperationAdd,CommitOperationDelete,hf_hub_download,snapshot_download
from stage_candidate import STALE,BASE,REPO
START="9c2878807ce493d3363965c11e9913180fc18671"
START_CANDIDATE="c4c8ec15210bdfa7614c3807e18a011f4930aced"
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text())
def verify(root):
    m=read(root/"release_manifest.json")
    assert m["model"]==REPO and m["version"]=="2.2" and m["parent_candidate"]==START
    names=set(m["files"])|{"release_manifest.json"}
    assert all(sha(root/f)==h for f,h in m["files"].items())
    t=read(root/"training_manifest.json");e=read(root/"evaluation_results.json");g=read(root/"pilot_release_gate.json")
    assert t["post_migration_optimizer_steps"]>0 and t["post_migration_training_tokens"]>0
    assert e["status"]=="sampled_scientific_benchmarks"
    assert {"phase3_validation.json","router_ablation.json","dataset_audit.json","corpus_manifest.json"}<=names
    assert t["cumulative_training_tokens"]>t["previous_training_tokens"]
    assert set(e["after"])=={"PubMedQA","GPQA Diamond","GSM8K"}
    assert all(x["n"]==e["samples_per_benchmark"] for x in e["after"].values())
    assert all(n.endswith((".json",".py",".md",".txt",".safetensors")) for n in names)
    return names,g
def verify_remote(api,revision,root,names):
    info=api.model_info(REPO,revision=revision,files_metadata=True)
    assert {f.rfilename for f in info.siblings}==names|{".gitattributes"}
    for f in info.siblings:
        if f.rfilename not in names:continue
        remote_sha=getattr(f.lfs,"sha256",None) if f.lfs else None
        if not remote_sha:remote_sha=sha(Path(hf_hub_download(REPO,f.rfilename,revision=revision,token=False)))
        assert remote_sha==sha(root/f.rfilename),f.rfilename
def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=["stage","promote"],required=True);p.add_argument("--folder",type=Path,required=True);p.add_argument("--revision");a=p.parse_args()
    token=os.environ.get("HF_TOKEN")
    if not token:raise SystemExit("Missing HF_TOKEN")
    api=HfApi(token=token);api.whoami()
    assert api.model_info(REPO,revision="baseline/v2.2").sha==BASE
    assert api.model_info(REPO,revision="main").sha==START,"Main changed"
    if a.mode=="stage":
        assert api.model_info(REPO,revision="candidate/v2.2").sha==START_CANDIDATE,"Candidate changed"
        names,gate=verify(a.folder)
        assert read(a.folder/"pilot_native_reload.json")["passed"]
        current={f.rfilename for f in api.model_info(REPO,revision=START_CANDIDATE).siblings}
        assert not current-names-{".gitattributes"},"Unexpected missing files"
        result=api.create_commit(REPO,revision="candidate/v2.2",parent_commit=START_CANDIDATE,operations=[CommitOperationAdd(path_in_repo=n,path_or_fileobj=str(a.folder/n)) for n in sorted(names)],commit_message="TRIMORIOUS BIO v2.2 measured scientific continuation pilot")
        verify_remote(api,result.oid,a.folder,names)
        assert api.model_info(REPO,revision="candidate/v2.2").sha==result.oid
        with open(os.environ["GITHUB_OUTPUT"],"a") as out:out.write("sha="+result.oid+"\n")
        print("PILOT_CANDIDATE_SHA",result.oid,flush=True)
    else:
        assert a.revision and re.fullmatch(r"[0-9a-f]{40}",a.revision)
        assert api.model_info(REPO,revision="candidate/v2.2").sha==a.revision
        root=Path(snapshot_download(REPO,revision=a.revision,token=False,local_dir=a.folder))
        names,gate=verify(root)
        if not gate["eligible_for_research_main"]:
            print("MAIN NOT PROMOTED: held-out learning or benchmark non-regression gate failed",flush=True);return
        assert read(root/"training_manifest.json")["validation_loss_after"]<read(root/"training_manifest.json")["validation_loss_before"]
        e=read(root/"evaluation_results.json");assert e["aggregate_correct_after"]>=e["aggregate_correct_before"]
        assert all(e["after"][k]["correct"]>=e["before"][k]["correct"] for k in e["after"])
        old={f.rfilename for f in api.model_info(REPO,revision=START).siblings}
        stale=old-names-{".gitattributes"};assert stale<=STALE
        ops=[CommitOperationAdd(path_in_repo=n,path_or_fileobj=str(root/n)) for n in sorted(names)]
        ops.extend(CommitOperationDelete(path_in_repo=n) for n in sorted(stale))
        result=api.create_commit(REPO,revision="main",parent_commit=START,operations=ops,commit_message="Promote verified TRIMORIOUS BIO v2.2 research continuation pilot")
        verify_remote(api,result.oid,root,names)
        assert api.model_info(REPO,revision="main").sha==result.oid
        print("PROMOTED_MAIN_SHA",result.oid,flush=True)
if __name__=="__main__":main()
