"""Authenticated upload to a version-preserving staging branch only."""
import argparse,hashlib,json,os
from pathlib import Path
from huggingface_hub import HfApi,CommitOperationAdd,CommitOperationDelete,hf_hub_download
from huggingface_hub.errors import RevisionNotFoundError
REPO="roime81/trimorious-22-bio-TRIMORIOUS_BIO_v2.2"
BASE="b496d1eb7d176049c93d3ec1436a873087d265fc"
BRANCH="candidate/v2.2"
STALE={"model.py","src/__init__.py","src/data.py","src/model.py","src/post.py","src/remote.py","src/tests.py","src/train.py","tokenizer.jsonfixed","tokenizer/merges.txt","tokenizer/special_tokens_map.json","tokenizer/tokenizer.json","tokenizer/tokenizer_config.json","tokenizer/vocab.json"}
REQUIRED={"README.md","config.json","generation_config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json","model.safetensors","configuration_trimorious.py","modeling_trimorious.py","architecture_audit.json","migration_manifest.json","training_manifest.json","evaluation_results.json","tokenizer_audit.json","tokenizer_source_manifest.json","native_reload_audit.json","release_manifest.json"}
def digest(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,required=True)
    a=p.parse_args()
    root=a.folder
    manifest=json.loads((root/"release_manifest.json").read_text())
    assert manifest["model"]==REPO and manifest["version"]=="2.2" and manifest["baseline_revision"]==BASE
    names={str(x.relative_to(root)) for x in root.rglob("*") if x.is_file()}
    assert REQUIRED<=names
    assert names==set(manifest["files"])|{"release_manifest.json"}
    assert all(n in REQUIRED or (n.startswith("source_notices/") and n.endswith(".txt")) for n in names)
    assert all(digest(root/n)==sha for n,sha in manifest["files"].items())
    reload_audit=json.loads((root/"native_reload_audit.json").read_text())
    assert reload_audit["strict_load_passed"] and reload_audit["generation_passed"]
    assert json.loads((root/"training_manifest.json").read_text())["status"]=="migration_only"
    token=os.environ.get("HF_TOKEN")
    if not token:raise SystemExit("HF_TOKEN is missing")
    api=HfApi(token=token)
    api.whoami()
    if api.model_info(REPO,revision="main").sha!=BASE:raise SystemExit("Main changed since the pinned audit; review required")
    api.create_branch(REPO,branch="baseline/v2.2",revision=BASE,exist_ok=True)
    assert api.model_info(REPO,revision="baseline/v2.2").sha==BASE
    api.create_branch(REPO,branch=BRANCH,revision=BASE,exist_ok=True)
    old=api.model_info(REPO,revision=BRANCH,files_metadata=True)
    if old.sha!=BASE:raise SystemExit("Candidate branch already advanced; refuse overwrite")
    old_names={f.rfilename for f in old.siblings}
    obsolete=old_names-names-{".gitattributes"}
    if not obsolete<=STALE:raise SystemExit("Unexpected baseline files: "+str(obsolete-STALE))
    ops=[CommitOperationAdd(path_in_repo=n,path_or_fileobj=str(root/n)) for n in sorted(names)]
    ops += [CommitOperationDelete(path_in_repo=n) for n in sorted(obsolete)]
    result=api.create_commit(REPO,revision=BRANCH,parent_commit=BASE,operations=ops,commit_message="TRIMORIOUS BIO v2.2 validated migration candidate (research staging only)")
    remote=api.model_info(REPO,revision=result.oid,files_metadata=True)
    assert {f.rfilename for f in remote.siblings}==names|(old_names&{".gitattributes"})
    for f in remote.siblings:
        if f.rfilename not in names:continue
        expected=digest(root/f.rfilename) if f.rfilename=="release_manifest.json" else manifest["files"][f.rfilename]
        lfs=f.lfs
        remote_sha=getattr(lfs,"sha256",None) if lfs else None
        if not remote_sha:
            downloaded=hf_hub_download(REPO,f.rfilename,revision=result.oid,token=False)
            remote_sha=digest(downloaded)
        assert remote_sha==expected,f.rfilename
    assert api.model_info(REPO,revision="main").sha==BASE
    assert api.model_info(REPO,revision=BRANCH).sha==result.oid
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("candidate_sha="+result.oid+"\n")
    print("STAGED HF COMMIT:",result.oid)
    print("Main unchanged:",BASE)
    print("All published files verified by SHA-256.")
if __name__=="__main__":main()
