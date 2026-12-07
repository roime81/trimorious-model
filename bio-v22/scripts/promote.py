"""Promote a reviewed, already validated Bio candidate without executing its code.
Run from trusted reviewed GitHub workflow only. No source deletion is implicit.
"""
import argparse, os, re, json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download, CommitOperationAdd, CommitOperationDelete
from stage_candidate import STALE

REPO="roime81/trimorious-22-bio-TRIMORIOUS_BIO_v2.2"
REQUIRED={"README.md","config.json","tokenizer.json","tokenizer_config.json","release_manifest.json","evaluation_results.json","training_manifest.json","architecture_audit.json","tokenizer_audit.json"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--candidate",required=True)
    p.add_argument("--expected-main",required=True)
    p.add_argument("--folder",type=Path,required=True)
    a=p.parse_args()
    for sha in (a.candidate,a.expected_main):
        if not re.fullmatch(r"[0-9a-f]{40}",sha):
            raise SystemExit("Require full immutable SHA")
    token=os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN not configured")
    api=HfApi(token=token)
    if api.model_info(REPO,revision="candidate/v2.2").sha!=a.candidate:
        raise SystemExit("Candidate branch changed")
    old=api.model_info(REPO,revision="main")
    if old.sha!=a.expected_main:
        raise SystemExit("Main changed; review again")
    cand=api.model_info(REPO,revision=a.candidate)
    names={x.rfilename for x in cand.siblings}
    if not REQUIRED<=names or not any(n.endswith(".safetensors") for n in names):
        raise SystemExit("Missing required release artifacts")
    allowed_suffixes=(".json",".py",".md",".txt",".yaml",".yml",".jinja",".safetensors",".cff")
    if any(not (n.endswith(allowed_suffixes) or n in {".gitattributes","LICENSE"}) for n in names):
        raise SystemExit("Unexpected candidate artifact; manual review required")
    # Refuse stale executable or model files on main that would survive the upload.
    stale={x.rfilename for x in old.siblings}-names
    if not stale <= STALE:
        raise SystemExit("Candidate omits unexpected existing files; explicit review required: "+str(stale-STALE))
    root=Path(snapshot_download(REPO,revision=a.candidate,token=token,local_dir=a.folder))
    training=json.loads((root/'training_manifest.json').read_text())
    evaluation=json.loads((root/'evaluation_results.json').read_text())
    if not training.get('post_migration_optimizer_steps',0) or evaluation.get('status') in ('smoke_only','not_run'):
        raise SystemExit('Migration-only checkpoint cannot be promoted to main: training and scientific evaluation required')
    ops=[CommitOperationAdd(path_in_repo=n,path_or_fileobj=str(root/n)) for n in sorted(names)]
    ops.extend(CommitOperationDelete(path_in_repo=n) for n in sorted(stale))
    result=api.create_commit(REPO,operations=ops,revision="main",parent_commit=a.expected_main,commit_message="Promote reviewed TRIMORIOUS BIO v2.2 candidate "+a.candidate)
    print("Published:",result.oid)
    if api.model_info(REPO,revision="main").sha!=result.oid:
        raise SystemExit("Remote revision verification failed")
if __name__=="__main__":
    main()
