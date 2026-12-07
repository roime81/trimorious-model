"""Explicit migration of the pinned incompatible baseline into a new v2.2 staging package.
No old token rows are copied: the original 32K token-ID mapping is unavailable.
No pretraining or downstream intelligence claim is made.
"""
import argparse,hashlib,json,shutil,sys
from pathlib import Path
import torch
from safetensors import safe_open
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer,GenerationConfig
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from candidate.configuration_trimorious import TrimoriousBioConfig
from candidate.modeling_trimorious import TrimoriousBioForCausalLM
REPO="roime81/trimorious-22-bio-TRIMORIOUS_BIO_v2.2"
BASE="b496d1eb7d176049c93d3ec1436a873087d265fc"
HASH="6f713d1ae189aa2b887080e1693f228730d9fb497093b2f767f36b365f550b74"
def digest(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()
def write(root,name,value):
    (root/name).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding="utf-8")
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--source-manifest",type=Path,required=True)
    p.add_argument("--notices",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):raise SystemExit("Refusing overwrite")
    a.out.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True)
    assert len(tok)==32768 and tok.model_max_length==2048
    torch.manual_seed(20261207)
    torch.set_num_threads(2)
    cfg=TrimoriousBioConfig(pad_token_id=tok.pad_token_id,bos_token_id=tok.bos_token_id,eos_token_id=tok.eos_token_id)
    cfg.auto_map={"AutoConfig":"configuration_trimorious.TrimoriousBioConfig","AutoModelForCausalLM":"modeling_trimorious.TrimoriousBioForCausalLM"}
    cfg.architectures=["TrimoriousBioForCausalLM"]
    old=Path(hf_hub_download(REPO,"model.safetensors",revision=BASE,token=False))
    if digest(old)!=HASH:raise SystemExit("Baseline checksum mismatch")
    torch.set_default_dtype(torch.bfloat16)
    try: model=TrimoriousBioForCausalLM(cfg)
    finally:torch.set_default_dtype(torch.float32)
    copied=[];pooled=[];initialized=[];consumed=set()
    with safe_open(str(old),framework="pt",device="cpu") as src,torch.no_grad():
        srcnames=set(src.keys())
        for name,t in model.state_dict().items():
            if name in ("model.embeddings.weight","model.lm_head.weight","model.trails") or ".utility_layer." in name:
                initialized.append({"name":name,"shape":list(t.shape),"reason":"No verified old token-ID map or missing C2 state"})
                if name in srcnames:consumed.add(name)
                continue
            if name not in srcnames:raise KeyError(name)
            v=src.get_tensor(name)
            if name.endswith(("attn.k_proj.weight","attn.v_proj.weight")):
                assert v.shape==(2048,2048) and t.shape==(512,2048)
                v=v.reshape(4,4,128,2048).mean(dim=1).reshape(512,2048)
                pooled.append({"name":name,"method":"mean 4 contiguous old KV heads per new group","shape":list(t.shape)})
            else:
                if v.shape!=t.shape:raise ValueError((name,v.shape,t.shape))
                copied.append({"name":name,"shape":list(t.shape)})
            t.copy_(v.to(t.dtype))
            consumed.add(name)
        if consumed!=srcnames:raise ValueError("Unaccounted baseline tensors: "+str(srcnames-consumed))
    counts=model.model.parameter_counts()
    model.eval()
    model.generation_config=GenerationConfig(pad_token_id=tok.pad_token_id,bos_token_id=tok.bos_token_id,eos_token_id=tok.eos_token_id,use_cache=False,do_sample=False)
    observed={}
    def hook(name):
        def f(_,inp,out):observed[name]=list(out.shape)
        return f
    handles=[]
    for name in ("q_proj","k_proj","v_proj"):
        handles.append(getattr(model.model.layers[0].attn,name).register_forward_hook(hook(name)))
    batch=tok("Science and mathematics",return_tensors="pt")
    with torch.inference_mode():
        logits,stats=model.model(batch["input_ids"],batch["attention_mask"])
        assert torch.isfinite(logits).all() and logits.shape[-1]==32768
        assert (stats[0].sum(-1)==2*batch["input_ids"].numel()).all()
        assert observed["q_proj"][-1]==2048 and observed["k_proj"][-1]==observed["v_proj"][-1]==512
        output=model.generate(**batch,max_new_tokens=2,do_sample=False)
        assert output.shape[1]>batch["input_ids"].shape[1] and output.max()<32768
        assert all(torch.isfinite(p).all() for p in model.parameters())
    for h in handles:h.remove()
    model.save_pretrained(a.out,safe_serialization=True,max_shard_size="5GB")
    tok.save_pretrained(a.out)
    here=Path(__file__).resolve().parents[1]/"candidate"
    for name in ("configuration_trimorious.py","modeling_trimorious.py"):shutil.copy2(here/name,a.out/name)
    shutil.copy2(a.tokenizer/"tokenizer_audit.json",a.out/"tokenizer_audit.json")
    shutil.copy2(a.source_manifest,a.out/"tokenizer_source_manifest.json")
    shutil.copytree(a.notices,a.out/"source_notices")
    write(a.out,"migration_manifest.json",{"baseline_revision":BASE,"baseline_sha256":HASH,"copied":copied,"pooled":pooled,"initialized":initialized,"old_token_rows_reused":0,"dtype":"bfloat16","note":"The migrated checkpoint is not equivalent to the baseline. Continued pretraining is essential."})
    write(a.out,"training_manifest.json",{"status":"migration_only","post_migration_optimizer_steps":0,"post_migration_training_tokens":0,"baseline_training_provenance":"unverified"})
    write(a.out,"architecture_audit.json",{"parameter_counts":counts,"projection_shapes_observed":observed,"num_attention_heads":16,"num_key_value_heads":4,"top_k":2,"routing_assignments_per_layer":stats[0].sum(-1).tolist(),"finite_forward":True,"generation_smoke":True,"context_configured":2048,"context_validated_tokens":int(batch["input_ids"].numel()),"kv_cache":False})
    write(a.out,"evaluation_results.json",{"status":"smoke_only","scientific_benchmarks":"not run on migrated weights","baseline_reported_scores_percent":{"PubMedQA":0.0,"GPQA":0.0,"GSM8K":0.0},"baseline_scores_independently_reproduced":False,"generated_token_ids":output[0].tolist(),"generated_text":tok.decode(output[0]),"warning":"Generation smoke proves plumbing, not intelligence."})
    (a.out/"README.md").write_text("""---
language:
- en
pipeline_tag: text-generation
tags:
- trimorious
- scientific-research
- mixture-of-experts
- research-checkpoint
---

# TRIMORIOUS BIO v2.2 — architecture remediation candidate

**Research staging only. Not a pretrained scientific assistant or clinical model.** Version remains 2.2.

This candidate repairs the previous 342-token tokenizer / 32,768-row checkpoint mismatch, implements 16 query / 4 KV head GQA, Top-2 SwiGLU C2 routing and RMSNorm, and supplies native Transformers custom classes. C2 utility and trail state were absent in the published checkpoint and have been newly initialized. Embeddings and output-head weights are newly initialized because the original 32K token mapping could not be verified. Key/value projections were mean-pooled from 16 to 4 KV heads; compatible expert, query, output, gate and normalization tensors were migrated. No post-migration pretraining has been performed.

The tokenizer is a 32,768-token byte-level BPE pilot trained on permissively licensed scientific software documentation. Source revisions, notices and provenance are supplied; it is not a complete scientific corpus. Training-data and inherited model-weight rights beyond this audit remain unverified. No blanket commercial-rights guarantee is made.

See architecture_audit.json and migration_manifest.json for measured structure, tokenizer_audit.json for actual vocabulary checks, and training_manifest.json and evaluation_results.json for limitations. The configured context is 2,048; full-length capacity has not been validated. No KV cache is implemented. The candidate has no demonstrated scientific benchmark competence.

## Intended use

Multidisciplinary scientific model engineering and research. Not for clinical advice or autonomous research decisions. Continued pretraining, scientific evaluation, safety testing and independent verification are required.

## Native loading

Review the custom code before using trust_remote_code. Pin the exact candidate commit SHA.

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
repo = "roime81/trimorious-22-bio-TRIMORIOUS_BIO_v2.2"
revision = "candidate/v2.2"
tok = AutoTokenizer.from_pretrained(repo, revision=revision)
model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, trust_remote_code=True)
```

The previous baseline remains at b496d1eb7d176049c93d3ec1436a873087d265fc. This candidate must not overwrite main until approved release gates pass.
""",encoding="utf-8")
    manifest={"model":REPO,"version":"2.2","status":"migration_candidate","baseline_revision":BASE,"github_commit":__import__("os").environ.get("GITHUB_SHA"),"files":{str(f.relative_to(a.out)):digest(f) for f in sorted(a.out.rglob("*")) if f.is_file()}}
    write(a.out,"release_manifest.json",manifest)
    print(json.dumps({"counts":counts,"projection_shapes":observed,"copied_tensors":len(copied),"pooled_tensors":len(pooled),"newly_initialized_tensors":len(initialized),"status":"migration only, no scientific training"}))
if __name__=="__main__":main()
