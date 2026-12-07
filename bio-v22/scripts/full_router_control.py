"""Matched limited continuation experiments on the full 1.229B architecture.
Three variants and three seeds; no weight publication, no benchmark-label training.
"""
import argparse,json,random,time
from pathlib import Path
import torch
from transformers import AutoTokenizer
from train_math_science import snapshot
from multidisciplinary_pilot import REPO,sha,read,dump,chunks,loss_for,val_loss,TrimoriousBioForCausalLM
REV="f3d68be5c4323411fb98352187efd538960f03f2"
def main():
    p=argparse.ArgumentParser();p.add_argument("--corpus",type=Path,required=True);p.add_argument("--variant",choices=["B","C1","C2"],required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(a.seed)
    root=snapshot(REV);manifest=read(root/"release_manifest.json")
    assert all(sha(root/n)==v for n,v in manifest["files"].items())
    local=Path(__file__).resolve().parents[1]/"candidate"
    assert all(sha(root/n)==sha(local/n) for n in ("configuration_trimorious.py","modeling_trimorious.py"))
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
    m,info=TrimoriousBioForCausalLM.from_pretrained(root,local_files_only=True,torch_dtype=torch.float32,output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    # Same weights and zero initial trails across variants; seed determines data order only.
    m.config.variant=a.variant;m.model.c.variant=a.variant
    for layer in m.model.layers:layer.moe.router.c.variant=a.variant
    m.model.trails.zero_()
    train,valid=chunks(a.corpus/"documents.jsonl",tok,64,128)
    random.Random(a.seed).shuffle(train)
    selected=[]
    for n,w in m.named_parameters():
        trainable=n in ("model.embeddings.weight","model.lm_head.weight","model.final_ln.weight") or ".router." in n or n.endswith((".ln1.weight",".ln2.weight"))
        w.requires_grad_(trainable)
        if trainable:selected.append(w)
    opt=torch.optim.AdamW(selected,lr=5e-5,betas=(.9,.95),foreach=False)
    before=val_loss(m,valid,"cpu");metrics=[];t=time.monotonic()
    for step,(ids,_) in enumerate(train,1):
        m.train();opt.zero_grad(set_to_none=True);l,stats=loss_for(m,ids,"cpu");assert torch.isfinite(l)
        l.backward();norm=torch.nn.utils.clip_grad_norm_(selected,1.,error_if_nonfinite=True);opt.step();m.model.advance(stats[0],stats[1])
        f=stats[0]/stats[0].sum(-1,keepdim=True)
        metrics.append({"step":step,"loss":float(l.detach()),"norm":float(norm),"mean_entropy":float(stats[2].mean()/128),"expert_fraction":f.mean(0).tolist(),"minimum_expert_fraction":float(f.min()),"max_trail":float(m.model.trails.abs().max())})
    after=val_loss(m,valid,"cpu")
    result={"variant":a.variant,"seed":a.seed,"parent":REV,"architecture":"full 1.229B","training_targets":8192,"steps":64,"trainable_parameters":sum(w.numel() for w in selected),"before":before,"after":after,"seconds":time.monotonic()-t,"train_documents":[d for _,d in train],"validation_documents":[d for _,d in valid],"corpus_sha256":sha(a.corpus/"source_manifest.json"),"metrics":metrics,"limitations":"Short partial-parameter continuation, zero initial trails, seeds change order not initialization, no superiority or production claim."}
    a.out.parent.mkdir(parents=True,exist_ok=True);dump(a.out,result);print("FULL_ROUTER",json.dumps({k:v for k,v in result.items() if k not in ("metrics","train_documents","validation_documents")}),flush=True)
if __name__=="__main__":main()
