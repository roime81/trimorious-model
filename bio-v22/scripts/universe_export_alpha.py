"""Export a locally trained candidate, never auto-promote."""
import argparse,json,hashlib,sys,shutil
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from candidate.language_adaptation import install_adapters,merge_adapters
from train_language_smoke import REPO,REV
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    s=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    assert s["identity"]["revision"]==REV and s["targets"]>0
    rank=s["identity"]["rank"]
    m,info=AutoModelForCausalLM.from_pretrained(REPO,revision=REV,trust_remote_code=True,torch_dtype=torch.float32,output_loading_info=True)
    assert not any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    t=AutoTokenizer.from_pretrained(REPO,revision=REV,trust_remote_code=True)
    install_adapters(m,rank=rank,alpha=2*rank)
    named={n:v for n,v in m.named_parameters() if v.requires_grad}
    assert set(named)==set(s["adapters"])
    with torch.no_grad():
        for n,v in named.items():
            assert torch.isfinite(s["adapters"][n]).all()
            v.copy_(s["adapters"][n])
    m.eval();x=t("Explain scientific reasoning.",return_tensors="pt")
    with torch.inference_mode():before=m(**x,use_cache=False).logits
    merge_adapters(m)
    with torch.inference_mode():after=m(**x,use_cache=False).logits
    torch.testing.assert_close(before,after,rtol=0.001,atol=0.001)
    a.out.mkdir(parents=True,exist_ok=False)
    m.save_pretrained(a.out,safe_serialization=True);t.save_pretrained(a.out)
    # Preserve the reviewed inference context guard in exported remote code.
    shutil.copyfile(Path(__file__).resolve().parents[1]/"candidate"/"modeling_trimorious.py",a.out/"modeling_trimorious.py")
    del m
    loaded,info=AutoModelForCausalLM.from_pretrained(a.out,trust_remote_code=True,output_loading_info=True)
    assert not any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")),info
    loaded.eval()
    with torch.inference_mode():torch.testing.assert_close(after,loaded(**x,use_cache=False).logits,rtol=0.001,atol=0.001)
    report={"parent_revision":REV,"additional_targets":s["targets"],"checkpoint_sha256":hashlib.file_digest(a.checkpoint.open("rb"),"sha256").hexdigest(),"strict_reload":True,"merge_equivalence":True,"production_ready":False}
    (a.out/"release-status.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
if __name__=="__main__":main()
