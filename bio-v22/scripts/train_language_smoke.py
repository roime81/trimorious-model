"""Local GPU smoke experiment; not a production training or publication pipeline."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from candidate.language_adaptation import install_adapters

REPO="roime81/trimorious-22-bio-TRIMORIOUS_BIO_v2.2"
REV="3479c7394c890e527757c588b514fa0d022f1a8d"
TOKENIZER_SHA256="7a69cf9a74b8659b8a58c0d6bf74a39dbe394b05e7e9117f0fbb7d2d1caa98fa"

def load_verified_tokenizer():
    import pathlib, tempfile, shutil
    from transformers import PreTrainedTokenizerFast
    from huggingface_hub import HfApi, hf_hub_download
    repo=REPO
    api=HfApi()
    cfg_path=hf_hub_download(repo,"tokenizer_config.json",revision=REV)
    tok_path=hf_hub_download(repo,"tokenizer.json",revision=REV)
    metadata=json.loads(pathlib.Path(cfg_path).read_text())
    tokenizer_sha256=hashlib.sha256(pathlib.Path(tok_path).read_bytes()).hexdigest()
    if tokenizer_sha256 != TOKENIZER_SHA256: raise RuntimeError("Tokenizer hash mismatch")
    loader="auto"
    if metadata.get("tokenizer_class")=="TokenizersBackend":
        with tempfile.TemporaryDirectory() as tmp:
            dst=pathlib.Path(tmp)
            shutil.copyfile(tok_path,dst/"tokenizer.json")
            metadata["tokenizer_class"]="PreTrainedTokenizerFast"
            (dst/"tokenizer_config.json").write_text(json.dumps(metadata))
            if api.file_exists(repo,"special_tokens_map.json",revision=REV):
                shutil.copyfile(hf_hub_download(repo,"special_tokens_map.json",revision=REV),dst/"special_tokens_map.json")
            t=PreTrainedTokenizerFast.from_pretrained(tmp)
        loader="generic_fast_compatibility"
    else:
        t=AutoTokenizer.from_pretrained(repo,revision=REV,trust_remote_code=True)
    from tokenizers import Tokenizer
    original=Tokenizer.from_file(tok_path)
    assert t.get_vocab()==original.get_vocab()
    for probe in ("Hello","1 + 1 =","Question: Explain gravity.\\nAnswer: ","DNA α β"):
        assert t.encode(probe,add_special_tokens=False)==original.encode(probe,add_special_tokens=False).ids
    return t

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--corpus",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--seq",type=int,default=128)
    a=p.parse_args()
    if not 1<=a.steps<=64 or not 32<=a.seq<=512:raise ValueError("Smoke bounds exceeded")
    if not torch.cuda.is_available():raise RuntimeError("CUDA GPU required")
    torch.manual_seed(7)
    torch.cuda.manual_seed_all(7)
    t=load_verified_tokenizer()
    m,info=AutoModelForCausalLM.from_pretrained(REPO,revision=REV,trust_remote_code=True,torch_dtype=torch.float32,output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):raise RuntimeError(str(info))
    assert len(t)==m.get_input_embeddings().weight.shape[0]
    m.to("cuda")
    stats=install_adapters(m,rank=8,alpha=16)
    params=[v for v in m.parameters() if v.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-4,foreach=False)
    scaler=torch.amp.GradScaler("cuda")
    manifest=json.loads((a.corpus/"manifest.json").read_text())
    approved={r["sha256"]:r for r in manifest["records"]}
    windows={"train":[],"validation":[]}
    with (a.corpus/"documents.jsonl").open() as f:
        for line in f:
            r=json.loads(line)
            h=hashlib.sha256(r["text"].encode()).hexdigest()
            assert h==r["sha256"] and h in approved
            assert {k:v for k,v in r.items() if k!="text"}==approved[h]
            s=r["split"]
            if len(windows[s])>= (a.steps if s=="train" else 4):continue
            ids=t.encode(r["text"],add_special_tokens=False)
            if len(ids)>=a.seq+1:windows[s].append(ids[:a.seq+1])
    if len(windows["train"])<a.steps or not windows["validation"]:raise RuntimeError("Insufficient approved windows")
    def loss(ids):
        x=torch.tensor([ids],device="cuda")
        with torch.autocast("cuda",dtype=torch.float16):
            return m(input_ids=x,labels=x,use_cache=False).loss
    def evaluate():
        m.eval()
        with torch.inference_mode():
            return sum(float(loss(ids)) for ids in windows["validation"])/len(windows["validation"])
    before=evaluate()
    a.out.mkdir(parents=True,exist_ok=False)
    torch.cuda.reset_peak_memory_stats()
    trails=m.model.trails.detach().clone()
    records=[]
    for i,ids in enumerate(windows["train"],1):
        m.train()
        opt.zero_grad(set_to_none=True)
        start=time.monotonic()
        l=loss(ids)
        if not torch.isfinite(l):raise RuntimeError("Nonfinite loss")
        scaler.scale(l).backward()
        scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
        if not norm>0:raise RuntimeError("Zero gradient")
        scale=scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale()<scale:raise RuntimeError("Skipped optimizer step")
        records.append({"step":i,"targets":len(ids)-1,"loss":float(l.detach()),"seconds":time.monotonic()-start,"gradient_norm":float(norm)})
        print(json.dumps(records[-1]),flush=True)
    assert torch.equal(trails,m.model.trails)
    after=evaluate()
    report={"revision":REV,"gpu":torch.cuda.get_device_name(),"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),"adaptation":stats,"before_loss":before,"after_loss":after,"measured_targets":sum(r["targets"] for r in records),"steps":records,"scope":"GPU smoke only; no release or language-quality claim"}
    torch.save({n:v.detach().cpu() for n,v in m.named_parameters() if v.requires_grad},a.out/"adapters.pt")
    (a.out/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
if __name__=="__main__":main()
