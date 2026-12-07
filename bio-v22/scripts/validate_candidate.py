"""Validate an explicitly reviewed public candidate, without a write token.
Native loading executes reviewed custom Python. Use isolated CI only.
"""
import argparse, json, re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

REPO="roime81/trimorious-22-bio-TRIMORIOUS_BIO_v2.2"
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--revision",required=True)
    p.add_argument("--folder",type=Path,required=True)
    a=p.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}",a.revision):
        raise SystemExit("Require reviewed full SHA")
    torch.set_num_threads(2)
    root=Path(snapshot_download(REPO,revision=a.revision,token=False,local_dir=a.folder))
    cfg=json.loads((root/"config.json").read_text())
    raw=Tokenizer.from_file(str(root/"tokenizer.json"))
    vocab=raw.get_vocab()
    assert len(vocab)==32768 and sorted(vocab.values())==list(range(32768))
    tok=AutoTokenizer.from_pretrained(root,trust_remote_code=True,local_files_only=True)
    assert len(tok)==cfg["vocab_size"]==32768
    model,loading=AutoModelForCausalLM.from_pretrained(root,trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,output_loading_info=True)
    for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"):
        assert not loading.get(k), (k,loading.get(k))
    assert model.get_input_embeddings().weight.shape[0]==len(tok)
    assert model.get_output_embeddings().weight.shape[0]==len(tok)
    assert all(torch.isfinite(p).all().item() for p in model.parameters())
    q=cfg.get("num_attention_heads",cfg.get("heads"))
    kv=cfg.get("num_key_value_heads",cfg.get("kv_heads"))
    assert q==16 and kv==4
    for probe in ("0123456789","∇²ψ + k²ψ = 0","def f(x):\n    return x**2"):
        ids=tok.encode(probe,add_special_tokens=False)
        assert tok.unk_token_id not in ids and tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)==probe
    model.eval()
    with torch.inference_mode():
        batch=tok("Explain scientific reasoning.",return_tensors="pt")
        out=model(**batch)
        assert out.logits.shape[-1]==32768 and torch.isfinite(out.logits).all()
        seq=model.generate(**batch,max_new_tokens=4,do_sample=False)
        assert seq.shape[1]>batch["input_ids"].shape[1] and seq.min()>=0 and seq.max()<len(tok)
    for name in ("release_manifest.json","evaluation_results.json","training_manifest.json","architecture_audit.json","tokenizer_audit.json"):
        assert isinstance(json.loads((root/name).read_text()),dict),name
    print("Native loading, vocab, finite weights and generation smoke checks passed. Actual GQA/Top-2 execution, training and evaluation evidence require human review; config is not proof.")
if __name__=="__main__":
    main()
