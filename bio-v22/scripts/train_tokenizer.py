"""Train a new 32K scientific byte-level BPE on licensed UTF-8 text.
This is NOT a checkpoint migration. No upload or overwrite is performed.
"""
import argparse, json, hashlib
from pathlib import Path
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from transformers import PreTrainedTokenizerFast

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--corpus",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--old-tokenizer",type=Path)
    a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit("Refusing to overwrite existing output")
    if not all(f.is_file() for f in a.corpus):
        raise SystemExit("Corpus inputs must be reviewed UTF-8 text files")
    special=["<pad>","<bos>","<eos>","<unk>"]
    tok=Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=32768,min_frequency=2,special_tokens=special,initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train([str(f) for f in a.corpus],trainer)
    vocab=tok.get_vocab()
    if len(vocab)!=32768 or sorted(vocab.values())!=list(range(32768)):
        raise SystemExit(f"Actual vocabulary {len(vocab)}; need more diverse corpus")
    probes=["0123456789","∇²ψ + k²ψ = 0","C₆H₁₂O₆","def f(x):\n    return x**2","P(θ | D) ∝ P(D | θ)P(θ)","BRCA1 c.5266dupC","你好 مرحبا"]
    for text in probes:
        enc=tok.encode(text)
        if vocab["<unk>"] in enc.ids or tok.decode(enc.ids,skip_special_tokens=False)!=text:
            raise SystemExit("Tokenization roundtrip failed: "+text)
    old=Tokenizer.from_file(str(a.old_tokenizer)).get_vocab() if a.old_tokenizer else {}
    unchanged=sum(vocab.get(t)==i for t,i in old.items())
    a.out.mkdir(parents=True,exist_ok=True)
    fast=PreTrainedTokenizerFast(tokenizer_object=tok,unk_token="<unk>",pad_token="<pad>",bos_token="<bos>",eos_token="<eos>",model_max_length=2048)
    fast.model_input_names=["input_ids","attention_mask"]
    fast.init_kwargs["model_input_names"]=fast.model_input_names
    fast.save_pretrained(a.out)
    report={"vocab_size":len(fast),"old_vocab_size":len(old),"unchanged_old_ids":unchanged,
            "checkpoint_compatible":False,"note":"New tokenizer requires explicit embedding/LM-head migration or retraining; never overwrite the old checkpoint.","corpus":[{"name":f.name,"bytes":f.stat().st_size} for f in a.corpus],"roundtrip_probes":probes}
    (a.out/"tokenizer_audit.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=="__main__":
    main()
