"""Bounded CPU diagnostic; no publication or training."""
import argparse, json, math, collections
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from huggingface_hub import HfApi

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--revision", required=True)
    p.add_argument("--output", default="inference-diagnostics.json")
    a=p.parse_args()
    repo="roime81/trimorious-22-bio-TRIMORIOUS_BIO_v2.2"
    api=HfApi()
    if a.revision=="main": a.revision=api.model_info(repo,revision="main").sha
    assert len(a.revision)==40 and api.model_info(repo,revision=a.revision).sha==a.revision
    torch.manual_seed(7)
    torch.set_num_threads(2)
    t=AutoTokenizer.from_pretrained(repo,revision=a.revision,trust_remote_code=True)
    m,info=AutoModelForCausalLM.from_pretrained(repo,revision=a.revision,trust_remote_code=True,output_loading_info=True,torch_dtype=torch.float32)
    m.eval()
    assert not any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")),info
    assert len(t)==m.get_input_embeddings().weight.shape[0]==m.get_output_embeddings().weight.shape[0]==m.config.vocab_size
    assert all(torch.isfinite(x).all().item() for x in m.parameters())
    report={"revision":a.revision,"vocab":len(t),"context":m.config.max_position_embeddings,"parameters":sum(x.numel() for x in m.parameters()),"special_ids":{k:getattr(t,k) for k in ("bos_token_id","eos_token_id","pad_token_id")},"samples":[]}
    for k,v in report["special_ids"].items():
        assert v is None or 0<=v<len(t)
        c=getattr(m.config,k,None)
        assert c is None or c==v,(k,c,v)
    prompts=["Hello","hallo","1 + 1 =","1 + 5 =","Solve: 1 + 2a = 3a","What is artificial intelligence?","Explain ant colony optimization.","Calculate 25 multiplied by 16.","Newton's second law states that"]
    with torch.inference_mode():
        for prompt in prompts:
            for mode,formatted in (("raw",prompt),("training_qa","Question: "+prompt+"\nAnswer: ")):
                x=t(formatted,return_tensors="pt",add_special_tokens=False)
                x={k:v for k,v in x.items() if k in ("input_ids","attention_mask")}
                logits=m(**x).logits[:,-1,:].float()
                assert torch.isfinite(logits).all()
                probs=logits.softmax(-1)
                values,indices=probs.topk(5)
                for sample in (False,True):
                    cfg=GenerationConfig(do_sample=sample,max_new_tokens=16,use_cache=False,pad_token_id=t.pad_token_id,bos_token_id=t.bos_token_id,eos_token_id=t.eos_token_id,repetition_penalty=1.0)
                    kw=dict(generation_config=cfg)
                    if sample: kw.update(temperature=0.7,top_p=0.9)
                    y=m.generate(**x,**kw)[0,x["input_ids"].shape[1]:].tolist()
                    grams=list(zip(y,y[1:],y[2:]))
                    report["samples"].append({"prompt":prompt,"format":mode,"sampling":sample,"ids":y,"text":t.decode(y,skip_special_tokens=True),"unique_ratio":len(set(y))/max(1,len(y)),"repeated_trigram_ratio":1-len(set(grams))/max(1,len(grams)) if grams else 0,"top5":[[int(i),float(v)] for i,v in zip(indices[0],values[0])]})
    with open(a.output,"w") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
