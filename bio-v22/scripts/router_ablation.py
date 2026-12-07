"""Matched small-proxy B/C1/C2 experiments, three seeds, no full-scale claims."""
import argparse,json,statistics,time,torch
from pathlib import Path
from transformers import AutoTokenizer
from multidisciplinary_pilot import START,REPO,chunks,loss_for,val_loss,dump,TrimoriousBioConfig,TrimoriousBioForCausalLM
def main():
    p=argparse.ArgumentParser();p.add_argument("--corpus",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--steps",type=int,default=64);a=p.parse_args()
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(REPO,revision=START,token=False)
    train,valid=chunks(a.corpus/"documents.jsonl",tok,a.steps,64)
    results=[]
    for seed in (17,29,41):
        for variant in ("B","C1","C2"):
            torch.manual_seed(seed)
            c=TrimoriousBioConfig(vocab_size=len(tok),hidden_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,intermediate_size=96,max_position_embeddings=128,variant=variant)
            m=TrimoriousBioForCausalLM(c)
            opt=torch.optim.AdamW(m.parameters(),lr=3e-4)
            before=val_loss(m,valid,"cpu")
            t=time.monotonic();metrics=[]
            for ids,_ in train:
                m.train();opt.zero_grad(set_to_none=True)
                loss,stats=loss_for(m,ids,"cpu")
                assert torch.isfinite(loss)
                loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
                m.model.advance(stats[0],stats[1])
                freq=stats[0]/stats[0].sum(-1,keepdim=True)
                metrics.append({"loss":float(loss.detach()),"mean_entropy":float(stats[2].mean()/64),"expert_fraction":freq.mean(0).tolist(),"min_expert_fraction":float(freq.min()),"trail_norm":float(m.model.trails.norm())})
            after=val_loss(m,valid,"cpu")
            row={"seed":seed,"variant":variant,"steps":a.steps,"training_targets":a.steps*64,"parameters":sum(p.numel() for p in m.parameters()),"validation_before":before,"validation_after":after,"seconds":time.monotonic()-t,"metrics":metrics}
            results.append(row);print("ABLATION",variant,seed,before,after,flush=True)
            del m,opt
    means={v:{"mean_validation_loss":statistics.mean(x["validation_after"] for x in results if x["variant"]==v),"stdev_validation_loss":statistics.stdev(x["validation_after"] for x in results if x["variant"]==v)} for v in ("B","C1","C2")}
    dump(a.out,{"status":"small_proxy_matched_ablation","seeds":[17,29,41],"steps_per_run":a.steps,"sequence_targets":64,"same_data_and_initialization_per_seed":True,"optimizer":"AdamW 3e-4","architecture":"2 layers, d=64, 4Q/2KV, 4 experts, Top-2","training_documents":[x for _,x in train],"validation_documents":[x for _,x in valid],"summary":means,"runs":results,"limitations":"Small model proxy, not full checkpoint or scientific benchmark superiority. No routing selection based on this exploratory experiment."})
    print("ABLATION_SUMMARY",json.dumps(means),flush=True)
if __name__=="__main__":main()
