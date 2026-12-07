"""Isolated inference-only GQA KV-cache implementation.
Canonical model source/checkpoint unchanged. Cache stores unrepeated grouped K/V.
"""
import argparse,json,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
from train_math_science import snapshot
from multidisciplinary_pilot import sha,read,dump,TrimoriousBioForCausalLM
REV="f3d68be5c4323411fb98352187efd538960f03f2"
@torch.inference_mode()
def forward_cached(model,ids,attention_mask,past=None):
    if model.training:raise ValueError("KV cache is inference only")
    core=model.model;c=core.c
    if ids.ndim!=2 or ids.shape[1]<1:raise ValueError("Invalid input IDs")
    b,t=ids.shape
    prev=0 if past is None else past[0][0].shape[2]
    total=prev+t
    if total>c.max_position_embeddings or attention_mask.shape!=(b,total):raise ValueError("Cache/mask/context mismatch")
    if past is not None:
        if len(past)!=len(core.layers) or any(k.shape!=(b,c.num_key_value_heads,prev,c.hidden_size//c.num_attention_heads) or v.shape!=k.shape for k,v in past):raise ValueError("Invalid cache shape")
    x=core.embeddings(ids);new=[]
    pos=(attention_mask.long().cumsum(-1)-1).clamp_min(0)[:,-t:]
    causal=torch.arange(total,device=ids.device)[None,:]<=torch.arange(prev,total,device=ids.device)[:,None]
    allowed=causal[None,None]&attention_mask[:,None,None,:].bool()
    for i,layer in enumerate(core.layers):
        att=layer.attn;h=layer.ln1(x)
        q=att.rope(att.q_proj(h).reshape(b,t,att.heads,att.d).transpose(1,2),pos)
        k=att.rope(att.k_proj(h).reshape(b,t,att.kv_heads,att.d).transpose(1,2),pos)
        v=att.v_proj(h).reshape(b,t,att.kv_heads,att.d).transpose(1,2)
        if past is not None:k=torch.cat([past[i][0],k],dim=2);v=torch.cat([past[i][1],v],dim=2)
        new.append((k,v))
        repeat=att.heads//att.kv_heads
        y=F.scaled_dot_product_attention(q,k.repeat_interleave(repeat,1),v.repeat_interleave(repeat,1),attn_mask=allowed,dropout_p=0.0)
        x=x+att.o_proj(y.transpose(1,2).contiguous().reshape(b,t,c.hidden_size))
        y,_,_,_=layer.moe(layer.ln2(x),core.trails[i].detach().clone(),attention_mask[:,-t:])
        x=x+y
    return core.lm_head(core.final_ln(x)),tuple(new)
@torch.inference_mode()
def greedy(model,ids,mask,steps,cached):
    if ids.shape[1]+steps>model.config.max_position_embeddings:raise ValueError("Generation exceeds context")
    tokens=ids.clone();mask=mask.clone();past=None
    # Fixed steps, same exact greedy comparison, no stopping logic differences.
    for i in range(steps):
        if cached:logits,past=forward_cached(model,tokens if i==0 else tokens[:,-1:],mask,past)
        else:logits=model(tokens,attention_mask=mask,use_cache=False).logits
        tok=logits[:,-1].argmax(-1,keepdim=True)
        tokens=torch.cat((tokens,tok),1);mask=torch.cat((mask,torch.ones_like(tok)),1)
    return tokens,past
def parity(model,ids,mask):
    with torch.inference_mode():
        original=model(ids,attention_mask=mask,use_cache=False).logits
        pre,past=forward_cached(model,ids[:,:3],mask[:,:3])
        tail,past=forward_cached(model,ids[:,3:],mask,past)
        actual=torch.cat([pre,tail],dim=1)
        valid=mask.bool()
        torch.testing.assert_close(actual[valid],original[valid],rtol=1e-3,atol=1e-3)
        assert all(k.shape[2]==ids.shape[1] and k.shape[1]==model.config.num_key_value_heads for k,v in past)
        return float((actual[valid]-original[valid]).abs().max())
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(123)
    root=snapshot(REV);manifest=read(root/"release_manifest.json")
    assert all(sha(root/n)==v for n,v in manifest["files"].items())
    local=Path(__file__).resolve().parents[1]/"candidate"
    assert all(sha(root/n)==sha(local/n) for n in ("configuration_trimorious.py","modeling_trimorious.py"))
    model,info=TrimoriousBioForCausalLM.from_pretrained(root,local_files_only=True,torch_dtype=torch.float32,output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    model.eval();trail=model.model.trails.clone()
    ids=torch.randint(4,32768,(2,16));mask=torch.ones_like(ids);ids[0,:2]=model.config.pad_token_id;mask[0,:2]=0
    err=parity(model,ids,mask)
    trials=[]
    for width in (64,256,512):
        ids=torch.randint(4,32768,(1,width));mask=torch.ones_like(ids)
        # Warm both modes, then use identical fixed decode lengths.
        u,_=greedy(model,ids,mask,2,False);c,_=greedy(model,ids,mask,2,True);assert torch.equal(u,c)
        t=time.perf_counter();u,_=greedy(model,ids,mask,8,False);un=time.perf_counter()-t
        t=time.perf_counter();c,cache=greedy(model,ids,mask,8,True);ca=time.perf_counter()-t
        assert torch.equal(u,c)
        bytes_=sum(k.numel()*k.element_size()+v.numel()*v.element_size() for k,v in cache)
        trials.append({"prompt_tokens":width,"generated_tokens":8,"uncached_seconds":un,"cached_seconds":ca,"speedup":un/ca,"cache_bytes":bytes_,"identical_greedy_ids":True})
    assert torch.equal(model.model.trails,trail)
    result={"status":"experimental_cache_parity_passed","revision":REV,"weights_unchanged":True,"max_logit_error":err,"left_padding":True,"chunked_prefill":True,"inference_trails_unchanged":True,"trials":trials,"limitations":"Isolated inference API, not integrated into Transformers generation or promoted; fixed-step greedy parity only, no sampling/beam or GPU testing."}
    a.out.parent.mkdir(parents=True,exist_ok=True);dump(a.out,result);print("KV_RESULT",json.dumps(result),flush=True)
if __name__=="__main__":main()
