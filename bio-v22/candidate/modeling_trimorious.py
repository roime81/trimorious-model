"""Integrated Bio v2.2 decoder with actual grouped projections and Top-2 C2.
Retains the original C2 utility/trail equation and explicit optimizer-step update.
No KV cache in this release candidate; recomputes prefix during generation.
"""
import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedModel, GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast
from .configuration_trimorious import TrimoriousBioConfig

class RMSNorm(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(c.hidden_size))
        self.eps=c.rms_norm_eps
    def forward(self,x):
        a=x.float()
        return (a*torch.rsqrt(a.square().mean(-1,keepdim=True)+self.eps)).to(x.dtype)*self.weight.to(x.dtype)

class GQA(nn.Module):
    def __init__(self,c):
        super().__init__()
        d=c.hidden_size
        self.heads,self.kv_heads=c.num_attention_heads,c.num_key_value_heads
        self.d=d//self.heads
        self.q_proj=nn.Linear(d,self.heads*self.d,bias=False)
        self.k_proj=nn.Linear(d,self.kv_heads*self.d,bias=False)
        self.v_proj=nn.Linear(d,self.kv_heads*self.d,bias=False)
        self.o_proj=nn.Linear(d,d,bias=False)
        self.theta=c.rope_theta
    def rope(self,x,pos):
        inv=self.theta**(-torch.arange(0,self.d,2,device=x.device,dtype=torch.float32)/self.d)
        a=pos.float()[...,None]*inv
        co,si=a.cos()[:,None].to(x.dtype),a.sin()[:,None].to(x.dtype)
        e,o=x[...,0::2],x[...,1::2]
        return torch.stack((e*co-o*si,e*si+o*co),dim=-1).flatten(-2)
    def forward(self,x,attention_mask=None):
        b,t,d=x.shape
        if attention_mask is None:
            pos=torch.arange(t,device=x.device)[None].expand(b,-1)
        else:
            pos=(attention_mask.long().cumsum(-1)-1).clamp_min(0)
        q=self.rope(self.q_proj(x).reshape(b,t,self.heads,self.d).transpose(1,2),pos)
        k=self.rope(self.k_proj(x).reshape(b,t,self.kv_heads,self.d).transpose(1,2),pos)
        v=self.v_proj(x).reshape(b,t,self.kv_heads,self.d).transpose(1,2)
        repeat=self.heads//self.kv_heads
        k,v=k.repeat_interleave(repeat,dim=1),v.repeat_interleave(repeat,dim=1)
        mask=None
        if attention_mask is not None:
            causal=torch.ones((t,t),dtype=torch.bool,device=x.device).tril()
            mask=causal[None,None]&attention_mask[:,None,None,:].bool()
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=mask is None,dropout_p=0.0)
        return self.o_proj(y.transpose(1,2).contiguous().reshape(b,t,d))

class Expert(nn.Module):
    def __init__(self,c):
        super().__init__()
        d,f=c.hidden_size,c.intermediate_size
        self.gate_proj=nn.Linear(d,f,bias=False)
        self.up_proj=nn.Linear(d,f,bias=False)
        self.down_proj=nn.Linear(f,d,bias=False)
    def forward(self,x):
        return self.down_proj(F.silu(self.gate_proj(x))*self.up_proj(x))

class Router(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.c=c
        self.gate=nn.Linear(c.hidden_size,c.num_experts,bias=False)
        self.utility_layer=nn.Linear(c.hidden_size,c.num_experts,bias=False)
    def forward(self,x,trail,mask=None):
        z=self.gate(x).float()
        u=torch.sigmoid(self.utility_layer(x).float())
        centered=trail.float()-trail.float().mean()
        if self.c.variant=="C1":
            z=z+self.c.gamma*centered
        elif self.c.variant=="C2":
            z=z+self.c.gamma*u*centered
        p=z.softmax(-1)
        values,idx=z.topk(2,dim=-1)
        weights=values.softmax(-1)
        chosen=u.detach().gather(-1,idx)
        selected=idx.detach().reshape(-1,2)
        chosen=chosen.reshape(-1,2)
        entropy=-(p.detach()*p.detach().clamp_min(1e-9).log()).sum(-1).reshape(-1)
        if mask is not None:
            valid=mask.bool().reshape(-1)
            selected,chosen,entropy=selected[valid],chosen[valid],entropy[valid]
        counts=torch.bincount(selected.reshape(-1),minlength=self.c.num_experts).float()
        rewards=torch.zeros_like(counts).scatter_add_(0,selected.reshape(-1),chosen.reshape(-1))
        return weights,idx,counts,rewards,entropy.sum()

class MoE(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.router=Router(c)
        self.experts=nn.ModuleList(Expert(c) for _ in range(c.num_experts))
    def forward(self,x,trail,mask=None):
        w,idx,counts,rewards,entropy=self.router(x,trail,mask)
        flat=x.reshape(-1,x.shape[-1])
        idx=idx.reshape(-1,2)
        w=w.reshape(-1,2)
        out=torch.zeros_like(flat)
        for i,e in enumerate(self.experts):
            row,slot=torch.where(idx==i)
            if row.numel():
                values=e(flat.index_select(0,row))*w[row,slot,None].to(flat.dtype)
                out=out.index_add(0,row,values.to(out.dtype))
        return out.reshape_as(x),counts,rewards,entropy

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.attn=GQA(c)
        self.ln1,self.ln2=RMSNorm(c),RMSNorm(c)
        self.moe=MoE(c)
    def forward(self,x,trail,mask=None):
        x=x+self.attn(self.ln1(x),mask)
        y,counts,rewards,entropy=self.moe(self.ln2(x),trail,mask)
        return x+y,counts,rewards,entropy

class Model(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.c=c
        self.embeddings=nn.Embedding(c.vocab_size,c.hidden_size,padding_idx=c.pad_token_id)
        self.layers=nn.ModuleList(Block(c) for _ in range(c.num_hidden_layers))
        self.final_ln=RMSNorm(c)
        self.lm_head=nn.Linear(c.hidden_size,c.vocab_size,bias=False)
        self.register_buffer("trails",torch.zeros(c.num_hidden_layers,c.num_experts,dtype=torch.float32))
    def forward(self,ids,mask=None):
        if ids.ndim!=2 or not 0<ids.shape[1]<=self.c.max_position_embeddings:
            raise ValueError("Sequence exceeds configured context")
        if mask is not None and mask.shape!=ids.shape:
            raise ValueError("Attention mask shape mismatch")
        x=self.embeddings(ids)
        counts,rewards,entropy=[],[],[]
        for i,layer in enumerate(self.layers):
            trail=self.trails[i].detach().clone()
            x,c,r,h=layer(x,trail,mask)
            counts.append(c); rewards.append(r); entropy.append(h)
        return self.lm_head(self.final_ln(x)),(torch.stack(counts),torch.stack(rewards),torch.stack(entropy))
    @torch.no_grad()
    def advance(self,counts,rewards):
        # Caller invokes only after a successful optimizer step, never in forward.
        if not self.training:
            raise RuntimeError("Trail updates are training-only")
        if self.c.variant=="B":
            return
        if not torch.isfinite(counts).all() or not torch.isfinite(rewards).all() or (counts.sum(-1)==0).any():
            raise ValueError("Invalid router statistics")
        frac=counts/counts.sum(-1,keepdim=True)
        if self.c.variant=="C1":
            delta=frac
        else:
            delta=frac*(rewards/counts.clamp_min(1))-self.c.balance*(frac-1/self.c.num_experts)
        self.trails.mul_(1-self.c.rho).add_(delta.to(self.trails.dtype)).clamp_(-2,2)
    def parameter_counts(self):
        total=sum(p.numel() for p in self.parameters())
        expert=sum(p.numel() for layer in self.layers for e in layer.moe.experts for p in e.parameters())
        return {"total":total,"expert":expert,"active_convention":total-expert+expert*2//self.c.num_experts}

class TrimoriousBioForCausalLM(PreTrainedModel,GenerationMixin):
    config_class=TrimoriousBioConfig
    base_model_prefix="model"
    _supports_cache_class=False
    _supports_static_cache=False
    _supports_sdpa=False
    def __init__(self,config):
        super().__init__(config)
        self.model=Model(config)
        self.post_init()
    def _init_weights(self,module):
        if isinstance(module,(nn.Linear,nn.Embedding)):
            nn.init.normal_(module.weight,mean=0.0,std=self.config.initializer_range)
            if isinstance(module,nn.Embedding) and module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
    def get_input_embeddings(self):
        return self.model.embeddings
    def set_input_embeddings(self,value):
        self.model.embeddings=value
    def get_output_embeddings(self):
        return self.model.lm_head
    def set_output_embeddings(self,value):
        self.model.lm_head=value
    def forward(self,input_ids=None,attention_mask=None,labels=None,token_type_ids=None,use_cache=False,return_dict=True,**kwargs):
        if input_ids is None:
            raise ValueError("input_ids required")
        if token_type_ids is not None and token_type_ids.any():
            raise ValueError("Nonzero segment IDs are not supported")
        logits,stats=self.model(input_ids,attention_mask)
        loss=None
        if labels is not None:
            shifted=labels[:,1:].contiguous()
            if attention_mask is not None:
                shifted=shifted.masked_fill(~attention_mask[:,1:].bool(),-100)
            loss=F.cross_entropy(logits[:,:-1].float().reshape(-1,self.config.vocab_size),shifted.reshape(-1),ignore_index=-100)
        if not return_dict:
            return (logits,) if loss is None else (loss,logits)
        return CausalLMOutputWithPast(loss=loss,logits=logits)
    def generate(self, inputs=None, generation_config=None, **kwargs):
        # This decoder has no cache and its context is a hard limit.
        ids = inputs if inputs is not None else kwargs.get("input_ids")
        if ids is None or ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("Nonempty rank-2 input_ids required")
        if kwargs.get("inputs_embeds") is not None:
            raise ValueError("inputs_embeds generation is not supported")
        remaining = self.config.max_position_embeddings - ids.shape[1]
        if remaining <= 0:
            raise ValueError("Input fills or exceeds model context; shorten the prompt")
        cfg = generation_config if generation_config is not None else self.generation_config
        requested = kwargs.get("max_new_tokens", getattr(cfg, "max_new_tokens", None))
        if requested is None:
            total = kwargs.get("max_length", getattr(cfg, "max_length", 20))
            requested = total - ids.shape[1]
        if type(requested) is not int or requested <= 0:
            raise ValueError("Requested generation length must be positive")
        kwargs["max_new_tokens"] = min(requested, remaining)
        minimum = kwargs.get("min_new_tokens", getattr(cfg, "min_new_tokens", None))
        if minimum is not None and minimum > kwargs["max_new_tokens"]:
            raise ValueError("Minimum generation length exceeds available context")
        kwargs["use_cache"] = False
        return super().generate(inputs=inputs, generation_config=generation_config, **kwargs)

    def prepare_inputs_for_generation(self,input_ids,attention_mask=None,**kwargs):
        return {"input_ids":input_ids,"attention_mask":attention_mask,"use_cache":False}
