"""Trimorious 2.2 BIO: causal, sparse, functional C2 router."""
from dataclasses import dataclass, asdict
import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

@dataclass(frozen=True)
class Config:
    vocab: int = 32768
    dim: int = 2048
    layers: int = 18
    heads: int = 16
    experts: int = 4
    ff: int = 2048
    context: int = 2048
    rho: float = .05
    gamma: float = .10
    balance: float = .25
    variant: str = 'C2'  # B, C1, C2
    def __post_init__(self):
        assert self.dim % self.heads == 0 and self.dim // self.heads % 2 == 0
        assert self.variant in ('B','C1','C2') and 0 < self.rho <= 1

class Expert(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.gate_proj=nn.Linear(c.dim,c.ff,bias=False)
        self.up_proj=nn.Linear(c.dim,c.ff,bias=False)
        self.down_proj=nn.Linear(c.ff,c.dim,bias=False)
    def forward(self,x):
        return self.down_proj(F.silu(self.gate_proj(x))*self.up_proj(x))

class Router(nn.Module):
    def __init__(self,c):
        super().__init__(); self.c=c
        self.gate=nn.Linear(c.dim,c.experts,bias=False)
        self.utility_layer=nn.Linear(c.dim,c.experts,bias=False)
    def forward(self,x,trail):
        # No reductions over batch or time: current token sees only its causal hidden state.
        z=self.gate(x).float(); u=torch.sigmoid(self.utility_layer(x).float())
        centered=trail.float()-trail.float().mean()
        if self.c.variant=='C1': z=z+self.c.gamma*centered
        elif self.c.variant=='C2': z=z+self.c.gamma*u*centered
        p=z.softmax(-1); w,ix=p.max(-1)
        # Detached sufficient statistics; consumed only after successful optimizer update.
        chosen=u.detach().gather(-1,ix[...,None]).squeeze(-1)
        counts=torch.bincount(ix.detach().reshape(-1),minlength=self.c.experts).float()
        reward=torch.zeros_like(counts).scatter_add_(0,ix.detach().reshape(-1),chosen.reshape(-1))
        entropy=-(p.detach()*p.detach().clamp_min(1e-9).log()).sum(-1).sum()
        return w,ix,counts,reward,entropy

class MoE(nn.Module):
    def __init__(self,c):
        super().__init__(); self.router=Router(c); self.experts=nn.ModuleList(Expert(c) for _ in range(c.experts))
    def forward(self,x,trail):
        w,ix,counts,reward,entropy=self.router(x,trail)
        flat=x.reshape(-1,x.shape[-1]); selected=ix.reshape(-1); weights=w.reshape(-1)
        out=torch.zeros_like(flat)
        # Each token is passed to exactly one expert. No dense masked expert evaluation.
        for i,expert in enumerate(self.experts):
            ids=(selected==i).nonzero(as_tuple=True)[0]
            if ids.numel():
                values=expert(flat.index_select(0,ids))
                out=out.index_copy(0,ids,(values*weights[ids,None].to(values.dtype)).to(out.dtype))
        return out.reshape_as(x),counts,reward,entropy

def rope(x):
    # x [B,H,T,D]; no learned positional parameters.
    d=x.shape[-1]; t=x.shape[-2]
    inv=10000.0**(-torch.arange(0,d,2,device=x.device,dtype=torch.float32)/d)
    a=torch.arange(t,device=x.device,dtype=torch.float32)[:,None]*inv[None,:]
    co=a.cos().to(x.dtype); si=a.sin().to(x.dtype)
    even,odd=x[...,0::2],x[...,1::2]
    return torch.stack((even*co-odd*si,even*si+odd*co),dim=-1).flatten(-2)

class Block(nn.Module):
    def __init__(self,c):
        super().__init__(); self.c=c
        self.qkv_proj=nn.Linear(c.dim,3*c.dim,bias=False); self.o_proj=nn.Linear(c.dim,c.dim,bias=False)
        self.ln1=nn.LayerNorm(c.dim); self.ln2=nn.LayerNorm(c.dim); self.moe=MoE(c)
    def forward(self,x,trail):
        b,t,d=x.shape
        q,k,v=[a.reshape(b,t,self.c.heads,d//self.c.heads).transpose(1,2) for a in self.qkv_proj(self.ln1(x)).chunk(3,-1)]
        a=F.scaled_dot_product_attention(rope(q),rope(k),v,is_causal=True,dropout_p=0.)
        x=x+self.o_proj(a.transpose(1,2).reshape(b,t,d))
        y,c,r,h=self.moe(self.ln2(x),trail)
        return x+y,c,r,h

class Model(nn.Module):
    def __init__(self,c):
        super().__init__(); self.c=c; self.embeddings=nn.Embedding(c.vocab,c.dim)
        self.layers=nn.ModuleList(Block(c) for _ in range(c.layers)); self.final_ln=nn.LayerNorm(c.dim)
        self.lm_head=nn.Linear(c.dim,c.vocab,bias=False)
        self.register_buffer('trails',torch.zeros(c.layers,c.experts,dtype=torch.float32))
        self.apply(self._init)
    @staticmethod
    def _init(m):
        if isinstance(m,(nn.Linear,nn.Embedding)): nn.init.normal_(m.weight,std=.02)
    def forward(self,ids,use_ckpt=False):
        assert ids.ndim==2 and 0<ids.shape[1]<=self.c.context
        x=self.embeddings(ids); counts=[]; rewards=[]; ent=[]
        for i,layer in enumerate(self.layers):
            # A cloned immutable snapshot prevents changes during recomputation.
            trail=self.trails[i].detach().clone()
            x,c,r,h=checkpoint(layer,x,trail,use_reentrant=False) if use_ckpt and self.training else layer(x,trail)
            counts.append(c); rewards.append(r); ent.append(h)
        return self.lm_head(self.final_ln(x)),(torch.stack(counts),torch.stack(rewards),torch.stack(ent))
    @torch.no_grad()
    def advance(self,counts,rewards):
        # Causal update boundary: past successful optimizer steps only. No updates at inference.
        if self.c.variant=='B': return
        frac=counts/counts.sum(-1,keepdim=True).clamp_min(1)
        if self.c.variant=='C1': delta=frac
        else:
            mean_reward=rewards/counts.clamp_min(1)
            delta=frac*mean_reward-self.c.balance*(frac-1/self.c.experts)
        self.trails.mul_(1-self.c.rho).add_(delta).clamp_(-2,2)
    def counts(self):
        total=sum(p.numel() for p in self.parameters())
        exp=sum(p.numel() for l in self.layers for e in l.moe.experts for p in e.parameters())
        return dict(total=total,active_convention=total-exp+exp//self.c.experts,expert=exp)

def loss_sum(model,x,y,ckpt=False):
    logits,stats=model(x,ckpt)
    loss=F.cross_entropy(logits.float().reshape(-1,model.c.vocab),y.reshape(-1),ignore_index=-100,reduction='sum')
    return loss,stats

@torch.no_grad()
def generate(model,prompt,max_new=32,temperature=0.,eos=None):
    model.eval(); ids=list(prompt)
    for _ in range(max_new):
        if len(ids)>=model.c.context: break
        x=torch.tensor([ids],device=next(model.parameters()).device)
        logits,_=model(x); z=logits[0,-1].float()
        nxt=int(z.argmax()) if temperature<=0 else int(torch.multinomial((z/temperature).softmax(-1),1))
        ids.append(nxt)
        if nxt==eos: break
    return ids[len(prompt):]
