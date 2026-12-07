"""Reference GQA/RoPE and sparse Top-2 SwiGLU primitives.
No KV cache yet; no claim of compatibility with the original checkpoint.
C2-specific utility and trail update rules must be imported and reviewed.
"""
import torch
from torch import nn
from torch.nn import functional as F

class GQA(nn.Module):
    def __init__(self, dim, heads=16, kv_heads=4, theta=10000.0):
        super().__init__()
        if dim%heads or heads%kv_heads or not 0<kv_heads<heads:
            raise ValueError("Invalid grouped head configuration")
        self.heads,self.kv_heads,self.d=heads,kv_heads,dim//heads
        if self.d%2:
            raise ValueError("RoPE head dimension must be even")
        self.q=nn.Linear(dim,heads*self.d,bias=False)
        self.k=nn.Linear(dim,kv_heads*self.d,bias=False)
        self.v=nn.Linear(dim,kv_heads*self.d,bias=False)
        self.o=nn.Linear(dim,dim,bias=False)
        self.register_buffer("inv_freq",theta**(-torch.arange(0,self.d,2,dtype=torch.float32)/self.d),persistent=False)
    def rope(self,x):
        pos=torch.arange(x.shape[-2],device=x.device,dtype=torch.float32)
        angles=pos[:,None]*self.inv_freq.float()[None,:]
        c,s=angles.cos().to(x.dtype),angles.sin().to(x.dtype)
        a,b=x[...,0::2],x[...,1::2]
        return torch.stack((a*c-b*s,a*s+b*c),dim=-1).flatten(-2)
    def forward(self,x):
        b,t,_=x.shape
        q=self.rope(self.q(x).reshape(b,t,self.heads,self.d).transpose(1,2))
        k=self.rope(self.k(x).reshape(b,t,self.kv_heads,self.d).transpose(1,2))
        v=self.v(x).reshape(b,t,self.kv_heads,self.d).transpose(1,2)
        repeats=self.heads//self.kv_heads
        y=F.scaled_dot_product_attention(q,k.repeat_interleave(repeats,dim=1),v.repeat_interleave(repeats,dim=1),is_causal=True)
        return self.o(y.transpose(1,2).contiguous().reshape(b,t,-1))

class RMSNorm(nn.Module):
    def __init__(self,dim,eps=1e-6):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(dim))
        self.eps=eps
    def forward(self,x):
        f=x.float()
        return (f*torch.rsqrt(f.square().mean(-1,keepdim=True)+self.eps)).to(x.dtype)*self.weight.to(x.dtype)

class SwiGLU(nn.Module):
    def __init__(self,dim,ff):
        super().__init__()
        self.gate=nn.Linear(dim,ff,bias=False)
        self.up=nn.Linear(dim,ff,bias=False)
        self.down=nn.Linear(ff,dim,bias=False)
    def forward(self,x):
        return self.down(F.silu(self.gate(x))*self.up(x))

class Top2MoE(nn.Module):
    def __init__(self,dim,ff,experts=4):
        super().__init__()
        if experts<2:
            raise ValueError("Need at least two experts")
        self.router=nn.Linear(dim,experts,bias=False)
        self.experts=nn.ModuleList(SwiGLU(dim,ff) for _ in range(experts))
    def forward(self,x,trail_bias=None):
        flat=x.reshape(-1,x.shape[-1])
        logits=self.router(flat).float()
        if trail_bias is not None:
            logits=logits+trail_bias
        values,idx=logits.topk(2,dim=-1)
        weights=values.softmax(-1).to(x.dtype)
        out=torch.zeros_like(flat)
        for e,expert in enumerate(self.experts):
            row,slot=torch.where(idx==e)
            if row.numel():
                y=expert(flat[row])*weights[row,slot,None]
                out=out.index_add(0,row,y.to(out.dtype))
        return out.reshape_as(x),idx,weights,logits
