"""Experimental low-rank adaptation; no checkpoint publication."""
import math
import torch
from torch import nn

class LowRankLinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        if not isinstance(base,nn.Linear) or not 0<rank<=min(base.in_features,base.out_features):
            raise ValueError("Invalid linear layer or rank")
        self.base=base
        self.base.requires_grad_(False)
        self.scale=alpha/rank
        self.a=nn.Linear(base.in_features,rank,bias=False,device=base.weight.device,dtype=base.weight.dtype)
        self.b=nn.Linear(rank,base.out_features,bias=False,device=base.weight.device,dtype=base.weight.dtype)
        nn.init.kaiming_uniform_(self.a.weight,a=math.sqrt(5))
        nn.init.zeros_(self.b.weight)
    def forward(self,x):
        return self.base(x)+self.b(self.a(x))*self.scale

def install_adapters(model,rank=8,alpha=16,*,train_token_interfaces=False):
    targets=[(n,m) for n,m in model.named_modules() if isinstance(m,nn.Linear) and (".attn." in n or ".experts." in n)]
    if not targets or any(isinstance(m,LowRankLinear) for m in model.modules()):
        raise ValueError("Missing targets or adapters already installed")
    if any(rank>min(m.in_features,m.out_features) for _,m in targets):
        raise ValueError("Rank exceeds target dimensions")
    model.requires_grad_(False)
    for name,base in targets:
        parent,attr=name.rsplit(".",1)
        setattr(model.get_submodule(parent),attr,LowRankLinear(base,rank,alpha))
    lexical=[]
    if train_token_interfaces:
        for layer in (model.get_input_embeddings(), model.get_output_embeddings()):
            layer.requires_grad_(True)
        lexical=[n for n,p in model.named_parameters() if p.requires_grad and (p is model.get_input_embeddings().weight or p is model.get_output_embeddings().weight)]
        if len(lexical)!=2:
            raise ValueError("Expected distinct trainable embeddings and LM head")
    return {"token_interfaces":lexical,"targets":[n for n,_ in targets],"trainable":sum(p.numel() for p in model.parameters() if p.requires_grad),"total":sum(p.numel() for p in model.parameters())}

@torch.no_grad()
def merge_adapters(model):
    targets=[(n,m) for n,m in model.named_modules() if isinstance(m,LowRankLinear)]
    if not targets:
        raise ValueError("No adapters installed")
    for name,m in targets:
        delta=(m.b.weight.float()@m.a.weight.float())*m.scale
        if not torch.isfinite(delta).all():
            raise ValueError("Nonfinite adapter delta")
        parent,attr=name.rsplit(".",1)
        m.base.weight.add_(delta.to(m.base.weight.dtype))
        setattr(model.get_submodule(parent),attr,m.base)
    return model
