"""CPU-testable packing primitives. Labels are unshifted; model shifts once."""
from collections import deque
def causal_windows(ids,seq):
    if seq<1:raise ValueError("seq")
    for i in range(0,len(ids)-1,seq):
        x=list(ids[i:i+seq+1])
        yield x,x.copy(),len(x)-1
def sft_window(prefix,answer,seq,eos):
    if not prefix or not answer or eos is None:raise ValueError("missing prompt, answer or EOS")
    answer=list(answer)+[eos]
    if len(prefix)+len(answer)>seq+1:raise ValueError("SFT exceeds window; do not truncate answer")
    x=list(prefix)+answer
    labels=[-100]*len(prefix)+answer
    return x,labels,len(answer)
def interleave(streams,weights):
    if set(streams)!=set(weights) or any(type(v) is not int or v<1 for v in weights.values()):raise ValueError("invalid weights")
    active={k:iter(v) for k,v in streams.items()}
    schedule=deque(k for k in sorted(weights) for _ in range(weights[k]))
    while active:
        k=schedule[0];schedule.rotate(-1)
        if k not in active:continue
        try: item=next(active[k])
        except StopIteration:del active[k];continue
        yield k,item
