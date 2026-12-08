"""Pure packing cursor; advance only after a successful optimizer update."""
def take(window,offset,budget):
    x,y,n=window
    positions=[i for i in range(1,len(y)) if y[i]!=-100]
    if len(x)!=len(y) or len(positions)!=n or not 0<=offset<n or budget<1:
        raise ValueError("invalid cursor or window")
    chosen=positions[offset:offset+budget]
    end=chosen[-1]+1
    labels=[-100]*end
    for i in chosen:labels[i]=y[i]
    next_offset=offset+len(chosen)
    return x[:end],labels,len(chosen),next_offset if next_offset<n else 0
def advance(index,offset,window,budget):
    x,y,n,next_offset=take(window,offset,budget)
    return (x,y,n),(index if next_offset else index+1,next_offset)
