"""Deterministic supervised-token quotas, independent of window lengths."""
WEIGHTS={"language":60,"science":25,"instruction":10,"math":5}
def quotas(total):
    if type(total) is not int or total<0:raise ValueError("invalid total")
    q={k:total*v//100 for k,v in WEIGHTS.items()}
    for k in sorted(WEIGHTS,key=lambda k:(-(total*WEIGHTS[k]%100),k))[:total-sum(q.values())]:
        q[k]+=1
    return q
def remaining(total,counts):
    q=quotas(total)
    if set(counts)!=set(q) or any(type(counts[k]) is not int or not 0<=counts[k]<=q[k] for k in q):
        raise ValueError("invalid category counters")
    return {k:q[k]-counts[k] for k in q}
def require_capacity(total,capacity):
    q=quotas(total)
    gaps={k:max(0,q[k]-capacity.get(k,0)) for k in q}
    if any(gaps.values()):raise ValueError("insufficient category capacity: "+str(gaps))
    return q
