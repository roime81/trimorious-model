"""Screen actual training text against a supplied, pinned benchmark inventory."""
import re,unicodedata
def words(s):
    return re.findall(r"\w+",unicodedata.normalize("NFKC",s).casefold())
def grams(w,n):
    return {tuple(w[i:i+n]) for i in range(len(w)-n+1)}
class Exclusion:
    def __init__(self,rows,n=13):
        self.n=n;self.long={};self.short={}
        if not rows:raise ValueError("empty benchmark inventory")
        for r in rows:
            if not all(r.get(k) for k in ("benchmark","revision","id","prompt")):raise ValueError("missing benchmark provenance")
            w=words(r["prompt"])
            if not w:raise ValueError("empty prompt")
            key=(r["benchmark"],r["id"])
            for g in grams(w,n) if len(w)>=n else {tuple(w)}:
                index=self.long if len(w)>=n else self.short
                index.setdefault(g,set()).add(key)
        self.lengths={len(g) for g in self.short}
    def matches(self,text):
        w=words(text);found=set()
        for g in grams(w,self.n):found.update(self.long.get(g,()))
        for n in self.lengths:
            for g in grams(w,n):found.update(self.short.get(g,()))
        return sorted(found)
