"""Independent mechanical checks; not human review or benchmark clearance."""
import json,math,re,hashlib
from collections import Counter,defaultdict
from pathlib import Path
def main():
    rows=0;errors=[];prompts=set();groups=defaultdict(set);families=Counter();targets=Counter()
    for line in Path("universe-curriculum.jsonl").open():
        r=json.loads(line);rows+=1;p=r["prompt"];a=r["answer"];g=r["group"]
        if p in prompts:errors.append("duplicate prompt")
        prompts.add(p);groups[g].add(r["split"])
        expected="validation" if int(hashlib.sha256(g.encode()).hexdigest()[:8],16)%10==0 else "train"
        if r["split"]!=expected:errors.append("split mismatch")
        nums=list(map(int,re.findall(r"\d+",p)))
        if len(nums)!=2:errors.append("unexpected numeric schema");continue
        x,y=nums
        if p.startswith("Find the greatest"):family="gcd";ok=a.endswith(f"= {math.gcd(x,y)}.")
        elif p.startswith("Find the least"):family="lcm";ok=a.endswith(f" {math.lcm(x,y)}.")
        elif p.startswith("A rectangle"):family="area";ok=a.endswith(f"{x*y} square centimetres.")
        elif p.startswith("A sample"):family="proportion";ok=f"{x}/{y}." in a and 0<x<y
        elif p.startswith("A researcher"):family="bias";ok="do not establish bias" in a
        elif p.startswith("An experiment"):family="causation";ok=f"increase is {y-x} units" in a
        else:family="unknown";ok=False
        families[family]+=1
        if not ok:errors.append(f"invalid {family} at row {rows}")
        if r.get("training_approved") is not False:errors.append("unexpected approval")
        targets[r["category"]+":"+r["split"]]+=r["answer_targets"]
    leakage=sum(len(v)>1 for v in groups.values())
    report={"rows":rows,"families":dict(families),"targets":dict(targets),"group_leakage":leakage,"errors":errors[:50],"mechanical_pass":not errors and not leakage and rows>0,"training_approved":False,"limitations":["No external benchmark contamination check","Six families; diversity insufficient","Human scientific review pending"]}
    Path("universe-curriculum-qa.json").write_text(json.dumps(report,indent=2))
    print("UNIVERSE_QA",json.dumps(report))
    if not report["mechanical_pass"]:raise SystemExit(1)
if __name__=="__main__":main()
