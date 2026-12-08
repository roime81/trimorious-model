"""Original procedural curriculum; candidate only, independent review required."""
import hashlib,json,math
from pathlib import Path
from transformers import AutoTokenizer
from universe_prepare_candidates import MODEL,REV
def examples():
    for a in range(2,102):
        for b in range(2,102):
            g=f"numbers:{min(a,b)}:{max(a,b)}"
            yield "math",g,f"Find the greatest common divisor of {a} and {b}.",f"The Euclidean algorithm gives gcd({a}, {b}) = {math.gcd(a,b)}."
            yield "math",g,f"Find the least common multiple of {a} and {b}.",f"Using lcm = product / gcd, the result is {math.lcm(a,b)}."
            yield "math",g,f"A rectangle measures {a} cm by {b} cm. Calculate its area.",f"Area = length times width = {a*b} square centimetres."
            yield "instruction",g,f"A sample has {a} successes in {a+b} independent trials. Explain how to estimate the success probability.",f"Divide the observed successes by the total trials: {a}/{a+b}. This is a sample proportion, not a guarantee of the true population probability."
            yield "instruction",g,f"A researcher compares groups of {a} and {b} participants. Is unequal sample size alone proof of bias?",f"No. Unequal sample sizes ({a} and {b}) alone do not establish bias. Examine allocation, selection, confounding and uncertainty before drawing conclusions."
            yield "instruction",g,f"An experiment records {a} units before intervention and {a+b} afterward. Explain the observed change and a limitation.",f"The observed increase is {b} units. Without a suitable comparison or control, the change alone does not establish that the intervention caused it."
def main():
    t=AutoTokenizer.from_pretrained(MODEL,revision=REV,trust_remote_code=True)
    stats={};seen=set();groups={}
    with Path("universe-curriculum.jsonl").open("x") as f:
        for category,group,prompt,answer in examples():
            if prompt in seen:continue
            seen.add(prompt)
            split="validation" if int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%10==0 else "train"
            n=len(t.encode(answer,add_special_tokens=False))+int(t.eos_token_id is not None)
            key=category+":"+split
            s=stats.setdefault(key,{"rows":0,"answer_targets":0})
            s["rows"]+=1;s["answer_targets"]+=n
            groups.setdefault(key,set()).add(group)
            f.write(json.dumps({"category":category,"group":group,"split":split,"prompt":prompt,"answer":answer,"answer_targets":n,"source":"original-procedural-universe","training_approved":False})+"\n")
    for k,s in stats.items():s["groups"]=len(groups[k])
    report={"counts":stats,"training_approved":False,"limitations":["Six template families only","Not independently reviewed","Benchmark contamination screening pending","Not evidence of broad instruction diversity"]}
    Path("universe-curriculum-summary.json").write_text(json.dumps(report,indent=2))
    print("UNIVERSE_CURRICULUM",json.dumps(report))
if __name__=="__main__":main()
