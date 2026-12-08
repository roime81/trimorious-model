"""Audit original curriculum; never promote inadequate data."""
import json
from collections import Counter,defaultdict
from pathlib import Path
from build_instruction_pilot import examples
import hashlib
def main():
    counts=Counter(); groups=defaultdict(set); answers=defaultdict(set); prompts=set(); duplicates=0
    for kind,group,prompt,answer in examples():
        split="validation" if int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%10==0 else "train"
        counts[kind,split]+=1
        groups[kind,split].add(group)
        answers[kind,split].add(answer)
        if prompt in prompts:duplicates+=1
        prompts.add(prompt)
    gates={}
    for kind in ("instruction","math"):
        gates[kind]={"train_groups":len(groups[kind,"train"]),"validation_groups":len(groups[kind,"validation"]),"unique_train_answers":len(answers[kind,"train"]),"group_disjoint":not bool(groups[kind,"train"] & groups[kind,"validation"])}
        g=gates[kind]
        g["pilot_coverage_pass"]=g["train_groups"]>=100 and g["validation_groups"]>=20 and g["unique_train_answers"]>=100 and g["group_disjoint"] and duplicates==0
    report={"gates":gates,"duplicate_prompts":duplicates,"training_approved":False,"remaining":["independent content review","benchmark contamination screening","token budget","diversity beyond templates"]}
    Path("curriculum-audit.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
if __name__=="__main__":main()
