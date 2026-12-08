"""Original procedural examples; pilot only, not benchmark or broad instruction corpus."""
import json,hashlib
from pathlib import Path
from transformers import AutoTokenizer
from build_review_inventory import MODEL,REV
def examples():
    for n in range(2,102):
        for m in range(2,22):
            group=f"arithmetic:{n}:{m}"
            yield "math",group,f"A laboratory has {n} trays with {m} samples in each tray. How many samples are there? Explain.",f"Multiply the number of trays by the samples per tray: {n} × {m} = {n*m}. There are {n*m} samples."
            yield "math",group,f"Calculate the sum of {n} and {m}.",f"{n} + {m} = {n+m}."
    concepts=[
      ("controlled experiment","Change one factor while holding relevant other factors constant. Compare outcomes with a control condition."),
      ("hypothesis","A hypothesis is a testable proposed explanation or prediction. Evidence can support or challenge it."),
      ("measurement uncertainty","Measurement uncertainty describes the doubt associated with a measured value. Report it alongside the estimate."),
      ("correlation","Correlation describes association between variables. It does not by itself establish causation."),
      ("replication","Replication repeats an investigation to assess whether its findings are reproducible."),
      ("ant colony optimization","Ant colony optimization uses candidate solutions and pheromone-like feedback to guide a search. Evaporation helps reduce persistent bias toward earlier paths."),
      ("validation set","A validation set is separate from training data and is used to guide model selection. A separate test set assesses final performance."),
      ("energy conservation","Energy can change form or move between systems. In an isolated system, total energy remains constant.")]
    for concept,answer in concepts:
        for prompt in (f"Explain {concept} in plain English.",f"Give a concise definition of {concept}.",f"What does {concept} mean in scientific research?"):
            yield "instruction",concept,prompt,answer
def main():
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,trust_remote_code=True)
    stats={}
    with Path("original-curriculum-pilot.jsonl").open("x") as f:
        for kind,group,prompt,answer in examples():
            h=hashlib.sha256(group.encode()).hexdigest()
            split="validation" if int(h[:8],16)%10==0 else "train"
            ids=tok.encode(answer,add_special_tokens=False)
            n=len(ids)+(tok.eos_token_id is not None)
            key=kind+":"+split
            s=stats.setdefault(key,{"rows":0,"answer_targets":0})
            s["rows"]+=1;s["answer_targets"]+=n
            f.write(json.dumps({"category":kind,"group":group,"split":split,"prompt":prompt,"answer":answer,"source":"original-procedural-pilot","answer_targets":n,"training_approved":False},ensure_ascii=False)+"\n")
    Path("curriculum-pilot-summary.json").write_text(json.dumps({"tokenizer_revision":REV,"counts":stats,"limitations":["Narrow templates","No independent quality review","Not contamination screened","Not approved for training"]},indent=2))
    print(json.dumps(stats),flush=True)
if __name__=="__main__":main()
