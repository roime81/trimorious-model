"""Deterministic original, programmatically solved numerical curriculum.
No benchmark examples, answers or external copyrighted question banks.
"""
import argparse,hashlib,json,random,re
from fractions import Fraction
from pathlib import Path
SEED=20261209
KINDS=("addition","subtraction","multiplication","division","linear_equation","percentage","ratio","mean","area","unit_conversion","fraction","probability")
def make(r,kind):
    a,b=r.randint(2,199),r.randint(2,99)
    if kind=="addition": q=f"Calculate {a} + {b}."; val=a+b; why=f"{a} + {b} = {val}."
    elif kind=="subtraction": q=f"Calculate {a} - {b}."; val=a-b; why=f"{a} - {b} = {val}."
    elif kind=="multiplication": q=f"Calculate {a} times {b}."; val=a*b; why=f"{a} * {b} = {val}."
    elif kind=="division": q=f"Compute {a*b} divided by {b}."; val=a; why=f"{b} * {a} = {a*b}."
    elif kind=="linear_equation":
        x=r.randint(-30,80); q=f"Solve for x: {b}x + {a} = {b*x+a}."; val=x; why=f"Subtract {a} and divide by {b}: x = {x}.";assert b*val+a==b*x+a
    elif kind=="percentage":
        p=r.choice([5,10,15,20,25,30,40,50,60,75,80,90]); total=100*a; q=f"What is {p} percent of {total}?";val=total*p//100;why=f"{total} * {p} / 100 = {val}.";assert Fraction(total*p,100)==val
    elif kind=="ratio":
        n=r.randint(2,20); q=f"For a ratio of {a}:{b}, the first quantity is {a*n}. Find the second quantity.";val=b*n;why=f"The scale is {n}; {b} * {n} = {val}.";assert Fraction(a*n,val)==Fraction(a,b)
    elif kind=="mean":
        d=r.randint(1,50);q=f"Find the arithmetic mean of {a-d}, {a}, and {a+d}.";val=a;why=f"The sum is {3*a}; divide by 3 to get {val}.";assert Fraction(a-d+a+a+d,3)==val
    elif kind=="area":q=f"A rectangle has length {a} cm and width {b} cm. Find its area in square centimetres.";val=a*b;why=f"Area = {a} * {b} = {val}."
    elif kind=="unit_conversion":q=f"Convert {a} metres to centimetres.";val=a*100;why=f"One metre is 100 centimetres; {a} * 100 = {val}."
    elif kind=="fraction":
        n=r.randint(2,12);q=f"Find {a}/{n} of {n*b}.";val=a*b;why=f"Divide {n*b} by {n}, then multiply by {a}: {val}.";assert Fraction(a,n)*(n*b)==val
    elif kind=="probability":
        n=r.choice([4,5,10,20,25,50,100]);k=r.randint(1,n-1);q=f"A box has {k} red and {n-k} blue counters. What percentage of its counters are red?";val=100*k//n;why=f"{k}/{n} * 100 = {val} percent.";assert Fraction(100*k,n)==val
    else:raise ValueError(kind)
    assert isinstance(val,int) and why
    key=hashlib.sha256((kind+"|"+q).encode()).hexdigest()
    return {"id":key,"kind":kind,"question":q,"answer":str(val),"explanation":why,"provenance":"original deterministic template with exact integer/Fraction arithmetic"}
def generate(train_n=4096,val_n=256):
    r=random.Random(SEED); seen=set();train=[];val=[]
    while len(train)<train_n or len(val)<val_n:
        kind=KINDS[r.randrange(len(KINDS))]
        row=make(r,kind)
        if row["id"] in seen:continue
        seen.add(row["id"])
        split="validation" if int(row["id"][:8],16)%10==0 else "train"
        target=val if split=="validation" else train
        limit=val_n if split=="validation" else train_n
        if len(target)<limit:target.append(row)
    assert not ({x["id"] for x in train}&{x["id"] for x in val})
    return train,val
def prompt(row,reason=False):
    return "Question: "+row["question"]+("\nExplain briefly, then give the final number.\nAnswer:" if reason else "\nGive only the final number.\nAnswer:")
def completion(row,reason=False):
    return (" "+row["explanation"]+"\nFinal answer: "+row["answer"]) if reason else " "+row["answer"]
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);train,val=generate()
    for name,rows in (("train",train),("validation",val)):
        (a.out/(name+".jsonl")).write_text("".join(json.dumps(x)+"\n" for x in rows),encoding="utf-8")
    print("MATH_CURRICULUM",len(train),len(val),flush=True)
if __name__=="__main__":main()
