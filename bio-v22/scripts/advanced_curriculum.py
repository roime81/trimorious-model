"""Original deterministic math/scientific instruction templates.
Exact integer/rational calculations, no public benchmark answers or external question banks.
"""
import hashlib,random
from fractions import Fraction
SEED=20261210
KINDS=("two_step","linear_system","quadratic_eval","derivative","integral","determinant","matrix_product","modular","geometric_sum","variance","expectation","conditional_probability","density","ohm","kinetic_energy","frequency","dilution","uncertainty","hypothesis","control","replication","confounding","dimensional","falsifiability")
def make(r,kind):
    a,b,c=[r.randint(2,24) for _ in range(3)]
    numeric=True
    if kind=="two_step":
        q=f"A laboratory has {a} boxes with {b} samples each and discards {c} samples. How many remain?";v=a*b-c;e=f"Multiply {a} by {b}, then subtract {c}: {v}."
    elif kind=="linear_system":
        x,y=a,b;u,w=c+1,c+2
        q=f"Given x+y={x+y} and {u}x+{w}y={u*x+w*y}, find x.";v=x;e=f"Subtract {u} times the first equation from the second to obtain y={y}; x={x+y}-{y}={x}.";assert u*v+w*(x+y-v)==u*x+w*y
    elif kind=="quadratic_eval":
        q=f"Evaluate {a}x^2-{b}x+{c} at x=3.";v=9*a-3*b+c;e=f"Substitute x=3: {9*a}-{3*b}+{c}={v}."
    elif kind=="derivative":
        q=f"For f(x)={a}x^3+{b}x^2+{c}x, evaluate f'(2).";v=12*a+4*b+c;e=f"Differentiate term by term: 3({a})x^2+2({b})x+{c}; at 2 the value is {v}."
    elif kind=="integral":
        q=f"Evaluate the definite integral of {2*a}x+{b} from x=0 to x={c}.";v=a*c*c+b*c;e=f"The antiderivative is {a}x^2+{b}x. Evaluate at {c} and subtract its value at zero: {v}."
    elif kind=="determinant":
        q=f"Find the determinant of the matrix [[{a},{b}],[{c},{a+1}]].";v=a*(a+1)-b*c;e=f"ad-bc = {a}*{a+1}-{b}*{c}={v}."
    elif kind=="matrix_product":
        q=f"Compute the first component of [[{a},{b}],[{c},{a+1}]] times the column vector [{b},{c}].";v=a*b+b*c;e=f"Take the dot product of the first row with the vector: {a}*{b}+{b}*{c}={v}."
    elif kind=="modular":
        q=f"Find the remainder when {a*b+c} is divided by {b}.";v=(a*b+c)%b;e=f"Use integer division; the remainder is {v}."
    elif kind=="geometric_sum":
        q=f"Sum the first three terms of a geometric sequence starting at {a} with ratio {b}.";v=a*(1+b+b*b);e=f"Sum {a}, {a*b}, and {a*b*b}: {v}."
    elif kind=="variance":
        q=f"Calculate the population variance of {a-b}, {a-b}, {a+b}, and {a+b}.";v=b*b;e=f"The mean is {a}; all four squared deviations equal {b*b}. Their average is {v}."
    elif kind=="expectation":
        q=f"A fair coin pays {2*a} units for heads and {2*b} for tails. Find the expected payout.";v=a+b;e=f"Each outcome has probability one half, so the expectation is ({2*a}+{2*b})/2={v}."
    elif kind=="conditional_probability":
        k=r.randint(1,19);q=f"Among 20 selected specimens, {k} are positive. What is the percentage positive within this selected group?";v=5*k;e=f"The denominator is the selected group of 20; 100*{k}/20={v} percent."
    elif kind=="density":
        q=f"A specimen has mass {a*b} grams and volume {b} cubic centimetres. Find density in grams per cubic centimetre.";v=a;e=f"Density equals mass divided by volume: {a*b}/{b}={v}."
    elif kind=="ohm":
        q=f"An ohmic resistor of {a} ohms carries {b} amperes. Find the voltage in volts.";v=a*b;e=f"Ohm's law gives V=IR={b}*{a}={v}."
    elif kind=="kinetic_energy":
        q=f"A body of mass {2*a} kg moves at {b} metres per second. Find its classical kinetic energy in joules.";v=a*b*b;e=f"Kinetic energy is mv^2/2, so {2*a}*{b}^2/2={v}."
    elif kind=="frequency":
        q=f"A signal makes {a*b} cycles in {b} seconds. Find its frequency in hertz.";v=a;e=f"Frequency is cycles per second: {a*b}/{b}={v}."
    elif kind=="dilution":
        q=f"Assume additive volumes. {a} mL of a {b*10} mmol/L solution is diluted to {a*10} mL. Find the final concentration in mmol/L.";v=b;e=f"Conserve solute: C2=C1 V1/V2={b*10}*{a}/{a*10}={v}."
    elif kind=="uncertainty":
        q=f"An instrument reads {a*b} units with absolute uncertainty {b} units. Express the relative uncertainty as a fraction with numerator one. What is the denominator?";v=a;e=f"Relative uncertainty is {b}/{a*b}=1/{a}."
    elif kind=="hypothesis":
        numeric=False;alpha=r.choice([1,5,10]);pv=r.choice([1,2,3,4,5,6,7,8,9,10,11,12]);q=f"A prespecified test reports p={pv/100:.2f} with alpha={alpha/100:.2f}. Under the rule p <= alpha, what is the statistical decision about the null hypothesis?";v="Reject the null hypothesis." if pv<=alpha else "Fail to reject the null hypothesis.";e=v
    elif kind=="control":
        numeric=False;v=r.choice(["temperature","pressure","light intensity","nutrient concentration","voltage","humidity"]);q=f"A controlled experiment varies {v} over {a} levels and holds the other conditions fixed. Identify the independent variable.";e=v
    elif kind=="replication":
        numeric=False;v="Independent replication.";q=f"A second laboratory repeats an experiment with {a} independent specimens using the stated protocol. What research practice is illustrated?";e=v
    elif kind=="confounding":
        numeric=False;v="Potential confounding.";q=f"In an observational study, exposure groups differ in both the exposure and age by {a} years. What methodological concern should be investigated?";e=v
    elif kind=="dimensional":
        numeric=False;v="Metres per second.";q=f"A distance of {a*b} metres is divided by a duration of {b} seconds. What are the resulting SI units?";e=v
    elif kind=="falsifiability":
        numeric=False;v="A testable prediction.";q=f"A hypothesis specifies that the measured quantity will rise by at least {a} units under a defined intervention. What scientific feature does this quantitative statement provide?";e=v
    else:raise ValueError(kind)
    if numeric:assert isinstance(v,int)
    ans=str(v)
    h=hashlib.sha256((kind+"|"+q).encode()).hexdigest()
    return {"id":h,"kind":kind,"question":q,"answer":ans,"explanation":e,"numeric":numeric,"provenance":"original deterministic exact-rule template"}
def generate(train_n=4096,val_n=512):
    r=random.Random(SEED);seen=set();train=[];val=[]
    # Avoid rare finite-support instruction families dominating or exhausting sampling.
    while len(train)<train_n or len(val)<val_n:
        k=r.choice(KINDS)
        row=make(r,k)
        if row["id"] in seen:continue
        seen.add(row["id"])
        target=val if int(row["id"][:8],16)%10==0 else train
        limit=val_n if target is val else train_n
        if len(target)<limit:target.append(row)
    return train,val
def prompt(row,reason=False):
    suffix=("Explain briefly, then state the final number." if reason else "Give only the final number.") if row["numeric"] else "Give a concise scientific answer."
    return "Question: "+row["question"]+"\n"+suffix+"\nAnswer:"
def completion(row,reason=False):
    return " "+(row["explanation"]+"\nFinal answer: "+row["answer"] if row["numeric"] and reason else row["answer"])
