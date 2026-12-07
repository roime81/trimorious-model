"""Bounded scientific corpus ingestion and legacy dataset audit.
No publication of raw text. Record-level CC-BY/CC0/public-domain allowlist for papers.
"""
import argparse,hashlib,json,re,sys,collections,unicodedata
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi,hf_hub_download
from transformers import AutoTokenizer
from multidisciplinary_pilot import REPO,benchmark_items,sha,dump
START="f3d68be5c4323411fb98352187efd538960f03f2"
PINNED={"common-pile/arxiv_papers":"963fe980c55b353980653f1a27c1dc0c8a2d7058","common-pile/peS2o":"2caeba1585aaafa3c965410d80af85b09ed11cd9"}

LEGACY={
"trimorious-symbolic-trajectories":"D13 symbolic reasoning; audit only",
"trimorious-scientific-instructions":"D11 research methodology / instruction SFT; audit only",
"trimorious-knowledge-base":"D14 knowledge retrieval; audit only",
"trimorious-agentic-reasoning-knowledge":"D17/D18 criticism and interdisciplinary reasoning; audit only"}
PAPERS=["common-pile/arxiv_papers","common-pile/peS2o"]
def norm(t):return " ".join(unicodedata.normalize("NFKC",t).casefold().split())
def digest(t):return hashlib.sha256(t.encode()).hexdigest()
def words(t):return re.findall(r"\w+",unicodedata.normalize("NFKC",t).casefold())
def shingles(t,n=13):
    w=words(t)
    return (" ".join(w[i:i+n]) for i in range(max(0,len(w)-n+1)))
def metadata(row):
    m=row.get("metadata") or {}
    if isinstance(m,str):
        try:m=json.loads(m)
        except ValueError:return {}
    return m if isinstance(m,dict) else {}
def allowed(m):
    lic=str(m.get("license") or m.get("oa_license") or "").lower().strip()
    if lic in {"ccby","cc-by","cc0","public domain","cc-by-4.0","cc-by-3.0"}:return lic
    if re.fullmatch(r"creative commons - attribution - https://creativecommons\.org/licenses/by/(?:2\.0|2\.5|3\.0|4\.0)/?",lic):return lic
    if lic.startswith("https://creativecommons.org/licenses/by/") or lic.startswith("https://creativecommons.org/publicdomain/zero/"):return lic
    return None
def main():
    p=argparse.ArgumentParser();p.add_argument("--seed-corpus",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--reports",type=Path,required=True);p.add_argument("--papers-per-source",type=int,default=400);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);a.reports.mkdir(parents=True,exist_ok=True)
    api=HfApi(token=False)
    audits=[]
    for name,category in LEGACY.items():
        repo="roime81/"+name
        audit={"repo":repo,"catalogue_mapping":category,"included_in_training":False}
        try:
            info=api.dataset_info(repo,files_metadata=True)
            audit.update(revision=info.sha,card_license=getattr(info.card_data,"license",None),files=[{"name":f.rfilename,"size":f.size} for f in info.siblings])
            data=load_dataset(repo,revision=info.sha,split="train",streaming=True)
            sample=list(data.take(100)); fingerprints=[digest(json.dumps(r,sort_keys=True,default=str)) for r in sample]
            audit.update(sampled_rows=len(sample),sample_exact_duplicates=len(sample)-len(set(fingerprints)),sample_fields=sorted({k for r in sample for k in r}),status="sample_audited_not_cleared_for_training")
        except Exception as e:audit.update(status="blocked",error=str(e)[:500])
        audits.append(audit);print("LEGACY_AUDIT",repo,audit["status"],flush=True)
    dump(a.reports/"dataset_audit.json",{"legacy_sources":audits,"mapping_note":"New D01–D18 catalogue mapping, not a renaming of original D01–D04. Source counts and licences remain subject to review. No legacy content used in this run."})
    tok=AutoTokenizer.from_pretrained(REPO,revision=START,token=False)
    prev=json.loads(Path(hf_hub_download(REPO,"training_manifest.json",revision=START,token=False)).read_text())
    old={r["document_sha256"] for k in ("train_documents","validation_documents") for r in prev.get(k,[])}
    earlier=json.loads(Path(hf_hub_download(REPO,"previous_training_manifest.json",revision=START,token=False)).read_text())
    old.update(r["document_sha256"] for k in ("train_documents","validation_documents") for r in earlier.get(k,[]))
    initial=json.loads(Path(hf_hub_download(REPO,"training_manifest.json",revision="9c2878807ce493d3363965c11e9913180fc18671",token=False)).read_text())
    old.update(r["document_sha256"] for k in ("train_documents","validation_documents") for r in initial.get(k,[]))
    all_items,bench_meta=benchmark_items(0)
    forbidden=set()
    for group in all_items.values():
        for item in group:forbidden.update(shingles(item["prompt"]))
    seen=set();records=[];counts=collections.Counter();tokens=collections.Counter();rejected=collections.Counter()
    def accept(row):
        text=row["text"]; rawhash=digest(text); key=digest(norm(text))
        if rawhash in old:rejected["prior_pilot_document"]+=1;return False
        if key in seen:rejected["exact_normalized_duplicate"]+=1;return False
        if any(s in forbidden for s in shingles(text)):rejected["exact_benchmark_13word_overlap"]+=1;return False
        n=len(tok.encode(text,add_special_tokens=False,verbose=False))
        if n<65:rejected["too_short"]+=1;return False
        seen.add(key)
        row["sha256"]=rawhash
        row["tokens"]=n
        row["split"]="validation" if int(rawhash[:8],16)%10==0 else "train"
        counts[row["source"]]+=1;tokens[row["split"]]+=n
        out.write(json.dumps(row,ensure_ascii=False)+"\n")
        records.append({k:v for k,v in row.items() if k!="text"})
        return True
    with (a.out/"documents.jsonl").open("w",encoding="utf-8") as out:
        seed_manifest=json.loads((a.seed_corpus/"source_manifest.json").read_text())
        source_licenses={x["source"].removeprefix("https://github.com/"):x["license"] for x in seed_manifest["sources"]}
        for line in (a.seed_corpus/"documents.jsonl").open(encoding="utf-8"):
            r=json.loads(line);r["license"]=source_licenses[r["source"]];r["category"]="D12 scientific software";accept(r)
        for repo in PAPERS:
            rev=PINNED[repo]
            data=load_dataset(repo,revision=rev,split="train",streaming=True)
            acquired=0
            for i,row in enumerate(data):
                if i>=6000 or acquired>=a.papers_per_source:break
                m=metadata(row);lic=allowed(m)
                if not lic:rejected["license_not_allowlisted"]+=1;continue
                text=row.get("text")
                if not isinstance(text,str) or len(text)<3000 or len(text)>300000:rejected["paper_length"]+=1;continue
                rid=str(row.get("id") or m.get("arxiv_id") or digest(text))
                fields=m.get("extfieldsofstudy") or m.get("categories") or m.get("subjects")
                if accept({"source":repo,"revision":rev,"path":rid,"text":text,"license":lic,"category":"D01 full-text scientific literature","fields":fields,"attribution":{k:m[k] for k in ("authors","oa_url","title","doi","license","oa_license") if k in m}}):acquired+=1
            print("PAPER_SOURCE",repo,rev,acquired,flush=True)
            if acquired!=a.papers_per_source:raise RuntimeError("Insufficient eligible full-text papers: "+repo)
    report={"purpose":"expanded pinned multidisciplinary continuation corpus for one-million-target cycle","parent_revision":START,"documents":len(records),"source_counts":dict(counts),"token_counts":dict(tokens),"total_tokens":sum(tokens.values()),"rejections":dict(rejected),"benchmark_sources":bench_meta,"screening":"Exact normalized dedup and exact 13-word overlap against all available PubMedQA/GPQA/GSM8K prompts; document hash holdout; prior pilot documents excluded. No guarantee against paraphrase or inherited leakage.","seed_source_manifest":seed_manifest,"records":records,"licensing_note":"Paper metadata allowlist is not legal certification. Original attribution and source revisions retained; raw text not redistributed by this workflow."}
    dump(a.out/"source_manifest.json",report)
    dump(a.reports/"corpus_manifest.json",report)
    print("CORPUS",json.dumps({k:report[k] for k in ("documents","source_counts","token_counts","total_tokens","rejections")}),flush=True)
if __name__=="__main__":main()
