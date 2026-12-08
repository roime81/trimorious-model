import hashlib,json,re,xml.etree.ElementTree as ET
from pathlib import Path
from transformers import AutoTokenizer
from universe_prepare_candidates import MODEL,REV
def main():
    rows=json.loads(Path("normalized/tdce-normalized-evidence.json").read_text())
    ns={"a":"http://arxiv.org/OAI/arXiv/","o":"http://www.openarchives.org/OAI/2.0/"}
    # Retain original evidence; no claim that the aggregated full text is cleared.
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,trust_remote_code=True)
    out=Path("abstract-pilot");out.mkdir()
    count=0;targets=0
    with (out/"abstracts.jsonl").open("x") as f:
        for r in rows:
            if not r["license_evidence_match"]:continue
            ident=re.search(r"\d{4}\.\d{4,5}",r["source_url"]).group()
            raw=(Path("evidence/tdce-evidence")/(ident+".xml")).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==r["evidence_sha256"]
            root=ET.fromstring(raw)
            abstract=root.findtext(".//a:abstract",namespaces=ns)
            stamp=root.findtext(".//o:datestamp",namespaces=ns)
            if not abstract or not stamp:continue
            body=abstract.strip()
            n=max(0,len(tok.encode(body,add_special_tokens=False))-1)
            record={"document_id":ident,"text":body,"sha256":hashlib.sha256(body.encode()).hexdigest(),"source_revision":stamp,"revision_type":"OAI record datestamp, not paper version","original_source_url":"https://arxiv.org/abs/"+ident,"license":r["normalized_license"],"license_evidence_url":r["evidence_url"],"license_evidence_sha256":r["evidence_sha256"],"attribution":{"title":r["title"],"authors":r["authors"]},"category":"science","training_approved":False,"benchmark_screened":False,"candidate_targets":n}
            f.write(json.dumps(record)+"\n");count+=1;targets+=n
    print("TDCE_ABSTRACT_MATERIALIZED",json.dumps({"records":count,"candidate_targets":targets,"approved_targets":0}))
if __name__=="__main__":main()
