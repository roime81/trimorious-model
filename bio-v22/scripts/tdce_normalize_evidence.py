import json,re,collections
from pathlib import Path
ALLOWED={"https://creativecommons.org/licenses/by/4.0/":"cc-by-4.0","https://creativecommons.org/licenses/by/3.0/":"cc-by-3.0","https://creativecommons.org/publicdomain/zero/1.0/":"cc0-1.0"}
def canonical(value):
    urls=re.findall(r'https?://[^\s]+',str(value))
    if len(urls)!=1:return None
    return urls[0].replace("http://creativecommons.org/","https://creativecommons.org/").rstrip("/")+"/"
def main():
    rows=json.loads(Path("inputs/tdce-arxiv-evidence.json").read_text())
    counts=collections.Counter()
    for r in rows:
        a=canonical(r.get("metadata_license"));b=canonical(r.get("original_license"))
        matched=bool(a and a==b and a in ALLOWED and r.get("authors") and r.get("title") and r.get("evidence_sha256"))
        r.update(normalized_license=ALLOWED.get(b),license_evidence_match=matched,training_approved=False,status="matched_pending_version_and_third_party" if matched else "review_or_exclude")
        counts[r["status"]]+=1
    Path("tdce-normalized-evidence.json").write_text(json.dumps(rows,indent=2))
    print("TDCE_NORMALIZED",json.dumps(dict(counts)))
if __name__=="__main__":main()
