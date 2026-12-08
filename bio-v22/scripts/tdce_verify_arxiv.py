import json,re,time,hashlib,urllib.request,urllib.parse,xml.etree.ElementTree as ET
from pathlib import Path
ALLOWED={"https://creativecommons.org/licenses/by/4.0/":"cc-by-4.0","https://creativecommons.org/licenses/by/3.0/":"cc-by-3.0","https://creativecommons.org/publicdomain/zero/1.0/":"cc0-1.0"}
def canonical(s):
    return str(s).strip().replace("http://creativecommons.org/","https://creativecommons.org/").rstrip("/")+"/"
def main():
    rows=json.loads(Path("inputs/tdce-arxiv-probe.json").read_text())
    results=[]
    for r in rows:
        m=r["metadata"];url=str(m.get("url",""))
        match=re.fullmatch(r"https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?)(?:\.pdf)?/?",url)
        result={"id":r["id"],"text_sha256":r["text_sha256"],"source_url":url,"training_approved":False}
        if not match:
            result["status"]="unsupported_identifier";results.append(result);continue
        ident=match.group(1);base=re.sub(r"v[0-9]+$","",ident)
        endpoint="https://export.arxiv.org/oai2?"+urllib.parse.urlencode({"verb":"GetRecord","metadataPrefix":"arXiv","identifier":"oai:arXiv.org:"+base})
        try:
            req=urllib.request.Request(endpoint,headers={"User-Agent":"TRIMORIOUS-TDCE/1.0 research metadata verification"})
            with urllib.request.urlopen(req,timeout=30) as response:raw=response.read(2000000)
            root=ET.fromstring(raw);ns={"a":"http://arxiv.org/OAI/arXiv/"}
            lic=root.findtext(".//a:license",namespaces=ns);title=root.findtext(".//a:title",namespaces=ns)
            authors=[" ".join(filter(None,[a.findtext("a:forenames",namespaces=ns),a.findtext("a:keyname",namespaces=ns)])) for a in root.findall(".//a:author",ns)]
            license_id=ALLOWED.get(canonical(lic))
            result.update(evidence_url=endpoint,evidence_sha256=hashlib.sha256(raw).hexdigest(),original_license=lic,license=license_id,title=title,authors=authors,metadata_license=m.get("license"),status="evidence_match_pending_version_and_third_party_review" if license_id and canonical(lic)==canonical(m.get("license")) and title and authors else "unresolved")
            Path("tdce-evidence").mkdir(exist_ok=True);Path("tdce-evidence",base+".xml").write_bytes(raw)
        except Exception as e:result.update(status="fetch_failed",error=str(e))
        results.append(result);time.sleep(3)
    Path("tdce-arxiv-evidence.json").write_text(json.dumps(results,indent=2))
    from collections import Counter
    print("TDCE_EVIDENCE",json.dumps(dict(Counter(r["status"] for r in results))))
if __name__=="__main__":main()
