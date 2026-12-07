"""Bounded scientific software documentation seed; no code execution.
This is a tokenizer pilot, not the full scientific pretraining corpus.
All sources are checked for permissive licensing and exact revisions.
"""
import argparse,hashlib,json,subprocess,tempfile
from pathlib import Path

SOURCES=[
 ("numpy/numpy","LICENSE.txt","doc/source","BSD-3-Clause"),
 ("scipy/scipy","LICENSE.txt","doc/source","BSD-3-Clause"),
 ("sympy/sympy","LICENSE","doc/src","BSD-3-Clause"),
 ("astropy/astropy","LICENSE.rst","docs","BSD-3-Clause"),
 ("rdkit/rdkit","license.txt","Docs/Book","BSD-3-Clause"),
 ("biopython/biopython","LICENSE.rst","Doc/Tutorial","Biopython License Agreement"),
 ("scikit-learn/scikit-learn","COPYING","doc","BSD-3-Clause"),
]
PINS={"numpy/numpy":"c7ec8415ddf60962cea8a183baaaa25fca4aea35","scipy/scipy":"baf5ffb143ec1b44d3ac6c5ea319bcbaafc62bda","sympy/sympy":"82631a22492fb580b410927e17593b7d6b6fdac0","astropy/astropy":"57c012b6714f4c92b8d366b6eae21f8db9c6071f","rdkit/rdkit":"1566c608bf27b20629b3f5c3c6390c5ae247c12d","biopython/biopython":"671c206e01faccda9e1d9e64b7b2d63d0055f12a","scikit-learn/scikit-learn":"92040160de3c6ce20b53c6456dc5f42a771b5f14"}
SKIP=("noncommercial","non-commercial","all rights reserved","cc by-nc","cc-by-nc","copyrighted material")
def git(*args,cwd=None):
    return subprocess.check_output(["git","-c","core.hooksPath=/dev/null",*args],cwd=cwd,text=True).strip()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    notices=a.out/"source_notices";notices.mkdir(exist_ok=True)
    inventory=[];seen=set()
    with tempfile.TemporaryDirectory() as td, (a.out/"train.txt").open("w",encoding="utf-8") as out, (a.out/"documents.jsonl").open("w",encoding="utf-8") as docs:
        for repo,lic,doc,kind in SOURCES:
            dest=Path(td)/repo.replace("/","_")
            git("clone","--quiet","--depth","1","--filter=blob:none","--sparse","https://github.com/"+repo+".git",str(dest))
            git("sparse-checkout","set",doc,cwd=dest)
            if git("rev-parse","HEAD",cwd=dest)!=PINS[repo]:
                git("fetch","--depth","1","--filter=blob:none","origin",PINS[repo],cwd=dest)
                git("checkout","--detach","FETCH_HEAD",cwd=dest)
            sha=git("rev-parse","HEAD",cwd=dest)
            assert sha==PINS[repo]
            license_text=(dest/lic).read_text(encoding="utf-8")
            low=license_text.lower()
            if kind=="BSD-3-Clause":
                assert "redistribution and use in source and binary forms" in low,repo
            else:
                assert "permission to use, copy, modify, and distribute this software and its" in low,repo
            (notices/(repo.replace("/","_")+".txt")).write_text(license_text,encoding="utf-8")
            records=[];chars=0
            for f in sorted((dest/doc).rglob("*")):
                if not f.is_file() or f.is_symlink() or f.suffix.lower() not in (".rst",".md",".txt"):continue
                relative=str(f.relative_to(dest))
                if any(x.startswith(("_",".")) or x.lower() in ("license","licenses","changelog","changes","release","releases") for x in f.relative_to(dest).parts):continue
                if f.stat().st_size>1_000_000 or any(x in f.name.lower() for x in ("license","copyright","changelog")):continue
                try: raw=f.read_text(encoding="utf-8")
                except UnicodeError:continue
                if any(s in raw.lower() for s in SKIP) or not raw.strip():continue
                digest=hashlib.sha256(raw.encode()).hexdigest()
                normalized=hashlib.sha256(" ".join(raw.split()).encode()).hexdigest()
                if normalized in seen:continue
                if chars+len(raw)>8_000_000:continue
                seen.add(normalized)
                out.write(raw+"\n\n")
                docs.write(json.dumps({"source":repo,"revision":sha,"path":relative,"sha256":digest,"text":raw},ensure_ascii=False)+"\n")
                chars+=len(raw)
                records.append({"path":relative,"text_sha256":digest,"characters":len(raw)})
            if not records:raise SystemExit("No eligible docs: "+repo)
            inventory.append({"source":"https://github.com/"+repo,"revision":sha,"license":kind,"license_file":lic,"characters":chars,"files":records})
            print(repo,sha,len(records),chars,flush=True)
    result={"purpose":"scientific tokenizer seed only; not a full-domain pretraining corpus","sources":inventory,"characters":sum(x["characters"] for x in inventory),"documents":sum(len(x["files"]) for x in inventory),"notes":"Repository-level permissive license and conservative file filtering; explicit third-party rights still require review before broad model training."}
    (a.out/"source_manifest.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("Total",result["documents"],result["characters"])
if __name__=="__main__":main()
