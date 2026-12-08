import json
from collections import Counter
from datasets import load_dataset
from huggingface_hub import HfApi
SOURCES={"common-pile/project_gutenberg":"01dc90a5002f8977c7fb03a372c14bca29c65cf1","common-pile/peS2o":"2caeba1585aaafa3c965410d80af85b09ed11cd9"}
def main():
    api=HfApi()
    for repo,rev in SOURCES.items():
        assert api.dataset_info(repo,revision=rev).sha==rev
        ds=load_dataset(repo,revision=rev,split="train",streaming=True)
        fields=Counter(); licenses=Counter(); n=0
        for row in ds.take(100):
            meta=row.get("metadata",{})
            if isinstance(meta,str):meta=json.loads(meta)
            fields.update("row."+k for k in row)
            if isinstance(meta,dict):
                fields.update("metadata."+k for k in meta)
                for k,v in meta.items():
                    if "licen" in k.lower() or "copyright" in k.lower():licenses[(k,str(v)[:200])]+=1
            n+=1
        assert n==100
        print(json.dumps({"repo":repo,"revision":rev,"sampled":n,"fields":dict(fields),"license_values":[[k,v,c] for (k,v),c in licenses.items()]}),flush=True)
if __name__=="__main__":main()
