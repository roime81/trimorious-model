"""Read-only audit; never execute remote model code."""
import argparse, ast, hashlib, json, math
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
from tokenizers import Tokenizer
from safetensors import safe_open

REPO = "roime81/trimorious-22-bio-TRIMORIOUS_BIO_v2.2"
PATTERNS = ["*.json", "*.md", "*.py", "*.txt", "*.jinja", "*.yaml", "*.yml", "LICENSE", "CITATION.cff", ".gitattributes", "src/*", "tokenizer/*"]

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def audit(root, info, weights):
    cfg = read_json(root / "config.json")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    mapping = tok.get_vocab(with_added_tokens=True)
    ids = sorted(mapping.values())
    cases = ["0123456789", "P(θ | D) ∝ P(D | θ)P(θ)", "∇²ψ + k²ψ = 0", "C₆H₁₂O₆", "def f(x):\n    return x**2", "BRCA1 c.5266dupC", "Hello, world!"]
    token_checks = []
    for sample in cases:
        e = tok.encode(sample, add_special_tokens=False)
        decoded = tok.decode(e.ids, skip_special_tokens=False)
        token_checks.append({"text":sample,"ids":e.ids,"decoded":decoded,"exact_roundtrip":decoded==sample})
    sources = {}
    for path in sorted(root.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            sources[str(path.relative_to(root))] = {"classes":[n.name for n in ast.walk(tree) if isinstance(n,ast.ClassDef)],"sha256":sha256(path)}
        except (SyntaxError, UnicodeError) as exc:
            sources[str(path.relative_to(root))] = {"error":str(exc)}
    tensors = {}
    if weights:
        for path in sorted(root.glob("*.safetensors")):
            with safe_open(str(path), framework="np") as f:
                for name in f.keys():
                    if name in tensors:
                        raise ValueError("Duplicate checkpoint tensor: "+name)
                    s=f.get_slice(name)
                    tensors[name]={"shape":list(s.get_shape()),"dtype":str(s.get_dtype()),"file":path.name}
    q=cfg.get("num_attention_heads",cfg.get("heads"))
    kv=cfg.get("num_key_value_heads",cfg.get("kv_heads"))
    report={"repo":REPO,"revision":info.sha,"config":cfg,
        "tokenizer_config":read_json(root/"tokenizer_config.json") if (root/"tokenizer_config.json").exists() else None,
        "vocab_base":tok.get_vocab_size(with_added_tokens=False),"vocab_actual":len(mapping),
        "contiguous_ids":ids==list(range(len(ids))),
        "vocab_matches_config":cfg.get("vocab_size")==len(mapping),
        "target_32768":len(mapping)==32768,
        "tokenization_cases":token_checks,"attention_config":{"q":q,"kv":kv,"gqa_candidate":isinstance(q,int) and isinstance(kv,int) and 0<kv<q and q%kv==0},
        "source_classes":sources,"checkpoint_tensors":tensors,
        "checkpoint_tensor_elements":sum(math.prod(v["shape"]) for v in tensors.values()) if tensors else None,
        "files":[{"name":f.rfilename,"size":f.size} for f in info.siblings],
        "local_sha256":{str(p.relative_to(root)):sha256(p) for p in sorted(root.rglob("*")) if p.is_file() and ".cache" not in p.parts},
        "limitations":"Static audit only. Config head counts do not prove actual GQA execution; tensor elements include buffers. No benchmark or training executed."}
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--revision",default="main")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    api=HfApi(token=False)
    info=api.model_info(REPO,revision=a.revision,files_metadata=True)
    root=Path(snapshot_download(REPO,revision=info.sha,token=False,local_dir=a.out/"snapshot",allow_patterns=PATTERNS+(["*.safetensors"] if a.weights else [])))
    report=audit(root,info,a.weights)
    (a.out/"audit.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in {"checkpoint_tensors","source_classes","files","local_sha256"}},indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()
