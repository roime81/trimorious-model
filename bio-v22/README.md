# TRIMORIOUS BIO v2.2 engineering workspace

Version remains **2.2**. The original Qwen adapter is isolated. Hugging Face distribution target: `roime81/trimorious-22-bio-TRIMORIOUS_BIO_v2.2`.

## Verified baseline

Hub commit `b496d1eb7d176049c93d3ec1436a873087d265fc`, audited by [GitHub Actions](https://github.com/roime81/trimorious-model/actions/runs/47746962526). The pinned source snapshot and full tensor inventory are preserved in `baseline/`. The checkpoint contains 1,342,400,512 tensor elements and 345 tensors, including 32,768-row embeddings/head. The published tokenizer and config both contain only 342 tokens. Seven round-trip probes failed. Query/KV counts are both 16. Published code uses Top-1 routing and LayerNorm, while checkpoint tensor names show separate attention projections and no C2 utility or trail state.

## Engineering changes

- `candidate/`: integrated native Hugging Face model and config; actual GQA (16 Q / 4 KV), RoPE, RMSNorm, Top-2 SwiGLU MoE, preserved C2 training-step trail equation, explicit lack of KV cache.
- `scripts/prepare_seed_corpus.py`: fixed revision scientific documentation seed with source provenance and permissive-license notices. The first run collected 1,750 documents / 12,543,139 characters across seven repositories.
- `scripts/train_tokenizer.py`: actual 32,768-token byte-level BPE and scientific round-trip checks. Two old token IDs happened to match, but the original 32K mapping is not established; no learned token row is reused.
- `scripts/migrate_candidate.py`: pinned checkpoint hash verification, explicit tensor migration, mean pooling of four old KV heads per group, newly initialized embeddings/head and C2 utility/trail state. BF16 export; report all tensors.
- `tests/`: reference and integrated architecture, causal mask, padding, backward, trail update, native save/reload and generation checks.
- `scripts/stage_candidate.py`: authenticated candidate-only upload, exact artifact hashes, expected parent SHA, explicit stale-file cleanup, preserve main.
- `scripts/promote.py`: separate manual main promotion; refuses migration-only artifacts without post-migration learning and scientific evaluation.

## Reproduce locally

Use Python 3.11 and requirements.txt. From repository root:

```sh
python bio-v22/scripts/audit.py --revision b496d1eb7d176049c93d3ec1436a873087d265fc --out bio-audit --weights
PYTHONPATH=bio-v22 python -m unittest discover -s bio-v22/tests -v
python bio-v22/scripts/prepare_seed_corpus.py --out seed-corpus
python bio-v22/scripts/train_tokenizer.py --corpus seed-corpus/train.txt --old-tokenizer bio-v22/baseline/snapshot/tokenizer.json --out tokenizer-candidate
python bio-v22/scripts/migrate_candidate.py --tokenizer tokenizer-candidate --source-manifest seed-corpus/source_manifest.json --notices seed-corpus/source_notices --out model-candidate
```

Candidate building consumes multi-GB checkpoint storage and RAM. Full training requires suitable accelerator compute. No weights are committed to GitHub.

## Release policy

The build workflow checks actual local generation and a separate native reload before staging to `candidate/v2.2`. That branch is not a new version, and is explicitly a research migration checkpoint. Main remains at the immutable baseline until the migration is trained, benchmarked, reviewed and separately promoted. Never use the original Qwen adapter publisher for Bio. Tokenizer training alone is not model pretraining. Do not treat new embeddings or initialized C2 state as previously learned. Do not expose HF_TOKEN.

See the exact workflow run logs and candidate release manifest for actual execution status. A failure must never be represented as completion.
