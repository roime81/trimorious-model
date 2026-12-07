# TRIMORIOUS BIO v2.2 — engineering workspace

The release remains **v2.2**. The original Qwen adapter and its publishing workflow are independent and must not be changed. The custom model distribution target is exclusively `roime81/trimorious-22-bio-TRIMORIOUS_BIO_v2.2`.

## Status

This workspace implements an audit/import tool, tokenizer remediation tooling, architecture reference primitives and a guarded release path. It is not a trained checkpoint. The current Hub contents could not be retrieved from the architect's session; the audit must run against a pinned revision. Historical reports of 342 vs 32768 tokens, MHA vs GQA, Top-1 vs Top-2 and 0% scores are hypotheses to recheck, not fresh findings.

## Reproduce

Python 3.11, install requirements.txt in a dedicated environment. From repository root:
```sh
python bio-v22/scripts/audit.py --out bio-audit --weights
python bio-v22/scripts/train_tokenizer.py --corpus /path/to/licensed/train.txt --out new-tokenizer
PYTHONPATH=bio-v22 python -m unittest discover -s bio-v22/tests -v
```

The audit resolves the Hub revision to a SHA, downloads a pinned source snapshot and inventories config, tokenizer, code and optional weights. Review the source snapshot before importing code or executing it. The audit output is not committed automatically; use the workflow artifact to review and import source files into this directory. Do not commit model weights or secrets.

Tokenizer training produces a new tokenizer, not a compatible checkpoint. Use the old vocabulary mapping only if verified; changing token IDs requires explicit migration or retraining. A 32K target does not guarantee 32K actual tokens. The trainer fails if the corpus is too small. Preserve the original checkpoint and source until migration is validated.

The reference attention and expert primitives are executable design candidates, not a replacement for the existing model class. Integrate them only after source review and record all changed tensors. Retain the existing C2 mechanism until its behavior is reproduced. Recompute total/active parameters. Initial validated context stays at the verified baseline. No vocabulary override, silent shape mismatch or invented benchmark results.

## Release process (same version)

1. Audit main and record its exact SHA. Keep the immutable baseline SHA.
2. Review/import source, reconcile tokenizer and checkpoint, implement GQA and Top-2 in the actual model class. Train or migrate explicitly.
3. Export a complete checkpoint into a new folder (including native HF model/config classes, tokenizer, source, model card and provenance). Run fresh strict loading and real evaluations. Use the existing Bio repository's candidate/v2.2 branch for staging; never use the old adapter publisher.
4. Validate the exact candidate SHA in a clean environment, review its code, model card, reports and hashes. A research checkpoint may score poorly but results must be honest.
5. Run the separate manual promotion workflow against the reviewed candidate SHA and expected main SHA. It uses HF_TOKEN only in the non-executing upload job. It refuses stale main and unreviewed files; main remains untouched on validation failure. Keep the old SHA for recovery.

GPU training and candidate creation require Colab or equivalent compute. The current architecture, token counts, learning and benchmark scores remain unverified until evidence is produced.
