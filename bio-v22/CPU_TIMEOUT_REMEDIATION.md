# Scientific pilot: CPU timeout remediation

Run 47751375593 was cancelled at the 55-minute limit. It completed three of 32 steps (384 target tokens); step times were about 660 seconds. Baseline held-out loss 10.686511175973076; PubMedQA 3/12, GPQA Diamond 3/12, GSM8K 0/12 (12 invalid). No trained checkpoint was saved or promoted. Logs: https://github.com/roime81/trimorious-model/actions/runs/47751375593/job/146404737882

The next run retains the 32 steps, 128 target tokens per step and 12 examples per benchmark, switching CPU computation and optimized parameters to FP32 to avoid suspected BF16 CPU fallback. BF16 remains the publication weight format. GPU mode retains BF16 and FP32 optimizer masters. The cause of slow arithmetic is a hypothesis, not a proven hardware diagnosis. The workflow records baseline and per-step metrics independently of final export and fails early if projected runtime exceeds its 43-minute compute budget. Publication requirements remain unchanged. Partial metrics are not a resumable checkpoint.

For a CUDA-capable environment with BF16 support, use the same reviewed branch and run:
```bash
python bio-v22/scripts/prepare_seed_corpus.py --out seed-corpus
python bio-v22/scripts/scientific_pilot.py --corpus seed-corpus --out bio-pilot --steps 32 --seq 128 --samples 12 --device cuda --progress-dir bio-progress
```
Use the pinned Python dependencies and a CUDA PyTorch build. Validate the exported checkpoint independently and review the manifests before any publication. Do not expose HF_TOKEN.
