# v2.2 scientific intelligence engineering cycle

Baseline: 8e5926ad091e7310a51a48ba859692b5965cbd03 (weights 6dfa6bfacb25a2009b70a7600205a98adf8d5c10). 36,864 measured post-migration targets. PubMedQA 169/500, GPQA 58/198, GSM8K 0/1,319; 1,302 invalid.

## Workstream A: bounded mixed continuation + math SFT
- 4,096 candidate train examples and 256 held-out examples, 12 original arithmetic/algebra/probability template families, exact solutions. Deterministic hashes and exact benchmark-prompt overlap screening. No public test answers used in training.
- Reconstruct only matching document hashes/revisions from prior reviewed scientific corpus; exclude the previous pilot's train and validation documents. 384 unique scientific training windows, 256 targets each = 98,304 scientific targets; 192 math SFT updates of four examples, 768 examples, actual answer-supervised tokens counted. 75% direct numeric and 25% worked responses. Prompt and padding masked. Interleave deterministically. Preserve architecture and tokenizer; train embeddings, head, normalisation and router (not the full backbone).
- Internal gate: no held-out science-loss regression, lower math-answer loss, no loss of exact/valid answer count, finite metrics. Stage only after strict reload.
- Full matched evaluation on 500 PubMedQA, 198 GPQA and 1,319 GSM8K items, eight shards. Require PubMedQA >=169, GPQA >=58, GSM8K >0, fewer invalid numeric generations before promotion. Candidate branch evidence retained even if full gate fails. Main parent CAS checked. Prior full report stays historical. No benchmark tuning on individual test errors.
- No paid compute; bounded CPU experiment; GPU and resume options are implemented, not yet tested. Run in Colab from a pinned repository checkout with CUDA-enabled PyTorch and the same dependencies. Use a persistent trusted checkpoint path. T4 does not support BF16 arithmetic; FP32 with optional FP16 autocast, finite gradients enforced. Memory and throughput must be measured.

## Subsequent work (not completed by A)
B: scale science training to 1M then 10M targets with resumable GPU training and measured throughput, broader licensed D01–D18 corpus, provenance review; include verified mathematical derivations, scientific instruction and symbolic proof data. No corpus capacity mistaken for processed training tokens.
C: implement KV cache on isolated branch, verify cached/uncached logits, generated IDs, left padding, RoPE, context boundaries, memory and latency; do not change existing checkpoint format until equivalence passes.
D: extended full-scale B/C1/C2 controls, routing concentration and entropy, matched seeds/compute. Small proxy results do not prove superiority.
E: MATH-500, SciBench, MMLU-Pro, coding and Galactica 1.3B matched evaluation; separate strict answer-only from longer reasoning protocol. Verify data licences/splits and comparable prompts; no leaderboard claim without identical protocol.
