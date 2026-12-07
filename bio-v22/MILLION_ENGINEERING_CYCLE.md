# One million measured targets — TRIMORIOUS v2.2

Training parent: research candidate f3d68be5c4323411fb98352187efd538960f03f2 (139,800 measured targets). Production main remains 8e5926ad091e7310a51a48ba859692b5965cbd03. Add exactly 860,200 *supervised target positions* (science next-token and instruction-answer targets combined), not one million new tokens or one million unique corpus tokens. Preserve original Qwen and same v2.2 architecture. Partial parameter continuation, not full-scale pretraining.

Four sequential CPU segments reconstruct identical pinned data and restore selected FP32 weights, optimizer, scaler, RNG, baseline and exact progress. Fingerprint binds data/order/code. Checkpoint every 32 steps and at each segment boundary. Seven-day state artifact retention; 30-day progress evidence. A failed segment's artifact can be used to resume the same plan; no automatic reuse of an untrusted external checkpoint. Each segment has finite budget. CUDA/FP16 supported in code but not executed without GPU access.

Advanced curriculum: original exact-rule tasks across arithmetic, simultaneous equations, derivatives, definite integrals, matrices, modular arithmetic, probability, variance, physical units, circuits, motion, dilution, uncertainty and research methodology. 4,096 train / 512 validation generated candidates. Selected numeric/instruction examples, 50% worked solutions among numeric; answer-only SFT masks prompt/padding. Actual answer target count computed before allocating science budget; disjoint document windows from reconstructed expanded corpus, prior train and validation docs excluded. No test answers used in training. Exact 13-word overlap screening for three legacy benchmarks; inherited/near-duplicate contamination not ruled out.

Conservative retention experiment: freeze expert, attention, router and C2 trails; train embeddings, LM head and norms. No claim that this guarantees GPQA retention. Internal held-out science, math and instruction loss plus numerical validity/correctness gates; unchanged full PubMedQA, GPQA, GSM8K evaluation gate against public main. Candidate stage only after strict native reload. Full report and candidate evidence published in existing model repository if internal gate passes; main promotion only if full gate passes.

## Pending workstreams
WP01 advanced curriculum: implemented; execution linked to million run.
WP02 exact 1M: four segments, then eight evaluation shards and guarded publication.
WP03 scientific instruction SFT: initial exact-rule research methodology tasks.
WP04 expanded corpus: 400 full texts per pinned paper source plus screened scientific documentation. D01–D18 is a catalogue goal, not evidence all domains are populated.
WP05 isolated KV cache: separate parity/latency experiment; no published code change.
WP06 resume: CPU cross-segment reload exercised by workflow; GPU execution requires actual GPU.
WP07 extended C2 controls: separate experiment, no superiority claim.
WP08 extended evaluation and Galactica: separate baseline experiment; complete test coverage requires explicit measured reports. No commercial use of noncommercial Galactica weights.
