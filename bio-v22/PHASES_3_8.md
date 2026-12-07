# TRIMORIOUS BIO v2.2 — Phases 3–8 execution

Same version and repository. Parent main: 9c2878807ce493d3363965c11e9913180fc18671. Prior pilot: 4,096 targets. Candidate parent: c4c8ec15210bdfa7614c3807e18a011f4930aced.

- Phase 3: strict pinned source/checkpoint verification; actual 16Q/4KV projections, Top-2, RMSNorm, frozen inference trails and 2,048-token forward test. Long-context reasoning is separate.
- Phase 4: nine matched small proxy experiments, three seeds and B/C1/C2 variants, 64 optimizer updates per run. Not a full-scale ablation.
- Phase 5: audit four legacy HF datasets without assuming permission or using unverified synthetic content. Ingest up to 200 full-text papers from each Common Pile arXiv and peS2o source with per-document allowlisted licences and attribution. Scientific software seed retained after filtering. D01 and D12 are the initial new corpus categories; D02–D18 remain expansion objectives.
- Phase 6: record SHA, source, licence, token counts and deterministic document split; normalized exact deduplication and 13-word overlap screening against available PubMedQA/GPQA/GSM8K questions. Prior pilot train and validation documents excluded. This is not proof of absence of contamination. No raw text published.
- Phase 7: bounded partial-parameter continuation pilot, 128 x 256 = 32,768 new target tokens; 24 questions per benchmark; held-out loss, router telemetry and exact training counts. CPU FP32 computation, BF16 export. GPU option and optional local optimizer/parameter resume file (trusted file only); resume requires identical source/data/config. Larger training, SFT, and full-parameter pretraining need additional compute and cleared data.
- Phase 8: fresh paired samples excluding previous benchmark IDs; report all scores and invalid generations. Gate requires held-out loss improvement and no per-benchmark regression. Full benchmark suite and comparable Galactica run are separate work; no claim of competitive intelligence.

GitHub Actions uses existing HF_TOKEN only at publication. Main and candidate commits checked before updates. Verified candidate may be staged even if learning gate fails; main unchanged unless gates pass. Prior main preserved by immutable SHA. Model card and research reports update on the published candidate. Existing Qwen artifacts unchanged.

Workflow: .github/workflows/bio-v22-phases-3-8.yml
