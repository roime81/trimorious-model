# Full test-set evaluation — TRIMORIOUS BIO v2.2

Replaces sample-only reporting with complete coverage of PubMedQA official test IDs (500), GPQA Diamond (198 source rows), GSM8K test (1,319), conditional on actual source count verification. All three immutable model revisions are evaluated, including the exact before/after behind the 12-item pilot and the current main revision. 2,017 source items per model; 6,051 total model-item evaluations. Eight shards per model, 24 parallel-matrix jobs (maximum eight concurrent). CPU FP32 computation, no training. Eight-token greedy numeric answer protocol retained; these are full-set results under the documented protocol, not standardized leaderboard results.

All rows are accounted for. Malformed GPQA source rows are marked unscorable and counted as not correct in the conservative full denominator; valid-only score also reported. Invalid answers and over-context inputs are counted incorrect. No raw question text in public reports. Dataset hashes, item IDs and prediction records are retained. Aggregate gate rejects missing, duplicate or mismatched shards. Publication uses exact parent commit check; updates only model card, evaluation_full.json and manifest. Existing sample results and weights are preserved. If main has changed, publication stops rather than mislabel a checkpoint.

Workflow: .github/workflows/bio-v22-full-benchmark.yml
