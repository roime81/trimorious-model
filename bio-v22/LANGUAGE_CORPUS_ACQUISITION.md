# Trimorious Language Corpus v1
Destination: roime81/trimorious-language-corpus-v1 (not yet created).
Candidate sources: Common Pile Project Gutenberg, OER Commons, arXiv and peS2o. Verify repository IDs, immutable revisions, schema and original rights before approving any source.
 
## Source registry
Provide a JSON array with repo, revision (40 hex), approved (true only after review), review_reference, split, optional config, fields (text, license, document_id, attribution, language mapped to actual row paths), and optional license_map. Never infer a document license from the dataset card alone. Do not fabricate missing metadata. Public domain must be reviewed for intended jurisdictions. Record attribution and source terms.
 
## Execution
Install datasets and the existing pinned requirements in an isolated environment. Run:
 
    python bio-v22/scripts/acquire_language_corpus.py --sources reviewed_sources.json --out raw.jsonl --limit 100
    python bio-v22/scripts/prepare_language_corpus.py --input raw.jsonl --blocked-prompts benchmark_prompts.json --out corpus
 
A failed acquisition can leave partial raw output: do not consume it. Require successful exit, review manifests, validate document splits and screen benchmark overlap before training. The benchmark prompt list must include the full evaluation exclusions, not merely development prompts.
 
## Publication gate
Require verified source rights, attribution, source hashes, exact and near-duplicate review, independent holdout, tokenizer-measured category budgets, privacy review and explicit successful acquisition. Publish only cleared records; keep independent final holdout private. No automatic upload in this implementation. The intended nine-million additional training target mix is 60% English, 25% science, 10% instruction, 5% mathematics; raw document counts do not establish training target counts.
