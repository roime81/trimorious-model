# Changelog — version 2.2 only

- Preserved audited baseline and checkpoint tensor inventory.
- Added actual 32K tokenizer training and source manifests.
- Added integrated GQA, RMSNorm, Top-2 C2/SwiGLU architecture and tests.
- Added deterministic migration, checkpoint provenance and explicit initialization reporting.
- Added isolated staged publication and main-promotion gates.
- Fixed decoder-only tokenizer/generation interoperability after the first full-checkpoint generation test exposed token_type_ids.
- No post-migration scientific pretraining or benchmark performance claimed.
