# A3 ledger (long context, QSA indexer)

IDs C001.. ; one hypothesis each (AGENTS.md rule 8).

| ID | Hypothesis | Test | Result | Decision |
|---|---|---|---|---|
| C001 | wm-ref's QSA indexer (HF `Qwen4MoeTextQSAIndexer` + `select_compression_indices`, f64 dots) reproduces HF on the BF16 checkpoint past 2K | `bench/ref/hf_qsa_ref.py` (HF, f32 activations) vs `strata-wm ref-forward` on the BF16 GGUF, `bench/ctx/r0-math-3000.tokens`: taps, logits from 1800, selection sets | running | |
