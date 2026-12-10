# A3 ledger (long context, QSA indexer)

IDs C001.. ; one hypothesis each (AGENTS.md rule 8).

| ID | Hypothesis | Test | Result | Decision |
|---|---|---|---|---|
| C001 | wm-ref's QSA indexer (HF `Qwen4MoeTextQSAIndexer` + `select_compression_indices`, f64 dots) reproduces HF on the BF16 checkpoint past 2K | `bench/ref/hf_qsa_ref.py` (HF, f32 activations) vs `strata-wm ref-forward` on the BF16 GGUF, `bench/ctx/r0-math-3000.tokens`: taps, logits from 1800, selection sets | HF vs wm-ref, 3000 tokens, logits from 1800: KL mean 1.3e-9 (max 1.4e-6), top-1 100%; past 2051: 1.6e-9. Selections: 9,487 / 9,490 (position, layer) rows identical, mean overlap 1.00000 (3 near-ties) | **pass**: wm-ref is the long-context reference |
| C002 | The engine runs past 2K: capacity (`WM_MAX_CTX`, serve `--max-context`), QSA in decode, verify windows and chunked prefill; the drafter stops at 2048 (no drafts past it) | 3,000-token prompt at capacity 4096, greedy, chunk vs window; prefix probes vs teacher-forced decode | runs; chunk 375 t/s, window 198 t/s; window probes bitwise equal to decode at 2048..3000; chunk vs decode KL 5.6e-3 mean (two int8 paths); vs exact Q6 at 202: chunk 1.22e-3, window 1.17e-3 | KL vs wm-ref past 2K pending (CPU run) |
