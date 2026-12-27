# CORRECTNESS

The default mode must never lower quality. There are three modes:
- `reference`: scalar or upstream kernels, used as the oracle;
- `validated`: optimised, passes every check below;
- `lossy`: opt-in, with its own extra checks. Never the default. One exception, by the owner's decision of 2026-12-25: NemoChonk's main matrices in 8 bits (NM29).

## Reference (amended 2026-12-10, owner decision)

- **The L3 reference is exact math, not upstream.** `wm-ref` (CPU, file-native weights dequantised row by row, f32
  activations, f64 dot products, FP32 KV) is the model's arithmetic without engine trade-offs. Upstream's own
  deterministic mode is itself an approximation: on `l2-code1` it is KL 7.7e-3 from wm-ref (top-1 97.9%), and its own
  INT8 vs FP16 KV runs differ by KL 1.2e-2. So upstream and our engine are both **measured against wm-ref**, side by
  side, on the same tokens; upstream stays the independent check of our reading of the model (argmax, L1/L2 drift).
- **Tool:** `bench/oracle/kl.py <ref> <dir>...` (FP64 log-softmax, last record per position, non-finite rows rejected,
  top-5 overlap = |intersection| / 5). `WM_REF_QACT=<classes|all>` makes wm-ref emulate the engines' int8 activation
  rounding per op class, to attribute a gap.
- **Measured (E088, l2-code1, 202 positions, KL vs wm-ref):** int8 DP4A activations 4.6e-3 (our engine 5.2e-3,
  upstream 7.7e-3 on 48 positions); BF16 activations 1.2e-3; FP16-mantissa activations 0.74e-3. Small activation
  rounding anywhere amplifies through the 40 layers, so L3 = 1e-4 needs f32 activations; the thresholds are to be
  recalibrated on a longer, wider test set (and against R0, the BF16 checkpoint, once available).
- **Thresholds** below are provisional against wm-ref: a lossy-by-design default (as int8 DP4A activations are in
  both engines) must be stated with its measured cost, and the opt-in exact paths are measured with the same tool.

## Oracle

- The reference engine is built by `tools/upstream.sh build` at the pin in `UPSTREAM.lock`.
- **Dump points (no patch needed).** `bench/oracle/dump.sh` runs the reference engine in generate mode, on one GPU, greedy, deterministic settings, on token ids from upstream's tokenizer (`bench/oracle/tok_ids.py`). It uses upstream's own verifier dumps:
  - `STRATA_TAP_FILE` + `STRATA_TAP_LAYERS=0..38`: each tapped layer's output (n_embd f32) for every verified row;
  - `STRATA_LOGITS_DUMP`: every verify window's logits;
  - `--dump-routing`: routed expert ids and weights per layer.
  - Generate mode's own `--dump-layers` / `--dump-logits` write nothing on the native Q6/Q8 path: it needs `--spec` and the token graph, and those dumps disable the graph.
- **Gaps.** Taps cover decoded positions, not the prompt rows. Layer 39 (the last) can't be tapped; the final logits cover it. Router logits, expert outputs and recurrent state need a patch later (L1/L2).
- **Compare.** `strata-wm oracle-compare <dumpA> <dumpB>` matches rows by position (the last record wins, since rolled-back windows are re-verified). Per tapped layer it reports bit-identity, max |a−b|, relative L2 and cosine (worst over positions); per logits row, argmax and the same diffs. It ends with a verdict.
- **Measured spread (E014, Q6, 16 decoded tokens):**
  - deterministic vs deterministic, same GPU: bit-identical;
  - GPU 1 vs GPU 0: bit-identical;
  - deterministic vs default fast settings: same tokens, but hidden-state drift grows to relative L2 0.06 at layer 10 and 0.25–0.29 from layer 20 on (cosine ≥ 0.957).
  - The drift comes entirely from `STRATA_PREFILL_CPU_SHARE` (prompt experts computed on the CPU with different numerics). The other two settings change nothing on this prompt. With the CPU share off, the GPU path is bit-reproducible.
- **What that means for the thresholds.** The reference engine's own fast mode is far outside the provisional L1/L2 thresholds below, while still emitting the same tokens. So L1/L2 compare against the **deterministic** oracle only, and our engine's fast mode is judged at L3/L4.

## Deterministic mode (oracle runs)

- **Settings:** `bench/ref/run.py --deterministic` adds upstream's settings for byte-reproducible output:
  - env `STRATA_IQ_MT_MIN=1 STRATA_PREFILL_CPU_SHARE=0 STRATA_ROUTE_TAIL_SKIP=0`;
  - args `--prompt-cache 0 --adapt-swaps 0 --pcie-frac 0` (docs/OLDER_GPUS.md, P40 section).
- **Why:** without them, greedy replies can diverge between runs on CPUs without AVX-512. In m0-smoke, 2 of 4 replies differed between two equivalent builds.
- **Cost:** decode slows from about 72 to about 49 t/s on Q6 2x (m0-smoke-20261209). Use this mode only for accuracy, never for speed numbers.

## Levels and thresholds

The thresholds are provisional. M2 fixes them by measuring the oracle against itself across runs and against a second implementation (llama.cpp, if it supports Qwen4) to see the natural spread. Every material difference is documented here.

| Level | What | Provisional pass criterion |
|---|---|---|
| L0 kernel | quant decode, SIMD, CUDA vs scalar reference, incl. adversarial ranges (saturation in PMADDUBSW/DP4A) | exact for integer paths; fp32 max rel err ≤ 1e-5 vs scalar same-order |
| L1 tensor | per-op outputs vs oracle dump | cosine ≥ 0.9999, max abs err reported |
| L2 layer | layer outputs, router top-k ids, recurrent state | top-k id sets identical on ≥ 99.9% of token-layers; state cosine ≥ 0.9999 |
| L3 logits | final logits over a 2K-token fixed sequence | mean KL(oracle‖ours) ≤ 1e-4; top-1 agreement ≥ 99.5%; top-5 overlap ≥ 99% |
| L4 end-to-end | greedy generation, 512 tokens × prompt set | identical up to first divergence; divergence point and cause recorded |
| L5 speculative | MTP output == non-speculative greedy output; rollback tests for KV, recurrent state, positions | exact token equality |
| L6 context | prefix-cache reuse == cold run; needle retrieval at 32K / 128K / 256K | exact logits match for cache-hit vs cold (same kernels); retrieval pass |

### L6 scope notes (Q6F-I1, Q6F-J)

- **Checkpoint restore == cold** is exact: same ids, same draft acceptance (`bench/serve/ckpt_test.py`). It holds because a restored prefix was *prefilled*.
- **Decoded history is not prefill-equal.** Tokens the engine generated were computed by decode arithmetic (int8 activations for the dense projections, f32 for the routed experts; corrected in the RC2 audit, this said int8 for the experts), so their KV and recurrent state differ from prefilling the same ids (two-plane experts). A later turn that resumes after them is therefore compared with a *resume* run, not with a cold prefill of the whole conversation. This is by design; it is not a reuse bug.
- **Cancellation**: a STOP mid-prefill followed by the same prompt resumes exactly (tested at 15/50/90%). A STOP during decode followed by a replay is deterministic (`bench/serve/robust_test.py` S5).
- **Drafter after cancel**: the drafter's window start is computed from the intended prompt end. A cancel followed by a shorter or changed suffix can leave drafter rows unwritten. Their ring KV is zeroed at allocation (Q6F-J). This lowers acceptance only; the output stays exact (L5).

### Activation-precision modes (PP campaign, owner note 2026-12-14)

A mode that raises accuracy (`WM_ACT=x2f`, `x2`, `x3`, `f32`) is *expected* to differ from production. It is judged
against the reference and by task quality, never by identity with production. Only the default int8 path keeps the
bitwise gates (score-tail logits byte-equal to the production binary, `window-test` 60/60, determinism hash).

| Check | Tool | Pass |
|---|---|---|
| Kernel error | `crates/wm-cuda/tests/x2f.rs` (f64 product of dequantised weights and unrounded activations; adversarial blocks) | rel L2 < 3e-4 and >= 30x below int8; plane 1 bitwise = int8; finite |
| Opt-in prompt kernels (PS-1..5) | `crates/wm-cuda/tests/ps_{int8,x2f,x2,split}.rs`, one process per mode, through the production entry points | bitwise equal to the kernels they replace |
| Window == serial | `strata-wm window-test` in the mode | 60/60 bitwise, rollback 60/60 |
| Logit error | `bench/qual/kl_ctx.sh` + `kl_table.py` vs the exact mode (f32 activations, KV, QSA keys), 256 teacher-forced rows on src-2k / 8k / 32k / prose / json, then 64K / 96K / 128K | KL mean, p99, top-1 / top-5, PPL reported; must beat int8 on the pooled fixtures |
| Task quality | `bench/qual/tasks.py`: arith, JSON extraction, code with hidden tests, 8-needle retrieval at 32K / 96K, free-text agreement with the exact arm | no task below int8 beyond noise (paired McNemar vs int8); agreement with exact above int8's |
| MTP | greedy == MTP ids in the mode (L5) | exact |
| Loop odds (PP-19 / PP-20) | `bench/loop/run.sh` + `loop_odds.py`: a thinking loop the owner saw, replayed after a coding-agent prompt (1K / 8K / 32K, production's template and tokenizer, `bench/loop/fixtures`), teacher-forced in production's phases; at every sentence end the chance of `</think>` under production's thinking sampler (T 1.0, top-k 20, top-p 0.95), and the chance of copying the loop's next token | exit log-odds within +-0.10 and copy log-prob within +-0.05 of the exact mode (bootstrap 95% CI over decision rows); `TILTS TOWARD LOOPING` otherwise |
| Sampled speculation | *planned*: sampled decode with drafts adopted (T >= 0.95, T036b) against `WM_SPEC_SAMPLE=0`, same seeds, many draws; today only `spec_sample_exact` on toy distributions | distributions of first divergence and turn length equal within noise |

## Running

- Oracle round trip: `bench/oracle/dump.sh <name> bench/configs/ref-q6-2x.json <gpu> <max-new> "<text>"`, then `strata-wm oracle-compare bench/oracle/out/<a> bench/oracle/out/<b>`. `NODET=1` dumps with default settings.
- Q6 prefill boundary probes use `strata-wm ref-forward <out> --gpus 0,1 --tp --tokens-file <ids> --prefill-prefixes 256,257,258,512,513,514 <trunk> <ple>`. Each prefix starts with fresh state. The command writes a LOGS row at the last input position, so `bench/oracle/kl.py` can compare the chunk path (`WM_Q8_PLANES=1`) with `WM_PREFILL=window` or a file-native scalar run on the same input IDs. Use the same activation mode for the two prefill paths. L3 still requires the complete 2K fixed sequence against the scalar reference.
- `strata-wm check <level>`: to be written when our engine produces its first dump.

## Pictures (V1)

- Text path: `bench/serve/vision_text_ab.py <old> <new> --vision` must print IDENTICAL (T, LP, RESUME and DONE lines, greedy + sampled + reuse).
- Pictures: `bench/serve/vision_test.py` all PASS; the same answers with `WM_VISION_MTP=0`; against upstream, the replay of captured GENI lines (docs/VISION.md) token-identical on the short factual checks.

## Embeddings (strata-embed)

- **Reference:** the CPU path of `crates/strata-embed` (file-native weights dequantised row by row, f32 activations,
  f64 LayerNorm statistics, exact erf GELU), on a fixed 13-input corpus (short queries, code, Unicode, 500-token chunks).
- **Check:** `strata-embed check --gpu N` (exits non-zero on failure): f32 and x2 GPU paths need 1 − cos <= 1e-4 on
  every input; every mode must rank a paraphrase above an unrelated sentence; packed batches are compared with single
  passes.
- **Measured (EM1, EM4):** f32 3.4e-13, x2 2.3e-9 (default), int8 1.6e-4 (opt-in), q4 weights 2.2e-2 (opt-in, lossy).
- **Open:** comparison with an independent oracle (llama.cpp's CPU service output or HF sentence-transformers); the
  tokenizer is checked by unit tests and known ids only.

## NemoChonk

- `bench/nemochonk/fullcheck.sh NAME`: CPU reference (`--check 30`), chunks against windows (`--agree`), repeated windows bit for bit, `serve_check.py`, Qwen4's tokens (shared code), `bg_check.py`, `giveup.sh`.
- **Given-up pieces (UR5K-40):** `bench/nemochonk/giveup.sh SERVER N` with N = 0 and 24 computing threads must end with CLEAN. It reads short additions right behind interrupted background pieces, which copy nothing ahead;
  long ones (`--agree`) hide experts that have not arrived.
