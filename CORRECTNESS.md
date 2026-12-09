# CORRECTNESS

The default mode must never lower quality. There are three modes:
- `reference`: scalar or upstream kernels, used as the oracle;
- `validated`: optimised, passes every check below;
- `lossy`: opt-in, with its own extra checks. Never the default.

## Oracle

- The reference engine is built by `tools/upstream.sh build` at the pin in `UPSTREAM.lock`.
- M2 adds a dump hook (a patch) that writes tensors at fixed points (layer inputs, router logits, top-k ids, expert outputs, final logits) for a fixed token sequence.
- Inputs are deterministic: fixed prompts (in `bench/prompts/`, to be created), greedy sampling, fixed seeds.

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

## Running

To be written in M2, as `strata-wm check <level>`.
