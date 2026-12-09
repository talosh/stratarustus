# BENCHMARKS

Each row names its run and its config. "Baseline" means the **compatibility-patched upstream baseline** (docs/UPSTREAM.md).

## Baseline B0 — pre-project sweep, 2026-12-09

- **Source:** `/home/agent/strata-sweep/QWEN4-REPORT-20261209.md`; arms in `/home/agent/strata-sweep/arms/q4-*-20261209/` (outside this repo, read-only).
- **Engine:** upstream v0.2.29 (q4_lite engine 0.1.77), built with `ISA_FLOOR=none`, sm_61, CUDA 12.9 (same flags as `tools/upstream.sh build`, but a different build directory).
- **2x config:**
  - layer split over GPU 0+1;
  - `--kv int8 --max-context 262144 --kv-resident 32768 --prefill 4096 --expert-cache auto --vram-reserve-mib 512`;
  - `--pipeline-windows 2`;
  - MTP drafter `--spec 3` with the English draft vocab.
- **Harness:** 7 fixed prompts through the OpenAI API, greedy, one pass per arm. It is not interleaved, so treat differences under ~5% as noise.
- **Cell format:** prompt t/s / output t/s.

| Config | short | code | doc4k | code16k | doc32k | conv1 | conv_n | avg out |
|---|---|---|---|---|---|---|---|---|
| Q6 2x | 94 / 65.2 | 110 / 70.9 | 587 / 71.2 | 858 / 60.0 | 962 / 68.8 | 801 / 60.5 | 116 / 62.5 | **65.6** |
| Q8 2x ¹ | 58 / 55.2 | 97 / 60.5 | 539 / 64.2 | 812 / 62.5 | 927 / 61.5 | 756 / 69.0 | 92 / 60.2 | **61.9** |
| Q5 2x | 91 / 68.2 | 119 / 76.3 | 606 / 83.2 | 879 / 61.1 | 976 / 69.4 | 821 / 68.8 | 124 / 61.8 | **69.8** |
| Q4 2x | 96 / 80.1 | 136 / 82.1 | 616 / 87.0 | 886 / 65.0 | 982 / 73.7 | 831 / 81.3 | 131 / 77.2 | **78.0** |
| Q4 2x, no MTP | 80 / 46.7 | 144 / 48.3 | 646 / 48.3 | 944 / 45.6 | 1050 / 48.7 | 884 / 49.2 | 90 / 47.1 | **47.7** |
| Q4 2x, no pipeline windows | 77 / 73.4 | 143 / 77.8 | 617 / 69.5 | 885 / 61.7 | 977 / 69.6 | 827 / 68.5 | 93 / 66.4 | **69.6** |
| Q4 1x (GPU 1) | 52 / 43.4 | 81 / 47.1 | 522 / 42.8 | 620 / 49.9 | 568 / 50.8 | 587 / 47.3 | 62 / 55.9 | **48.2** |
| Ultra 1x (`.strata` host, GPU 1, `--spec 2`, PLE-Q8_0) | ~6 prompt, ~1.9 output (stopped by hand, partial) | | | | | | | **~1.9** |

¹ Q8 ran with `--ple-gguf …UD-Q6_K_XL-00002-of-00002.gguf`, because the Q8 shard 2 is not downloaded. It is not yet checked whether the PLE tensors are the same in both shards (M0.4). Until then, the Q8 row is not a clean Q8 baseline.

- **Prompt reading (prefill):** about 930–980 t/s at 32K for Q4–Q8 on 2 cards.
- **For scale:** the previous model, Qwen3.8-Flash-Next q6-2x, ran at 9.9 t/s.

## Planned (M0.5)

- Section-20 suite on Q6, Q8 and Ultra:
  - cold prefill at 512 / 2K / 8K / 32K / 64K / 128K / 256K;
  - decode of 128 / 512 / 2048 tokens at several context lengths;
  - TTFT, p50/p99 inter-token latency;
  - peak RAM/VRAM; GPU clocks, temperature and power.
- Each measured 3 or more times, interleaved, with raw data in `bench/runs/<run-id>/`.
