# Prefill (prompt reading) optimisation — Q6, 2× P5000

Campaign report for the Rust engine's chunked prefill (A4) on the Mac Pro host: 2× Quadro P5000 (sm_61, 16 GiB, no tensor
cores), PCIe 2.0, dual X5680 (no AVX). The model is Qwen4-35B-A3B UD-Q6_K_XL, split over both cards (H2 tensor parallel).
Every experiment, with its validation and its decision, is a row in `EXPERIMENTS.md` (A4-7 … A4-24).

## Status, 2026-12-11 08:30 UTC

Each engine row is the mean of two runs. Runs use `strata-wm generate`, a warm page cache, and prompt time as the engine reports it. Upstream rows are BENCHMARKS.md B2 (its best configuration, measured through its API, TTFT-derived) at the nearest prompt length.

| Prompt (tokens) | Default (int8 act., f32 KV), t/s | `WM_KV=f16` (opt-in), t/s | Upstream B2, t/s | Default vs upstream |
|---|---|---|---|---|
| 512 (MTP on) | 780 | 781 | 374 (517 tok) | 2.08× |
| 2,000 (MTP on) | 956 | 959 | 542 (2,014 tok) | 1.76× |
| 8,192 (MTP on) | 945 | 976 | 768 (8,806 tok) | 1.23× |
| 16,384 (MTP off) | 956 | 1,012 | — | — |
| 32,768 (MTP off) | 918 | 992 | 967 (33,472 tok) | 0.95× (f16: 1.03×) |
| 65,536 (MTP off) | out of memory | 950 | 978 (65,232 tok) | — (f16: 0.97×) |
| 128K and up | out of memory | out of memory | 919 (128K), 793 (252K) | — |

**Context limits.** By default, MTP fits to about 10K and the engine fits to about 40K. With `WM_KV=f16`, MTP fits to 32K (16K: 975 t/s with MTP; 32K: 715 t/s, because the chunk planner gets less VRAM) and the engine runs a 64K prompt at full speed. Capacity allocates up to about 116K, but prefill slows as the chunk planner loses VRAM: with capacity 100K a 64K prompt reads at 804 t/s, and with 116K at 383 t/s. 128K does not allocate. Upstream reaches 252K because it keeps KV off-card; this is the largest remaining gap.

**Accuracy.** Default accuracy is unchanged throughout; all bitwise steps were verified as bitwise equal. f16 KV adds KL 2.8e-3 in exact mode (see Accuracy below). Under the default int8 activations it measures 6.0e-3 against 8.0e-3 for f32 KV, both with 100% top-1: within int8 noise.

**Start of the campaign (A4-6, 2026-12-10):** 387 t/s at 2K with MTP and 451 t/s at 8K without MTP. The default path is now 2.5× faster at 2K and 2.1× at 8K.

### Where the time goes now (32K, `WM_KV=f16`, nsys, both cards; GPU busy ≈ 97% of wall)

| Kernel group | Share | Notes |
|---|---|---|
| Routed experts (grouped DP4A, two-plane activations) | 34% | gate/up 20%, down 14%; ~1.6 TMAC/s of useful MACs: Q6_K unpacking and the second plane |
| Dense Q8 projections (`mmq_q8p_k`) | 22% | 5.5 TMAC/s ≈ 31% of the DP4A peak; bound by shared-memory loads |
| Attention (QSA rows: score, PV, prep) | 11% | f32 KV: ~16% |
| GDN recurrence | 6% | latency-bound: 2 serial 128-FMA chains per token |
| Hyper-connection row kernels (inject, norm, comb, inj) | 7% | E112 removed one pass of h |
| f32 GEMM (the merged router) | 5% → ~2% | E113: 2.2× faster |
| QSA indexer (score, top-k, GEMM) | 6% | grows with context |
| Card-to-card exchange | hidden | E101 |

## What changed, in order

| Step | Change | Effect |
|---|---|---|
| E092 | DP4A grouped Q6_K experts (two int8 activation planes) | 2K 387 → 490 |
| E093 | many-row sparse attention, 64-row QSA batches | 8K 488 → 569 |
| E094 | GDN chunk kernels (S in registers across rows), bitwise | 2K 489 → 537 |
| E095 | many-row dense attention for rows ≤ 2048 | 2K 537 → 575 |
| E096 | drafter prompt pass batched per chunk | 2K MTP 581 → 626 |
| E097 | prefill scratch released after each prompt; chunk 512 | 2K MTP → 680 |
| E098 | dense GEMM: vector shared loads + K-tile prefetch (0.90 → 0.63 ms) | 680 → 704 |
| E100 | drafter experts through the grouped DP4A kernel (Q8_0 variant) | 703 → 754 |
| E101 | pipelined chunks: two row halves, exchange as side-stream DMA overlapping the other half; chunk 1024 | 754 → 876 (bitwise) |
| E102 | drafter experts requantised Q8_0 → Q6_K at load (drafts only) | card 0 −180 MiB: 8K with MTP fits |
| E103 | PLE n-gram rows prefetched and gathered in parallel threads | cold prompts 338 → 822 (bitwise) |
| E104 | chunk planned from free VRAM (up to 2048) | 32K 802 → 821 |
| E105/E106 | QSA indexer projections as one GEMM per chunk half | 32K 821 → 853 (bitwise) |
| E107 | two-plane expert activations combined in integers | 32K 854 → 871 |
| E109 | f16 KV cache, opt-in (`WM_KV=f16`; `v16` = V only) | 32K 871 → 937; 64K fits; MTP to 32K |
| E110 | SwiGLU DP4A GEMM at 2 blocks/SM (bitwise) | shared-expert GEMM −26%; +0.3% |
| E112 | inject fused into the GatedResidual norm pass, MoE and mixer phases (bitwise) | 32K 875.7 → 883 |
| E113 | router f32 GEMM re-tiled: 64×128 CTA, 4×8 per thread, register prefetch (bitwise) | 32K 883 → 917; 2K MTP 924 → 954 |

**Rejected** (A4-16, A4-25, A4-28, A4-29):
- float4 exchange kernels;
- expert-kernel register prefetch (the occupancy loss outweighs it);
- 128-row dense GEMM tile;
- 64×64 f32 GEMM tile (+0.2%);
- dense GEMM variants: 3 blocks/SM (spills), an 8×8 register tile (bitwise but one block/SM: 2.69 vs 2.35 ms), and a 128-row tile at 2 blocks/SM (2.47 ms);
- expert tiles of 32 pairs (uneven routing: slower, 9.7 → 13.0 ms);
- GDN recurrence operand prefetch. It is bound by its two 128-long FMA chains per step, and splitting the chains would end the bitwise match with decode.

## Findings worth keeping

- **Card 0 is the binding card.** It holds the MTP drafter. Per-card traces showed card 1 idle at exchanges while card 0 ran the drafter's prompt pass; E100 fixed that. For memory, E102 brought the drafter from 954 to 774 MiB.
- **PCIe peer access is unusable on this chipset** (HARDWARE.md). The exchange goes through pinned host memory at ~3–3.4 GB/s per direction. Hiding it behind compute (E101) was worth +16%. Faster copies (float4 kernels) were worth nothing.
- **The PLE n-gram table (21.8 GB, mmapped) dominates cold prompts.** New text hashes to rows never read before: 16 random 4 KiB pages per token, ~2 ms per token on one thread. Fixes:
  - prefetch the call's rows from 24 threads;
  - gather each chunk's rows from 12 threads;
  - optionally preload the whole table at server start (`WM_PLE_PRELOAD=1`).

  Decode on fresh text pays ~5% for the same reason unless the table is preloaded.
- **First run after a rebuild or on a new prompt can be 2× slower.** Benchmarks must use warm pages, or report cold and warm separately.
- **Accuracy past 2K** (3,000-token fixture, teacher-forced, vs exact Q6 wm-ref):

  | Activations | KL mean | top-1 |
  |---|---|---|
  | int8 (default) | 1.9e-2 | 94.6% |
  | x2 | 6.0e-3 | 96.9% |
  | f32 | 1.3e-4 | 99.8% |

  The f32 mode is the exact GPU reference: KL ~1e-11 on the dense range, and the QSA integration is exact. The int8 error past 2K is ~3.5× its dense-range error.

## Next

1. **Context beyond 64K (the largest gap to upstream).** This needs a host-memory KV tier. QSA reads at most 2,051 selected positions per row, so the cards only need the selected rows per chunk; the indexer's compressed keys (128 floats per 4 tokens) can stay on the card. Smaller steps first:
   - compressed keys in f16;
   - prefill scratch sized per chunk rather than per capacity.
2. **f16 KV as the long-context default?** It costs KL +2.8e-3 in exact mode, invisible under int8 activations: 6.0e-3 against 8.0e-3, top-1 100%. It is worth +8% at 32K (918 → 992, above upstream) and is the only way to reach 64K. This is an owner decision; it stays opt-in until then.
3. **Experts (34%).** The Q6_K unpack and the second activation plane dominate. Single-plane activations would be about −40% expert time but lossy (option only). An unpack shared across more rows per CTA needs registers the kernel doesn't have at 2 blocks/SM.
4. **Dense GEMM (22%, 31% of peak).** Shared-load bound. The register-tile variants tried tonight lose occupancy. Next: weights from registers with x-only shared tiles, or warp-specialised loading.
5. **GDN recurrence (6%).** Splitting each column's 128-long chains across 4 lanes would cut latency about 4× but changes summation order (no longer bitwise with decode). Option only, or with matching decode kernels.
6. **Drafter past 2K.** A ring KV, so MTP drafts at long context. Decode at long context is 69 t/s without drafts.
