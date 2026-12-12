# Q6R: Pascal operand delivery (shared-memory bottleneck research), 2026-12-12

Research branch `q6r-smem`, starting from main `e06c1c6`.
- Goal: raise DP4A utilisation of the routed-expert and dense prefill GEMMs on the P5000 (sm_61).
- Constraints:
  - no tensor cores, `cp.async` or newer-architecture features;
  - clocks and power untouched;
  - resident trunk experts, 96K–128K operation and the 256K ceiling unchanged;
  - every change bitwise equal to production.
- Experiment rows are Q6R-1 to Q6R-6 and Q6R-R in `EXPERIMENTS.md`. The hardware model is in `HARDWARE.md`, "P5000 operand delivery".

## Result

| | Before (main e06c1c6) | After | Notes |
|---|---|---|---|
| Expert gate_up, 1024 rows | 5.28 ms (18% of DP4A peak) | **3.53 ms (27%)** | Q6R-2 + Q6R-3 |
| Expert down, 1024 rows | 3.65 ms (13%) | **2.34 ms (21%)** | Q6R-2 + Q6R-4 |
| Routed experts total incl. quantisation and combine, 1024 rows | 10.09 ms | **6.36 ms** | −37% |
| Expert gate_up / down, 256 rows | 1.59 / 1.11 ms | 0.99 / 0.67 ms | −38% / −40% |
| Dense GEMM, largest shape (4096 × 2048, t = 1024) | 1.565 ms (11.0 TOPS) | 1.403 ms (12.3 TOPS) | Q6R-5; other shapes −2 to −5% |
| Prefill 64K, greedy | 1003.0 t/s | **1144.1 t/s (+14.1%)** | medians of chained ABBAs (8 + 8, 8 + 8, 6 + 6 runs); ids identical in all |
| Prefill 128K, greedy | 957.7 t/s | **1,079 t/s (+12.7%)** | final sweep, 2 reps (`bench/runs/q6r-final-7fd1479`); 96K 1,110, 252K 967 |

Every kernel change is bitwise. Evidence:
- the research harness compares each candidate with production on real layer-20 weights and routing, and with the engine's own dump (`check act/y vs dump: 0 differing`);
- full-model greedy and MTP ids are identical in every ABBA run;
- production-config logits (`ref-forward --score-tail 256` after a chunked prefill, 8K and 32K fixtures, 254 MB each) are byte-identical between main e06c1c6 and the Q6R binary.

## Profile: 64K prefill (nsys, card 0)

| Kernel family | Before (main, 2026-12-11) | After (Q6R) | Change |
|---|---|---|---|
| Routed experts (incl. routing, combine) | 24,488 ms (38.8%) | 16,706 ms (30.6%) | −31.8% |
| Dense GEMM (`mmq_*`, `sgemm`, bf16) | 17,687 ms (28.0%) | 17,048 ms (31.2%) | −3.6% |
| Attention + QSA | 9,719 ms (15.4%) | 9,676 ms (17.7%) | −0.4% |
| GDN | 5,132 ms (8.1%) | 5,148 ms (9.4%) | +0.3% |
| Hyper-connection rows | 3,982 ms (6.3%) | 3,977 ms (7.3%) | −0.1% |
| Activation quantisation and other | 2,058 ms (3.3%) | 2,050 ms (3.8%) | −0.4% |
| **Kernel time / span** | 63,065 / 67,509 ms (93.4% busy) | 54,605 / 57,931 ms (94.3% busy) | −13.4% / −14.2% |

- The other families are within ±0.5%, so the speed-up comes only from the two GEMM families.
- Experts and dense GEMM are now even, at 31% each.
- Within dense, `mmq_r8_k` (plain projections) takes 14.2% and the SwiGLU GEMM (`mmq_q8p_k`, unchanged) 13.0%.

## By spec section

1. **Microbenchmarks** (`bench/kern/hwpeak2.cu`).
   - Measured: LDS.32/64/128 by address pattern, latencies, SHFL, LDG from L1/L2/DRAM, DP4A chains × warps, and mixed load:DP4A streams.
   - Key numbers: LDS.128 costs 4.8 SM cycles conflict-free and 2.4 as a broadcast. A 2-row broadcast is also 2.4. LDS.128:DP4A at 1:8 caps at 44.5% of peak, 1:16 at 79%.
2. **Expert bank mapping: confirmed.**
   - The activation pattern `{0, 4, 32, 36}` words is a 2-way bank conflict (11.0 cycles per LDS.128).
   - The transposed tile (`sw = ((w & 24) << 1) | ((w & 32) >> 2) | (w & 7)`, consumer `16r + 8h + l0/4`) is bitwise and gives gate_up −29%, down −22%.
   - Full model: +9.7% prefill at 64K (8 runs per arm), +8.9% at 128K.
   - This also corrects the earlier Q6F-A2 diagnosis ("latency-bound").
3. **Warp register caches through SHFL: not built.** SHFL moves 0.93 warp-instr/clk × 4 bytes. That is the same per-SM bandwidth as LDS.32 and LDS.128. Fed into DP4A it is slower than LDS.32 at every ratio, from 1:4 to 1:32.
4. **Live registers.**
   - Four rows per thread spill under the 128-register cap at 2 CTAs/SM (Q6F-A2).
   - Tile size: 8-pair tiles fit the register prefetch; 16 spills; 12 is +7%.
   - CTA size: 256 threads is best. 128 threads are +9% (activations staged twice as often per row); 512 threads are +9% (no overlap between CTAs at the barriers).
   - No production kernel spills: 123–128 registers.
5. **Heterogeneous dispatch.**
   - Traces from six prompts (prose, JSON, long document, source 8K/32K/128K; 9,840 routed-expert calls, `WM_DUMP_MOE_IDS`, `bench/kern/routes.py`).
   - Experts with < 16 pairs per 1024-row call carry 7% of the arithmetic; experts with ≥ 64 pairs carry 66%.
   - Routing load does not depend on context length.
   - So no per-bucket kernels. The tile size by chunk size is the only dispatch: 8-pair tiles for gate_up; down chunks 16 pairs at ≥ 384 rows, else 8.
6. **Bypassing shared memory with `__ldg` for small batches: not built.** LDG.128 from L1 issues at 0.084/clk against 0.21 for LDS.128. The small-batch share is 7% of the arithmetic.
7. **Dense GEMM.**
   - Kept: 8 weight rows per thread streamed through the activations held in registers, bitwise: 0.90–0.98×.
   - The shared-memory model promised ~1.35×, but the loop is issue-limited. It runs at ~60% of its issue bound, and 25% of its instructions are overhead.
   - The bitwise per-32-block scale costs 4 ALU ops per 8 DP4A, so no bitwise kernel can exceed 67% of DP4A peak.
   - Rejected: a 128-row tile of the 4 × 4 kernel (spills at 2 CTAs/SM); token-tiles-first grid order (0.98–1.01×, not DRAM-bound); the 8-row SwiGLU (production SwiGLU already shares each activation load across 8 row streams).
   - x2 (two activation planes, the quality opt-in): the 8-row structure halves its activation loads per DP4A as well. It is still not wired into the chunked prefill (Q6F-B3).
8. **Measurements.**
   - Registers and spills: `-Xptxas -v` in the bench build lines. Instruction mixes: `cuobjdump -sass` loop counts (EXPERIMENTS Q6R-5).
   - Kernel times: `moe_bench`, `mmq_bench`. Full model: ABBA `sweep.sh` runs under `bench/runs/q6r-*`.
   - VRAM: the only new allocation is the super-tile list (`t + 256` int2, ~10 KB).
9. **Targets.**
   - Experts reached 27% (gate_up) and 21% (down) of DP4A peak, from 18% and 13%. The 30–40% target is not reached under the bitwise constraint.
     - The conflict-free kernel still feeds 8 DP4A per LDS.128 (44.5% cap). The next step is splitting the K range of a row across threads.
     - That changes the float summation order, so it needs a new KL qualification rather than a bitwise check.
   - Dense reached ~35% of peak. The 45–60% target needs non-bitwise scaling or a different accumulation, for the same reason.
   - Verify windows use the grouped decode kernels (unchanged). The MTP drafter's prompt pass uses the new expert kernels. MTP ids at 128K are identical in every arm and equal to greedy.

## Switches

- `WM_MOE_R=0` restores the tiled expert kernels. The Q6R-2 transposed tile has no switch.
- `WM_MMQ_R8=0` restores the 4 × 4 dense tile.
- Both are read once at load.
