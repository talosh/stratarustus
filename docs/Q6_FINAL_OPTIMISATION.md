# Q6 final optimisation campaign (Q6F) — two P5000s, UD-Q6_K_XL

This campaign starts from commit `364f0bc`. Each experiment has a Q6F row in `EXPERIMENTS.md`. Release gates are in
[Q6_PRODUCTION_QUALIFICATION.md](Q6_PRODUCTION_QUALIFICATION.md). This file holds the current state; Git keeps the history.

## Result: release candidate `q6-rc1` (main 7fd1479 + docs), 2026-12-12

Same fixtures and method as the baseline below; means of 2 reps (`bench/runs/q6r-final-7fd1479`).

| Context | Prefill t/s, baseline → final | Greedy decode t/s | MTP emitted t/s, baseline → final |
|---|---|---|---|
| 8K | 1,021 → **1,173** (+14.9%) | 69.7 → 69.7 | 112.9 → 114.7 |
| 32K | 1,033 → **1,186** (+14.8%) | 69.1 → 69.2 | 83.9 → 83.1 |
| 64K | 1,001 → **1,142** (+14.1%) | 68.3 → 68.2 | 94.0 → 95.1 |
| 96K | 981 → **1,110** (+13.2%) | 67.3 → 67.2 | 77.1 → 77.8 |
| 128K | 957 → **1,079** (+12.8%) | 66.3 → 66.2 | 68.7 → 71.3 |
| 252K | 869 → **967** (+11.3%) | 59.8 → 60.0 | 72.5 → 75.0 |

- At the 256K ceiling, 128K now decodes at 66.2 greedy / 72.0 MTP, against 58.3 / 62.1 before C10.
- The prefill gain is the Q6R kernels (bitwise; [Q6R_PASCAL_RESEARCH.md](Q6R_PASCAL_RESEARCH.md)). The decode and long-context gains are C10/C10b, D2 and Q6F-Q1/Q2.
- Quality is unchanged from the baseline:
  - no accepted change alters arithmetic;
  - KL vs exact mode is in the qualification report;
  - MTP and greedy ids are identical at every size.
- Every release gate passes on the final build ([Q6_PRODUCTION_QUALIFICATION.md](Q6_PRODUCTION_QUALIFICATION.md)).

## Precision configuration (unchanged in this campaign)

| Part | Production arithmetic | Exact mode |
|---|---|---|
| Trunk weights | Q6_K (file), Q8_0 planes for dense (file Q8_0) | same |
| Dense projections, prefill and decode | int8 activations, DP4A, f32 accumulation | `WM_ACT=f32` (window path) |
| Routed experts, prefill | two int8 planes (residual ~1/127², near-exact) | `WM_ACT=f32` |
| Routed experts, decode / verify | f32 activations × Q6_K weights, f32 accumulation (`q6k_block_dot16`; corrected 2026-12-12, RC2 audit: this row said int8) | already f32; `WM_ACT` does not change it |
| KV | f16 storage, f32 compute (owner decision C3) | `WM_KV=f32` |
| QSA compressed keys | f16 storage, f32 scores (V10) | `WM_QSA_COMP=f32` |
| GDN state | f32 | — |
| Drafter | Q6_K experts (requantised from Q8_0), drafts only | — |

## Baseline (364f0bc, `bench/runs/q6f-base-364f0bc`)

Fixtures are source-code needle prompts (`bench/ctx/make_fixture.py`). Capacity is the prompt plus 512 positions. 400 new tokens; rep 1 (cold page cache).

| Context | Prefill t/s (MTP run) | Plain greedy t/s | MTP emitted t/s | Drafts accepted | KV during decode |
|---|---|---|---|---|---|
| 512 | 784 | 75.0 | 94.1 | 207/301 | resident |
| 2K | 948 | 69.4 | 99.3 | 266/324 | resident |
| 8K | 1,020 | 69.7 | 112.7 | 283/314 | resident |
| 16K | 1,033 | 69.4 | 88.3 | 222/320 | resident |
| 32K | 1,033 | 69.1 | 84.0 | 205/304 | resident |
| 48K | 1,027 | 68.8 | 96.4 | 250/331 | resident |
| 64K | 1,002 | 68.3 | 94.0 | 246/329 | promoted |
| 80K | 991 | 67.9 | 111.0 | 283/316 | promoted |
| 96K | 981 | 67.2 | 77.0 | 198/363 | promoted |
| 112K | 968 | 66.8 | 85.1 | 233/361 | promoted |
| 128K | 957 | 66.3 | 68.6 | | promoted |
| 192K | 915 | 59.6 | 78.3 | | paged |
| 252K | 871 | | 73.0 | | paged |

**Context scaling.**
- **Plain greedy** decode loses only 4.9% from 8K to 128K (69.7 → 66.3 t/s), so C95 for greedy is about 128K.
  - The drop to 59.6 at 192K is the paged KV path: 192K does not fit resident.
- **MTP emitted t/s** follows the draft acceptance of the generated text (55–90% on these fixtures), not the context length.

## Accepted

| ID | Change | Measured effect |
|---|---|---|
| Q6F-I1 | Prompt-end checkpoints in serve | Multi-turn turn after a template rewrite: TTFT 101.2 → 0.43 s at 98K, 16.2 → 0.40 s at 16K; ids identical to a cold run |
| Q6F-J | Drafter ring KV zero-initialised; serve robustness suite | No unread uninitialised memory after a cancel followed by a changed suffix |
| Q6F-C10/C10b | Promoted KV sized to occupancy + 16K positions (minimal + 1K), grown on demand, demoted to paged KV when growth does not fit; generic decode margin 96 → 64 MiB (measured 53–55); failed allocations no longer leave cudart's last error set | At the 256K production ceiling: 128K greedy 58.3 → **66.2** t/s, MTP 62.1 → **68.6**; 96K greedy 62.3 → 67.3, MTP 71.4 → 77.0. Ids identical to baseline in every case, demotion included |
| Q6F-Q1/Q2 | QSA compressed keys sized to occupancy and grown with the KV (were sized to the context ceiling, 160 MiB per card at 256K); promotion and growth take the largest headroom that fits (16K/8K/4K/2K/1K) | 128K with MTP at the 256K ceiling: KV promoted with +8192 headroom instead of +1K, so replies up to ~8K tokens no longer grow or demote the KV; 128K + 2500 tokens (MTP, ABBA of 8 runs per arm): median 69.25 → 72.45 t/s (no demotion; ids identical). 400-token decode unchanged (ABBA 4 pairs: median 72.0 vs 71.9). Ids identical |
| Q6F-D2 | MTP chain cut 0.5 → 0.8 (depth 3); per-request `mtp_depth` / `mtp_min` serve keys | Geomean emitted t/s over 8 chat workloads 100.5 → **104.8** (+4.3%), better in all 4 interleaved reps; 576 runs identical to greedy |
| Q6R-2 | Expert activation tile transposed: the inner LDS.128 of `moe_dp4a_k` was a 2-way bank conflict (11.0 vs 4.8 SM cycles) | Expert kernels at 1024 rows: gate_up −29%, down −22%. 64K prefill median 1003.0 → **1100.0** t/s (+9.7%, 8 runs per arm), ids identical. 128K 957.7 → 1042.6 (+8.9%) |
| Q6R-3/4 | Expert gate_up register pipeline: the next K block's weights and activations are loaded during compute; 8-pair tiles; cheaper Q6 decode (`moe_q6pf_k`). Expert-major down: one weight decode per up to 128 pairs, with activation prefetch (`moe_q6em_k`). `WM_MOE_R=0` restores the tiled kernels | Routed experts at 1024 rows, incl. quantisation and combine: 10.09 ms → **6.36 ms** (all of Q6R-2..4). Bitwise. Full model, 64K: 1100.8 → 1132.2 t/s (+2.9%; 8 + 8 runs, ids identical). 128K with MTP: 1040.6 → 1069.9 (+2.8%) |
| Q6R-5 | Dense GEMM, 8 weight rows per thread streamed through the block's activations held in registers (`mmq_r8_k`; `WM_MMQ_R8=0` restores the 4 × 4 tile) | Dense kernel −2 to −10% (largest shape 4096 × 2048: −10%). Bitwise. Full model, 64K: 1133.6 → 1144.1 t/s (+0.9%; 6 + 6 runs, ids identical). 128K with MTP: 1064.5 → 1076.5 (+1.1%) |

## Rejected

| ID | Idea | Why |
|---|---|---|
| Q6F-A2 r4 | Four expert rows per thread (bitwise) | Spills at 2 CTAs/SM. 1 CTA/SM is 1.7× slower (load phase not overlapped). Tiles of 8 pairs: equal to production |
| Q6F-A2 g8 | Four rows over half the k-slice (category 2) | gate_up −4%, down +40% (extra shuffle reductions) |
| Q6F-B2 | Dense GEMM pipelining: double-buffered tiles, 4-block stages, 1 or 3 CTAs/SM (all bitwise) | At most 2–4% on dense (~0.5–1% of prefill); 1 CTA/SM 1.2–1.4× slower |
| Q6R-R | Expert-kernel variants: broadcast lane mapping (each warp is 32 rows of one k-quarter); 16- or 12-pair tiles with prefetch; prefetch at 1 CTA/SM; weight-only prefetch; a small-batch `__ldg` path; SHFL register caches | Broadcast mapping is +4 to +38%: the weight loads lose coalescing. 16-pair tiles spill at the 128-register cap. Experts with < 16 pairs carry only 7% of the arithmetic (Q6R-6), and SHFL moves no more bytes than LDS.32. Rows in `EXPERIMENTS.md` |
| Q6R-5 alt | Dense GEMM: 128-row tile of the 4 × 4 kernel (spills at 2 CTAs/SM, 1.2× slower at 1); grid with token tiles fastest (0.98–1.01×); 8-row SwiGLU (equal: production SwiGLU already shares each activation load across 8 row streams) | No gain. The dense loop is at ~60% of its issue bound, and 25% of its instructions are overhead. The bitwise per-block scale costs 4 ALU ops per 8 DP4A, which caps a bitwise kernel at 67% of DP4A peak |

## Findings

- **P5000 rate model** (`bench/kern/hwpeak.cu`; per SM per clock):
  - IDP4A 122.8 and FFMA 122.8; I2F 31.7;
  - LDS.128 0.19 warp instructions, with no broadcast benefit;
  - DRAM 257 GB/s.
- **Expert GEMM** (layer 20, 1024 rows; `bench/kern/moe_bench.cu` on real dumped weights and routing):
  - gate_up 5.27 ms, down 3.61 ms. That is about 18% of DP4A peak at two planes.
  - The compute loop alone (no loads) takes 4.19 ms; without its shared loads, 1.59 ms.
  - Raising rows per shared load did not help (above). The loop is bound by load-to-use latency under the 128-register cap at 2 CTAs/SM.
  - **Corrected by Q6R-1/2.** The loop was bound by a 2-way bank conflict on every activation LDS.128, not by latency.
    - After the fix, the gate_up ablations at 1024 rows are: full 3.74 ms; no weight loads 2.58; no activation staging 3.37; no inner LDS 3.00; no DP4A 2.10; no loads at all 1.00 (DP4A peak).
    - Q6R-3/4 then hide the global loads.
  - Routing is skewed: median 3 pairs per expert, 86 of 256 experts empty, max 707.
- **Dense GEMM** (`bench/kern/mmq_bench.cu`, per-card shapes, 1024 rows):
  - production runs at 9.5–12.2 TOPS; DP4A alone reaches peak;
  - removing either the global fetch or the inner shared loads saves 15–28%; removing both saves 58%. The memory-pipe costs compound;
  - neither the scale epilogue (0–10%) nor I2F (0%) is the limit.
- **64K prefill profile** (nsys, 972 t/s):
  - GPUs 93.4% busy;
  - experts 36.9%, dense 24.6%, attention (sparse selection, QSA) ~14%, GDN recurrence 6.5%, hyper-connection rows ~6%.
- **64K prefill profile after Q6R** (nsys, final binary): kernel time 63.1 → 54.6 s. Experts −31.8% (now 30.6% of kernel time), dense GEMM −3.6% (31.2%); every other family within ±0.5%. Like-for-like table: [Q6R_PASCAL_RESEARCH.md](Q6R_PASCAL_RESEARCH.md).
- **Capacity matters for decode.** A state sized for a 256K ceiling could not promote its KV at 96K–128K before C10: −7 to −12% decode.
