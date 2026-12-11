# Q6 production qualification (release gates)

The candidate is `strata-wm --serve` (Q6 UD-Q6_K_XL, two P5000s, H2, MTP) behind upstream's Python API server, plus the in-process embedder.
Each gate is **passed**, **failed** or **untested**, with its evidence. Untested means not production-ready.

## Release gates

| Gate | Status | Evidence |
|---|---|---|
| CUDA kernel tests (`WM_GPU_TESTS`) | untested this campaign | |
| Rust workspace tests | passed (27 suites) | `cargo test --release`, 2026-12-11, after Q6F-I1 |
| Westmere ISA audit | passed | `tools/check_isa.sh`: 0 VEX/EVEX in `strata-wm` |
| Pascal compatibility | passed | sm_61 build; all runs on the P5000s |
| No additional quality loss | passed for the changes so far | no arithmetic changed: C10 (KV sizing), I1 (checkpoints), D2 (MTP cut) all give ids identical to the baseline / greedy; long-context KL vs exact mode measured (Q6F-N, below) |
| Speculative verification exact | passed (greedy) | L5; checkpoint and resume runs match cold ids and acceptance |
| 96K–128K operation | passed (generate) | baseline sweep: 96K, 112K and 128K needles answered, promoted KV; at the 256K ceiling 128K decodes at 66.2 greedy / 68.6 MTP after C10 (58.3 / 62.1 before) |
| Generation headroom at 128K | passed | C10/C10b: promoted KV sized to occupancy + 16K (minimal: + 1K), growth keeps 32 MiB free, else demotes to paged KV (exact). 128K + 2500 tokens at the 256K ceiling with MTP: promoted, demoted at 132094, ids == paged reference (`bench/runs/q6f-c10b-long`) |
| No OOM in validated conditions | untested (soak) | |
| Incremental context reuse | passed | RESUME extension; Q6F-I1 checkpoint restore at 16K and 98K, ids equal to cold |
| Cancellation and resume | passed at 32K (resident) | `robust_test.py` S2/S3/S5 |
| Cancellation and resume, paged KV | passed | `bench/runs/q6f-j-robust`: paged without promotion, and with promotion + growth (`WM_KV_GROW=0` and default): S1-S6 all pass |
| Embedding service stable | passed (in-process, staging binary) | `bench/runs/q6f-e-embed`: 1-cos 3e-9 vs the CPU reference; 2673 requests during a 32K prefill, 0 failures, p50 8.8 ms, LLM ids unchanged (prefill +6% under that load); released for a 128K prompt and reloaded exactly (first request 5.5 s) |
| API functionality | untested this campaign | A2 smoke (2K context, 2026-12-10) |
| Short-context performance | passed | 8K prefill 1,040 t/s, greedy 69.7 t/s (baseline) |
| Real-workload tests | untested | |
| Staging soak | untested | |
| Reproducible build | passed | `cargo build --release --offline` from the lock file |
| Deployment configuration documented | open | |
| Rollback procedure documented | open | |
| 192K–252K compatibility | passed (generate) | baseline: 192K and 252K needles answered |

## Numerical qualification (Q6F-N, `bench/runs/q6f-n-kl`)

Teacher-forced decode rows (256 positions) after a chunked prefill of source-code fixtures, KL(reference || config), against the engine's exact mode (f32 activations, f32 KV, f32 QSA keys). CPU wm-ref is out of reach at these lengths. Values are filled in as the runs finish.

| Context | Production KL / top-1 | f16 KV + f16 QSA at f32 activations |
|---|---|---|
| 8K | 1.3e-2 / 96.5% | 3.3e-3 |
| 32K | 2.2e-2 / 92.6% | 7.1e-3 |
| 64K | 3.5e-2 / 99.2% | 3.3e-3 |
| 96K | 6.5e-2 / 93.8% | 8.5e-3 |

The production gap is the int8 activations, the owner-accepted lossy default (CORRECTNESS.md). The f16 storage choices cost an order of magnitude less. Isolated f16 KV, isolated f16 QSA keys and the two-plane paths (`WM_ACT=x2|x3`) are running.

## Known behaviours (not defects)

- **History produced by decoding is not bitwise equal to the same ids prefilled.**
  - Decoded tokens enter the state through the verify windows, which use int8 activations. A cold prompt reads them through the chunk kernels, which use two planes for the experts.
  - Upstream has the same property.
  - `robust_test.py` S5 therefore checks that decode-then-extend is deterministic, and does not compare it with a cold run.
- **Drafter rows after a cancelled prompt.**
  - The drafter's prompt rows cover the last 2052 positions of the *intended* end of each engine call.
  - When a prompt is cancelled and then resumed with a shorter or changed suffix, part of the drafter's window may be missing. This lowers draft acceptance for at most about 2K positions; output stays exact because the trunk verifies every token.
  - The drafter ring is zero-initialised (Q6F-J), so such slots hold finite values.
