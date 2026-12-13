# Q6 production qualification (release gates)

This is the q6-rc1 record. Production runs q6-rc2 since 2026-12-13: its qualification is in Q6_RC2_PROPOSAL.md, its deployment in Q6_DEPLOYMENT.md.

The candidate is `strata-wm --serve` (Q6 UD-Q6_K_XL, two P5000s, H2, MTP) behind upstream's Python API server, plus the in-process embedder.
Each gate is **passed**, **failed** or **untested**, with its evidence. Untested means not production-ready.

**Final candidate: main 7fd1479** (Q6F RC e06c1c6 + the Q6R prefill kernels, which are bitwise). Rows marked *final* were re-run on its `target/release` build (sha256 8d19c4f8…).

## Release gates

| Gate | Status | Evidence |
|---|---|---|
| CUDA kernel tests (`WM_GPU_TESTS`) | passed (after test fixes) | `WM_GPU_TESTS=1 cargo test --release -p wm-cuda`, default and `WM_KV=f32`: all pass. Two tests were stale, not the kernels: `qsa` never set the kernels' f16-key flag (the engine does at load), so the kernels wrote f32 keys into the half-size buffer; `attn_decode`/`qsa` held f16 KV (the C3 default) to the f32 tolerance. Fixed in the tests; f32 modes keep the exact tolerances |
| Rust workspace tests | passed (27 suites) | `cargo test --release`: 2026-12-11 after Q6F-I1; *final* 2026-12-12 on the Q6R source: 27 suites, 43 tests pass, 1 ignored |
| Q6R kernels (2026-12-12): no arithmetic change | passed | CUDA kernel tests, default and `WM_KV=f32`: 15 suites pass, incl. real-weight expert tests. Production-config logits byte-identical to main at 8K and 32K. Ids identical in all 50 full-model ABBA runs (`bench/runs/q6r-*-abba`): 44 at 64K greedy, and 6 at 128K, greedy and MTP |
| Westmere ISA audit | passed | `tools/check_isa.sh`: 0 VEX/EVEX in `strata-wm` (*final*: 0) |
| Pascal compatibility | passed | sm_61 build; all runs on the P5000s |
| No additional quality loss | passed (final candidate) | no arithmetic changed: C10 (KV sizing), I1 (checkpoints), D2 (MTP cut) all give ids identical to the baseline / greedy; long-context KL vs exact mode measured (Q6F-N, below); Q6R kernels: production logits byte-identical to e06c1c6 at 8K and 32K, ids identical in every ABBA and sweep run |
| Speculative verification exact | passed (greedy) | L5; checkpoint and resume runs match cold ids and acceptance |
| 96K–128K operation | passed (generate) | baseline sweep: 96K, 112K and 128K needles answered, promoted KV; at the 256K ceiling 128K decodes at 66.2 greedy / 68.6 MTP after C10 (58.3 / 62.1 before); *final*: 96K, 112K and 128K needles answered, promoted, prefill 1,110 / 1,095 / 1,079 t/s; at the 256K ceiling 128K decodes at 66.2 greedy / 72.0 MTP, ids equal to the tight-capacity run (`bench/runs/q6r-final-7fd1479*`) |
| Generation headroom at 128K | passed | C10/C10b: promoted KV sized to occupancy + 16K (minimal: + 1K), growth keeps 32 MiB free, else demotes to paged KV (exact). 128K + 2500 tokens at the 256K ceiling with MTP: promoted, demoted at 132094, ids == paged reference (`bench/runs/q6f-c10b-long`) |
| No OOM in validated conditions | passed | staging soak (below) incl. 59 long-document requests to 120K at the 256K ceiling, plus the API smoke's 261881-token request: no CUDA errors |
| Incremental context reuse | passed | RESUME extension; Q6F-I1 checkpoint restore at 16K and 98K, ids equal to cold |
| Cancellation and resume | passed at 32K (resident) | `robust_test.py` S2/S3/S5 |
| Cancellation and resume, paged KV | passed (also re-run on the RC binary: resident and paged + promotion, S1-S6 all pass, `bench/runs/q6f-q12-robust`; *final*: resident and paged + promotion, S1-S6 all pass, `bench/runs/q6r-final-robust`) | `bench/runs/q6f-j-robust`: paged without promotion, and with promotion + growth (`WM_KV_GROW=0` and default): S1-S6 all pass |
| Embedding service stable | passed (in-process, staging binary) | `bench/runs/q6f-e-embed`: 1-cos 3e-9 vs the CPU reference; 2673 requests during a 32K prefill, 0 failures, p50 8.8 ms, LLM ids unchanged (prefill +6% under that load); released for a 128K prompt and reloaded exactly (first request 5.5 s) |
| API functionality | passed (RC and *final* binaries, 256K ceiling) | `bench/runs/q6f-rc-api/smoke.json`: 19/19 checks: health, models, chat, stream == non-stream, thinking on/off, tool call + tool result, RESUME, disconnect -> STOP, over-context 400, max_tokens shortened at 131K + 3431, 261881-token prompt decoded to the end of the context, logprobs, logit_bias, greedy API == `generate`; *final*: `bench/runs/q6r-final-api/smoke.json` 18/18 + greedy API == generate |
| Short-context performance | passed | 8K prefill 1,040 t/s, greedy 69.7 t/s (baseline); *final* 1,173 t/s, greedy 69.7 t/s, MTP 114.7 t/s |
| Real-workload tests | passed (agentic tool use) | `bench/runs/q6f-rc-api/agent-{greedy,sampled}.json`: 6 repository tasks with list_dir / grep / read_file tools (multi-turn, up to 62K-token conversations), greedy and seeded sampling (T 0.7): 12/12 correct answers, 0 malformed tool calls; *final*: `bench/runs/q6r-final-api/agent-{greedy,sampled}.json` 12/12, 0 malformed tool calls, up to 64K-token conversations (the harness's expected-answer parser was stale after the Q6F-Q2 `kv_rows_min` refactor; fixed) |
| Staging soak | passed (2 h, RC binary; 2 h, *final*) | `bench/runs/q6f-rc-soak/soak-summary.json`: 719 requests (328 chat, 124 tool, 130 multi-turn, 78 cancelled mid-stream, 59 long documents 16K/64K/120K), 0 non-200, 0 tool-call failures, no engine restart; concurrent embedding loop 3592 requests, 0 failures, p50 11.6 ms; engine RSS plateaus at 47-51 GB (host KV segments), min free VRAM 850 MiB per card, no upward trend; *final*: `bench/runs/q6r-final-soak/soak-summary.json`: 873 requests (368 chat, 159 tool, 172 multi-turn, 110 cancelled mid-stream, 64 long documents), 0 non-200, 0 tool-call failures, no engine restart; embedding loop 3589 requests, 0 failures, p50 10.0 ms; engine RSS plateau 47-51 GB as before. Min free VRAM 348 / 394 MiB (RC soak 850): KV promotion and growth have taken the largest headroom that fits since Q6F-Q1/Q2, which postdates the RC soak, and the in-process embedder hands back its 30 MiB on request; no allocation failure |
| Reproducible build | passed | `cargo build --release --offline` from the lock file |
| Deployment configuration documented | passed | docs/Q6_DEPLOYMENT.md, `config/serve/` templates |
| Rollback procedure documented | passed | docs/Q6_DEPLOYMENT.md (service switch; production installation untouched, no state to migrate) |
| 192K–252K compatibility | passed (generate) | baseline: 192K and 252K needles answered; *final*: answered, prefill 1,019 / 967 t/s (paged KV), greedy decode 59.5 / 60.0 t/s |

## Numerical qualification (Q6F-N, `bench/runs/q6f-n-kl`)

Teacher-forced decode rows (256 positions) after a chunked prefill of source-code fixtures, KL(reference || config), against the engine's exact mode (f32 activations, f32 KV, f32 QSA keys). CPU wm-ref is out of reach at these lengths. Values are filled in as the runs finish.

| Context | Production KL / top-1 | f32 activations (f16 KV + f16 QSA keys) | f16 KV alone | f16 QSA keys alone | `WM_ACT=x2` KL / top-1 | `WM_ACT=x3` KL / top-1 |
|---|---|---|---|---|---|---|
| 8K | 1.3e-2 / 96.5% | 3.3e-3 | 3.8e-3 | 2.3e-3 | 5.3e-3 / 98.0% | 2.9e-3 / 98.8% |
| 32K | 2.2e-2 / 92.6% | 7.1e-3 | 5.6e-3 | 6.1e-3 | 7.6e-3 / 96.1% | 6.4e-3 / 94.5% |
| 64K | 3.5e-2 / 99.2% | 3.3e-3 | 2.5e-3 | 2.1e-3 | 2.3e-3 / 99.6% | 3.0e-3 / 98.8% |
| 96K | 6.5e-2 / 93.8% | 8.5e-3 | 6.3e-3 | 1.2e-2 | 1.1e-2 / 97.7% | 9.6e-3 / 98.0% |
| 128K | 9.9e-2 / 95.7% | 5.1e-3 | 3.1e-3 | 3.2e-3 | 7.4e-3 / 98.8% | 2.9e-3 / 98.0% |

At 128K, single switches against production: f32 KV alone 6.3e-3, f32 QSA keys alone 5.2e-3, f32 activations alone 9.7e-2 (the whole gap). The production gap is the int8 activations, the owner-accepted lossy default (CORRECTNESS.md); it grows with context (1.3e-2 at 8K to 9.9e-2 at 128K) while top-1 agreement stays 93-97%. The f16 storage choices cost an order of magnitude less. Isolated, each f16 store costs 2e-3 to 1.2e-2 at f32 activations, with no trend in context. The two-plane activation paths bring the production gap down by 2.5-34× (x2 2.3e-3 to 1.1e-2, top-1 96-100%; x3 2.9e-3 to 9.6e-3). They are the quality opt-in; x2 still runs the chunked prefill as windows (Q6F-B3). The Q6R kernels (2026-12-12) change no arithmetic: production-config logits (chunked prefill + 256 teacher-forced rows, 8K and 32K) are byte-identical to main e06c1c6, so the table holds for the Q6R binary.

## Known behaviours (not defects)

- **History produced by decoding is not bitwise equal to the same ids prefilled.**
  - Decoded tokens enter the state through the verify windows: int8 activations for the dense projections, f32 activations for the routed experts. A cold prompt reads them through the chunk kernels, which use two int8 planes for the experts. (Corrected 2026-12-12 in the RC2 audit: earlier text said the windows' experts were int8.)
  - Upstream has the same property.
  - `robust_test.py` S5 therefore checks that decode-then-extend is deterministic, and does not compare it with a cold run.
- **Drafter rows after a cancelled prompt.**
  - The drafter's prompt rows cover the last 2052 positions of the *intended* end of each engine call.
  - When a prompt is cancelled and then resumed with a shorter or changed suffix, part of the drafter's window may be missing. This lowers draft acceptance for at most about 2K positions; output stays exact because the trunk verifies every token.
  - The drafter ring is zero-initialised (Q6F-J), so such slots hold finite values.
