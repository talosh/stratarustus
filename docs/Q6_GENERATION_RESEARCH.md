# Q6-RC2: generation acceleration and quality research (started 2026-12-12)

Research branch `rc2-gen`, starting from `q6-rc1` (0da87d9). **Outcome: released as `q6-rc2` (engine source d7a9eb0) and in production since 2026-12-13, with embeddings** (docs/Q6_DEPLOYMENT.md, docs/Q6_RC2_PROPOSAL.md). `main` now equals `rc2-gen`.
- During the research, q6-rc1 was the protected production reference. Its binary is kept unchanged as `target/rc1-0da87d9/strata-wm`, and every A/B ran against it.
- Scope: generation at 96K–128K (ceiling 262,144). That covers greedy, speculative verification, the MTP drafter and sampled inference.
- Prefill, resident experts, long-context capacity and the release gates must not regress.
- Experiment rows are `RC2-G*` in `EXPERIMENTS.md`.
- The exact candidates (G1, G2, G3, G3b, G4) are default-on in `rc2-gen` since the integration commit; `=0` reverts each. main and q6-rc1 are unchanged.

## Status

| Item | Spec section | State | Result |
|---|---|---|---|
| RC2-G0 instruments (`WM_SPEC_TRACE`, `WM_SERVE_PROF`) | 1 | done | diagnostics |
| RC2-G1 cache-only drafter catch-up (`WM_MTP_KVONLY=1`) | 2 | done, opt-in | bitwise on 10/10 workloads; catch-up passes −8 to −17%, drafter −3 to −6%, decode wall −0.4 to −1.1% |
| RC2-G2 device top-k for sampling (`WM_GPU_TOPK=1`) | 6 | done, opt-in | exact (ids identical in 96 + 64 seeded requests); sampled MTP +11.0%, plain +6.3%; with penalties / bias MTP +13 to +15%, plain +8.5 to +9% |
| RC2-G3 T-row window kernels (`WM_WIN_ROWK=1`) | 9 | done, opt-in | bitwise; MTP decode +5.4% geomean (7 workloads) |
| RC2-G3b fused window exchange + inject (`WM_WIN_XINJ=1`) | 9 | done, opt-in | bitwise; +0.9% geomean on top of G3 |
| RC2-G4 load-ahead sparse attention (`WM_ATTN_LAT=1`) | 9 | done, opt-in | bitwise; greedy −1.0 to −1.5% ms/token at 8K–128K, MTP +2.5% at 8K–64K |
| RC2-G14 pinned readbacks of window / drafter argmax (`WM_PIN_READ`) | 13 | default on | bitwise; +0.3-0.6% (3 workloads) |
| RC2-G13 draft head split across both cards (`WM_MTP_HEAD_SPLIT`) | 8 | **default on** | ids identical, drafts identical in depth / acceptance; MTP +1.5% geomean |
| RC2-G12 same-card wait after two-card graph launches (`WM_WIN_POSTWAIT`) | 6/13 | **default on** | bitwise; MTP +1.3% geomean (every window 0.15-0.33 ms shorter) |
| RC2-G11 staged single-token uploads (`WM_TOK_STAGE`) | 13 | default on | bitwise; greedy −0.2% ms/token |
| RC2-G9 decode experts on int8 activations (DP4A) | 3/5 | rejected | no speed gain (v3 14.19 vs 14.18 ms/token); quality fine (KL vs exact at or below prod at 8K / 32K); reverted |
| RC2-G10 decode expert weight prefetch | 3/5 | rejected (bench) | bitwise but 1-10% slower (registers vs occupancy) |
| RC2-G8 router activations in shared memory (`WM_MV_SMEM`) | 9 | opt-in (marginal) | bitwise; +0.2% geomean (T3 windows −0.15 ms, T4 ~0) |
| RC2-G7 head-grouped sparse-attention PV (`WM_ATTN_HG`) | 9 | done, default | bitwise; long-context MTP +2.9 to +3.3% (T4 window −0.8 ms); greedy +0.1 to +0.7% |
| RC2-G6 GatedResidual load-ahead | 10 | rejected | bitwise but +2% (unbounded: occupancy) / +7% (capped: spills); GR is launch-bound, not load-chain-bound |
| RC2-G5 speculation policy re-tune | 7 | done | optimum flat: d3 / 0.8 within noise of the best (d5 / 0.8 +0.8%); adaptive upside ≤ ~2–3% |
| Routed-expert decode precision audit | 5 | done | docs corrected: decode / verify experts are f32 activations, not int8 |

## Findings

### Decode profile (section 1), q6-rc1 arithmetic, 2026-12-12

nsys over the decode phase only (`WM_PROFILE_DECODE=1`, `--cuda-graph-trace=node`), 256 tokens, src fixtures, card 0. Card 1 is the same within 1% except for the drafter.

Greedy, kernel time per token:

| | 8K | 64K | 128K |
|---|---|---|---|
| Decode t/s (under nsys) | 66.6 | 65.6 | 63.7 |
| Kernel time per token / card busy | 14.02 ms / 93% | 14.26 ms / 93% | 14.70 ms / 93% |
| Dense Q8 projections (`q8_0_matvec_dp4a`, 161 calls) | 4.62 ms | 4.63 | 4.63 |
| Hyper-connection GatedResidual (`gr_a` + `gr_b`, 81 calls each) | 2.34 ms | 2.32 | 2.32 |
| Routed experts (gate_up 1.80 + down 0.93) | 2.73 ms | 2.72 | 2.72 |
| Router f32 matvec | 0.70 ms | 0.71 | 0.71 |
| Sparse attention (selection score + pv + combine + prep) | 1.03 ms | 1.04 | 1.04 |
| QSA indexer (bf16 q/k, score, top-k, prep, compress) | 0.79 ms | 1.03 | 1.47 |
| GDN recurrence + conv | 0.53 ms | 0.52 | 0.52 |
| Small per-layer kernels (inject, quantise, exchange copy, route, gated add) | 1.27 ms | 1.28 | 1.27 |

- Context hardly matters: only the indexer grows (8K → 128K: +0.68 ms per token).
- Decode is bound by weight streaming: dense, experts and GR are 69% of kernel time.
- Logits download and argmax: 11 µs per token (device argmax).

Verify windows (MTP, depth 3, cut 0.8): window wall time by width, from `WM_SPEC_TRACE`, no profiler:

| Fixture | T2 | T3 | T4 | plain step |
|---|---|---|---|---|
| chat workloads (short context) | 17.0–17.2 ms | 20.2–20.6 | 23.2–23.8 | ~14.4 |
| src-8k / longdoc 30K / src-64k | 19.2–19.3 | 23.0–23.6 | 27.1–27.5 | ~15.0 |

- Each extra verify row costs 3.3 ms at short context and ~4 ms at 8K–64K, about 25% of a plain token. This marginal row is the main lever for MTP throughput.
- From the 8K profiles (77 windows, 3.47 rows per window), the extra rows' kernel time splits as:
  - routed experts ~35%: unique expert weights; the T-row kernels run at 170–195 GB/s;
  - sparse attention and indexer for T rows ~21%;
  - per-row small kernels ~20%: `moe_route` (one launch per row), shared-expert SwiGLU (one launch per row, re-reading the weights), per-row `hc_inject` and `gated_add`, exchange `copy` + `axpy`;
  - GatedResidual ~14%;
  - GDN recurrence and router ~8%.
- Drafter: the draft head (`q8_planes_gather_k`, 40,525-entry draft vocabulary) is 339 µs of each ~0.9–1.0 ms drafter pass. Its routed experts are split to card 1.
- Card 0 is 85% busy in MTP decode, card 1 77%.
- GDN rollback copies are small: 27 µs per window at 8K and 0.18 ms at 128K with low acceptance.
- Bandwidth against the 257 GB/s ceiling: single-row expert gate_up ~153 GB/s, down ~147 GB/s; GR ~156 GB/s on its 349 MiB of reads per card per token.

### Drafter (section 2)

- After a drafter pass only the last row's residual is read: by the head, or by the next chained pass. Earlier rows need only their K/V. `WM_MTP_KVONLY=1` stops rows 0..t−2 after the K/V write, and stops head-less passes there entirely.
- Drafts and probabilities stay bitwise identical: ids and every logged draft probability matched on 10 workloads, up to 64K.
- The gain is small. The drafter is about 10% of decode wall time, and a chained 1-row pass (0.90 ms short, 1.01 ms at 8K–64K) is the floor every window pays.
- An all-rejected window's 1-row catch-up costs 0.3 ms more than the same chained pass. Hypothesis, to be checked in the profile: the extra is the trunk's GDN rollback copy (`commit_bank_copy`, queued only after a rejection) running ahead of it, not drafter work.

### Sampling (section 6)

- The host path cost about 0.25 ms per row: the pageable, synchronous full-row download on two cards plus a 248K host scan. A verify window pays that for every row.
- The device top-k removes both. What remains on the host is the FP64 softmax over ≤ 64 candidates, the cuts and the RNG draw, all unchanged, so seeded ids are identical.
- Penalties and negative logit bias run through the same path: the device returns the top k + |edited ids| + 1, and the host edits those values. A positive bias, a tie at the boundary or a logprobs request downloads the full row.

### Precision audit (section 5)

- `q6k_block_dot16` (decode and verify routed experts) multiplies f32 activations by the Q6_K codes and accumulates in f32. `WM_ACT` does not affect it.
- Q6_FINAL_OPTIMISATION.md, Q6_PRODUCTION_QUALIFICATION.md, CORRECTNESS.md and ARCHITECTURE.md said these experts used int8 activations. All four are corrected.
- The int8 error in decode therefore comes from the dense projections and the GatedResidual inputs, not from the experts.

## RC2 qualification: serve robustness of the new paths

- **Checkpoint rewind below the promotion position, suffix rewrite, then forced demotion** (`bench/serve/ckpt_test.py --env WM_KV_STORAGE=paged --demote-in-turn2 40`, src-32k, candidate binary 9597090 with all RC2 paths on):
  - turn 1 is 32,813 tokens, prefilled into paged KV and promoted after the prompt;
  - turn 2 rewrites the assistant turn, restores the checkpoint at 32,803 (below the promotion position) and feeds the difference;
  - `WM_KV_DEMOTE_AT` forces a demotion to paged KV 40 tokens into turn 2's decode, in both the restored and the cold run (2 demotions logged);
  - restored ids == cold ids (48 tokens). TTFT 0.41 s restored vs 28.75 s cold. Run: `rc2-runs/ckdemote` (local).

- **Release-gate runs, 2026-12-12:**
  - Candidate rc2-gen 9597090 (G1-G4 default on), frozen binary:
    - CUDA kernel tests, default and f32 KV: 16 suites each, pass.
    - Workspace tests: 28 suites, pass.
    - ISA check: 0 VEX.
    - Full context sweep 512-252K, 2 reps (BENCHMARKS): all needles answered.
    - 256K-ceiling runs at 64K / 96K / 128K, 2 reps: 0 needle misses, promoted KV. At 128K: MTP 78.0 t/s vs RC1 68.6, greedy 67.0 vs 66.2.
  - The first attempt at the functional stages on 9597090 failed: smoke's greedy check and both agent-test stages exited 1 without running.
    - Cause: I had queued the G7 checks on the GPU lock, and `tools/serve.sh` / `api_smoke.sh` take that lock non-blocking.
    - Not an engine fault. The chain was stopped and the functional stages re-run on the next build with nothing else on the GPU.
  - Functional gates on rc2-gen c5e8b59 (G1-G4 + G7 default on), exclusive GPU:
    - API smoke 18/18, plus greedy API == generate.
    - Agent tests: 6/6 greedy and 6/6 sampled, 0 bad tool calls (up to 68K-token conversations).
    - Robustness: resident and paged + promotion, all scenarios pass.
    - Checkpoint restore == cold, and with a forced demotion == cold.
  - Final candidate rc2-gen d7a9eb0 (G1-G4, G7, G11-G14 default on), shortened qualification (owner time budget about 1 h), exclusive GPU:
    - CUDA kernel tests (default and f32 KV) and workspace tests pass; ISA 0 VEX.
    - Sweep 8K / 32K / 128K, MTP + greedy, 1 rep: all needles; ids identical to RC1 in full; MTP +12 to +17% vs RC1.
    - API smoke 18/18; agent tests 6/6 greedy and 6/6 sampled; robustness resident and paged + promotion pass; checkpoint == cold, also with a forced demotion.
    - 128K at the release ceiling (262,144), MTP: 81.8 t/s vs RC1 72.0, needle ok, ids identical, promoted; card 1 free 64 MiB (RC1 92).
    - 8K MTP prefill re-check, G13 / G14 off / on alternating: 1,170-1,173 t/s, equal to RC1 (no prefill regression).
    - Not run: 2 h soak (no RC2 build has had one), full 512-252K sweep, 256K-ceiling runs at 64K / 96K.
    - Proposal: docs/Q6_RC2_PROPOSAL.md.

- **Decode routed experts: what bounds them (RC2-G9 / G10, 2026-12-12):**
  - Per token, gate/up 44.8 µs + down 23.2 µs per layer (40 layers), about 19% of a greedy token.
  - The f32 path is not ALU-bound. DP4A cut gate/up instructions and saved only 5%, which the extra quantise ate.
  - Clean-L2 bench at the production occupancy: 186 GB/s (72% of peak).
  - The engine adds about 5 µs because the GDN state written just before the MoE (about 2 MB per layer) is written back from L2 during the expert loads.
  - Register prefetch costs occupancy and loses.
  - What's left is either fewer bytes (lower-bit experts: not a bit-identical change, and a model-quality question) or less GDN state traffic (section 10).
  - Method note: when judging a bandwidth-bound kernel candidate on clean-L2 microbenches, expect 2-5 µs per call less gain in the engine (dirty L2 from the state writes).

- **Cross-card waits left pending during a graph (RC2-G11 / G12, 2026-12-12):**
  - Without peer access, a stream on one card waiting on an event recorded on the other card stays pending for as long as that event's work runs.
  - While pending, every mapped-memory exchange gets slower: about +2-3 µs each, with 80 exchanges per token and per window.
  - RC1's `launch_two_card` made card 1 wait on card 0's post-launch event, for every verify window and bank commit.
  - G12 records a card-1 event inside the graph (an external record node at the end of card 1's part) and makes card 1 wait on that instead. Same ordering, but a same-card wait: MTP +1.3%.
  - Rule for later work: no long-lived cross-card stream waits. Order across cards inside graphs, or with waits that are already satisfied when issued.
  - Early checks on the G11 + G12 build (frozen `target/rc2-g12`), all passing:
    - Prefill-window chains (`WM_PREFILL=window`, with no host sync between windows): 32-row score-tail logits byte-identical, and MTP ids identical, between `WM_WIN_POSTWAIT=xdev` and `same`.
    - Robustness: resident and paged + promotion, ALL PASS.
    - Checkpoint restore == cold, and with a forced demotion == cold.

- **Drafter time per window (RC2-G13, 2026-12-12; 8K MTP profile on the G12 build):**
  - Card 0 runs about 2.4 ms of eager drafter kernels per window (2.6 passes), while card 1 waits:
    - draft head gather 340 µs per pass (40,000 shared rows at about 230 GB/s);
    - dense Q8 matvecs 353 µs per window;
    - sparse attention 285 µs per window;
    - hyper-connections 229 µs per window;
    - MoE (already split across cards by V9) 182 µs per window.
  - G13 moves 18,000 of the shared head rows to card 1 (pinned-memory hand-off, host-side combine of argmax and softmax sums).
  - The drafter's output can change only in draft probabilities. Exactness never depends on it: verify windows decide every emitted token.
  - Next lever: the drafter layer itself (attention heads and dense matvecs split like the trunk's), up to about 1.4 ms per window on card 0.
  - G13 build (frozen `target/rc2-g13`): robustness resident and paged + promotion ALL PASS; checkpoint restore == cold, and with a forced demotion == cold.
