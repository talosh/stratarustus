# EXPERIMENTS — branch `p40` (single Tesla P40, sm_61, 24 GB)

Same rules as the main ledger (EXPERIMENTS.md, AGENTS.md rule 8): register before running, one change per entry, a
revert switch, ABBA A/B with run packages under `bench/runs/p40-*`, losses recorded. IDs `P001...`.
Every timed P40 run is at the test pin (`bench/p40/pin_check.sh`); a run off the pin or with throttle reasons is unverified.

| ID | Date | Hypothesis | Test | Result | Decision |
|---|---|---|---|---|---|
| P001 | 2026-12-14 | Bring-up: main 4eb5d29 builds for sm_61 with CUDA 12.9 on the P40 host and the existing single-card path (`ref-forward --gpu`, v0: experts streamed from host) runs Q6 on one P40. | `bench/p40/smoke.sh`, 16 fixed ids, Q6 trunk + PLE shard; ISA audit. | Builds; 0 VEX/EVEX. Runs: 2.40 GiB resident, peak 3.2 GiB VRAM / 9.7 GiB RAM, 0.66–4.0 s per position (cache warming). **Timings unverified:** the clock was 1303 MHz, not the pin (driver reinstall reset it). Package `bench/runs/p40-p001-smoke-20261214`. | Pass as bring-up only. The v0 path is a reference, not a candidate: the fast engine is two-card only. |
| P004 | 2026-12-14 | Our scalar decoders for Q4_K, Q5_K, Q4_0, Q4_1, Q5_0, Q5_1 and IQ4_NL give ggml's values. | Blocks quantised by ggml (pinned upstream copy) from pseudo-random rows, decoded by ggml and by `wm-cpu`; f32 bits compared. | 14 blocks (7 types, ggml-quantised and random bytes): every f32 bit equal (`crates/wm-cpu/tests/ggml_fixtures.rs`). | Pass. |
| P005 | 2026-12-14 | One kernel set with per-tensor types (Q4_K / Q5_K / Q6_K) and slot-table addresses computes the routed experts correctly from unmodified GGUF bytes. | L0, small synthetic experts: every type mix against the scalar reference (rel. L2 < 1e-5); Q6_K bit-identical to `wm_moe_gate_up_q6k` / `wm_moe_down_q6k`; T rows bit-identical to one row. | registered | |
| P006 | 2026-12-14 | The tier planner never exceeds its VRAM and RAM budgets, and the slot cache never evicts a slot of the running request or returns a stale one. | CPU unit tests: random requests against a naive model; plans for the Q4 / Q5 / Q6 mixes at several budgets. | registered | |
| P007 | 2026-12-14 | Streaming from RAM does not change results: logits are bit-identical for every VRAM budget and RAM source (page-locked, mmap). | One-card run with a small test model (some layers requantised to Q4_K / Q5_K), several budgets on one spare local card; also against wm-ref. No speed claim (wrong card, production running). | registered | |
