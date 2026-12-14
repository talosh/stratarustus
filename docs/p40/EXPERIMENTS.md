# EXPERIMENTS — branch `p40` (single Tesla P40, sm_61, 24 GB)

Same rules as the main ledger (EXPERIMENTS.md, AGENTS.md rule 8): register before running, one change per entry, a
revert switch, ABBA A/B with run packages under `bench/runs/p40-*`, losses recorded. IDs `P001...`.
Every timed P40 run is at the test pin (`bench/p40/pin_check.sh`); a run off the pin or with throttle reasons is unverified.

| ID | Date | Hypothesis | Test | Result | Decision |
|---|---|---|---|---|---|
| P001 | 2026-12-14 | Bring-up: main 4eb5d29 builds for sm_61 with CUDA 12.9 on the P40 host and the existing single-card path (`ref-forward --gpu`, v0: experts streamed from host) runs Q6 on one P40. | `bench/p40/smoke.sh`, 16 fixed ids, Q6 trunk + PLE shard; ISA audit. | Builds; 0 VEX/EVEX. Runs: 2.40 GiB resident, peak 3.2 GiB VRAM / 9.7 GiB RAM, 0.66–4.0 s per position (cache warming). **Timings unverified:** the clock was 1303 MHz, not the pin (driver reinstall reset it). Package `bench/runs/p40-p001-smoke-20261214`. | Pass as bring-up only. The v0 path is a reference, not a candidate: the fast engine is two-card only. |
