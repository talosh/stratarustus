# STATUS — branch `p40` — 2026-12-14: Q4 / Q5 streaming foundation built, not yet run on the P40

## Done

- P40 host synced with the P5000 host: driver 580.178.04, CUDA 12.9.86, rustc 1.99.0. Engine (main 4eb5d29) builds for
  sm_61; 0 AVX-class instructions.
- Test pin tool `bench/p40/pin_check.sh` (3615/1366 MHz); smoke harness `bench/p40/smoke.sh`.
- Q4, Q5 and Q6 trunks, shards and packs copied to the P40 host.
- P001: the single-card v0 path runs Q6 on the P40 (timings unverified: run was off the pin).
- llama-ctl on the P40 host cut to one planned profile, `strata-p40-96k` (not installed; state off).
- **Q4 / Q5 experts streamed from RAM on one card** ([PLAN.md](PLAN.md), P004–P007), written off the P40 host: ggml-exact
  decoders, `moe_qk` kernels for any Q4_K / Q5_K / Q6_K mix, tier planner and slot cache, RAM tier with a copy stream,
  `--expert-*` flags, `strata-wm expert-plan`. Results are bit-identical whatever the budgets. **No speed measured.**
  The published Q4 and Q5 trunks run and match wm-ref (P008, P009; both with the Q6 PLE shard). Their own PLE tables are
  IQ4_NL (Q4) and Q5_1 (Q5): the host lookup already decodes any type through `dequant_row`, bit-exact to ggml (P004),
  but neither has run yet.
- VRAM budget estimate: even Q4 is ~1.5–2 GB over a fully resident 96K + MTP budget (HANDOVER.md).

## Next actions (P40 host)

1. Pull, build, run the GPU tests and one streamed Q4 run: HANDOVER.md, "Streamed experts".
2. P002 (pinned timing of v0 and of the streamed path) and P003 (routing mass on real prompts -> expert profile).
3. Then PLAN.md, "Not in this foundation": overlap of hits and copies, fetch-ahead, int8 activations, the one-card H2 engine.

## Open owner decisions

- **Starting quant (Q4 or Q5) and the precision-tuning plan**, recorded as an amendment in docs/BRIEF.md (rule 1: the
  default never lowers quality; Q4/Q5 is below the brief's Q6/Q8/Ultra targets).
- **MTP at 96K on 24 GB:** about 1 GB of VRAM that would otherwise hold experts.

## Blockers

None. The streaming path has only run on an RTX 6000 (through the driver's translation of the sm_61 code).
