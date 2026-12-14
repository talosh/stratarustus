# STATUS — branch `p40` — 2026-12-14: parked after bring-up

## Done

- P40 host synced with the P5000 host: driver 580.178.04, CUDA 12.9.86, rustc 1.99.0. Engine (main 4eb5d29) builds for
  sm_61; 0 AVX-class instructions.
- Test pin tool `bench/p40/pin_check.sh` (3615/1366 MHz); smoke harness `bench/p40/smoke.sh`.
- Q4, Q5 and Q6 trunks, shards and packs copied to the P40 host.
- P001: the single-card v0 path runs Q6 on the P40 (timings unverified: run was off the pin).
- llama-ctl on the P40 host cut to one planned profile, `strata-p40-96k` (not installed; state off).
- VRAM budget estimate: even Q4 is ~1.5–2 GB over a fully resident 96K + MTP budget (HANDOVER.md).

## Next actions

P002 (v0 correctness + pinned timing), P003 (routing mass per budget), then the single-card design: HANDOVER.md, Next steps.

## Open owner decisions

- **Starting quant (Q4 or Q5) and the precision-tuning plan**, recorded as an amendment in docs/BRIEF.md (rule 1: the
  default never lowers quality; Q4/Q5 is below the brief's Q6/Q8/Ultra targets).
- **MTP at 96K on 24 GB:** about 1 GB of VRAM that would otherwise hold experts.

## Blockers

None; parked by the owner.
