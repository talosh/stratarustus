# STATUS — branch `rtx6000` (2x Quadro RTX 6000) — 2026-12-10

Scope and protocol: docs/RTX6000_PLAN.md. Current block: T0 (docs/rtx6000/TASKS.md). Ledger: docs/rtx6000/EXPERIMENTS.md.

## Done
- Branch merged with origin/main (E089 head). Release build with `WM_CUDA_ARCH=sm_75` (CUDA 12.9): builds, `tools/check_isa.sh` 0 AVX.
- Tooling (T001): fat binary via `WM_CUDA_ARCH=sm_61,sm_75` (one `-gencode` per arch; a single value still passes
  `-arch=<value>`, so the default sm_61 build command line is unchanged); `build.rs` reruns on `WM_CUDA_ARCH` / `CUDA_HOME`;
  `bench/m5/ab.py` records GPU names and the binary's cubin archs.

## In progress
- Waiting for the model copy to finish (Q6 trunk, Q8 trunk, `mtp-rt/`, oracle dumps) before loading models.

## NEXT
1. T0 correctness on sm_75: window-test, L5 ids on the 3 L4 prompts, KL vs wm-ref (default, `WM_ACT=f32`).
2. T0 speed: ab.py plain vs MTP (and f32), nsys profile of default decode.
3. T1: Q8 fully resident (Q8_0 experts, BF16 dense at file precision).

## BLOCKED
- Model files and oracle dumps still copying.

## QUESTIONS FOR THE LEAD
- None yet.
