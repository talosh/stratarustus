# STATUS — branch `rtx6000` (2x Quadro RTX 6000) — 2026-12-10

Scope and protocol: docs/RTX6000_PLAN.md. Ledger: docs/rtx6000/EXPERIMENTS.md. Two sessions work this branch on the RTX 6000
host: **T0/T2/T4 session** (this file's owner; clone `/nvme/stratarustus`, IDs T001–T099) and **T1 session** (Q8 resident;
worktree on branch `rtx6000-t1`, IDs T1xx, merged into `rtx6000`). Every GPU command on the host runs under
`flock /nvme/stratarustus-data/gpu.lock` (both sessions).

## Done
- **T0 bring-up (T001): the main-branch engine is correct on sm_75 unchanged.** L0 20/20; window-test 60/60 bitwise + rollback;
  plain greedy ids on the 3 L4 prompts bit-identical to the P5000 hashes; L5 (MTP == plain); KL vs wm-ref default 5.178e-3,
  `WM_ACT=f32` 4.371e-13 (P5000 values). Fat-binary build `WM_CUDA_ARCH=sm_61,sm_75` works.
- **T002 baseline (emitted t/s, 512 new, code1 / json / prose):** plain 135.8 / 133.5 / 134.6 (1.77x P5000); MTP 156.3 / 168.2 /
  151.0 (only 1.36–1.41x P5000); f32 + MTP 142.3 / 147.5 / 124.0. TTFT 1.38–1.42x faster than P5000.
- **T003 profile:** single tokens (graphed) keep the GPUs 85% busy; MTP decode only 31–35%: eager verify windows and drafter
  passes are launch-bound on the Westmere host once the GPU is 2x faster.
- **T004 graphed windows (default with `WM_GRAPH=1`, `WM_WIN_GRAPH=0` reverts): MTP emitted t/s 187.2 / 193.1 / 176.2 (+15%),
  bit-identical**, ids equal to the P5000 hashes. GDN bank commit is a device copy (fixed live buffers), so the single-token
  graph also survives windows now.
- T005 (graphed drafter passes): no gain (0.0%), reverted. T006 step 1: the DP4A T-row dense kernels are bandwidth-bound at
  T <= 4 and only mildly compute-bound at T = 8, so exact INT8 tensor cores could save at most ~2% (verify) / ~5% (prompt
  windows); not built.

## Current best (2x RTX 6000, Q6, greedy, 512 new)
`WM_Q8_PLANES=1 WM_GRAPH=1 strata-wm generate --gpus 0,1 --tp` (MTP default): **187.2 / 193.1 / 176.2 emitted t/s**
(code1 / json / prose; `bench/runs/t6k-t004-*`). Plain decode 7.4 ms/token (135 t/s).

## NEXT (paused 2026-12-10 by the owner: GPUs handed to another session)
1. T007: profile a graphed T = 4 window vs T = 1 per kernel to find where the extra ~6.4 ms goes (routed experts per row, GDN,
   GatedResidual, attention, PLE); then T2 retuning of those kernels by compute capability.
2. T006 step 2: raw IMMA capability on sm_75 (only matters if prompt windows grow beyond 8 rows).
3. Capture all window graphs when the state is created (capture cost out of TTFT and short runs).
4. T4: `WM_ACT=f32` cost on sm_75 after the above.

## BLOCKED
- Nothing.

## QUESTIONS FOR THE LEAD
- T004 is portable and bitwise: merge into main after the P5000 check (window-test with `WM_GRAPH=1`, ids on the 3 L4 prompts)?
  On P5000 the windows were GPU-bound, so expect a smaller gain there.
