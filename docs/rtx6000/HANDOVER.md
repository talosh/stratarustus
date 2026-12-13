# HANDOVER — RTX 6000 specifics

The general guide is `HANDOVER.md` at the top of the repository. This page holds only what the RTX 6000 (sm_75) work added.

## Build and run
- Fat binary: `WM_CUDA_ARCH=sm_61,sm_75 cargo build --release -p strata-wm`. Kernels are chosen at run time by compute
  capability (7.0 and up, or 7.5 and up for the tensor cores), so one binary serves both machines.
- Run with `WM_Q8_PLANES=1 WM_GRAPH=1`, as production does. The parallel graph branches (T009, T013) exist only with graphs.
- No NVLink; the cards exchange through pinned host memory. Do not enable PCIe peer copies without measuring: they were
  pathological on the P5000 machine.

## The P5000 keeps RC2's path (T024)
`kernels/cc.cuh` (`wm_cc`, `wm_turing`) and `cu::turing` / `cu::compute_capability` are the only places that tell the two
cards apart. On sm_61 every change below is off, so a P5000 runs RC2's kernels in RC2's order. The exception is the T022 (b)
race fix, which applies to every card: a second expert scratch for card 1's side stream (about 3 MB during a prompt).
- `bench/qual/pascal_code.py <RC2 binary> <binary>`: the sm_61 machine code of every RC2 kernel is unchanged.
- `WM_CC=61` runs the Pascal path on any card; `bench/qual/launch_compare.py` compares its launches with RC2's.
- A new Turing change goes behind `wm_turing` / `cu::turing`; both checks must still pass.

## Switches
Bitwise, all of them: output ids do not depend on any. "Force" turns a change on for a P5000 test.

| Switch | Default | Force | Change |
|---|---|---|---|
| `WM_TC=0` | on, sm_75 | - | T006/T007: INT8 tensor-core GEMMs of the prompt (dense and experts) |
| `WM_TC_WIDE=0` | on, sm_75 | - | T027: 32 weight rows per warp in the large dense GEMMs, above 128 tokens |
| `WM_Q8T_TU=0` | on, sm_70+ | - | T008: verify matvec grid and load-ahead |
| `WM_MOE_CONC=0` | on, sm_70+ | `=1` | T009: shared expert as a parallel graph branch |
| `WM_QFUSE=0` | on, sm_70+ | - | T012: activation quantise inside the matvec (`WM_QFUSE_W`: warps per CTA, 16) |
| `WM_QSA_CONC=0` | on, sm_70+ | `=1` | T013: QSA keys and selection as a parallel graph branch |
| `WM_ATTN_SCMP=0` | on, sm_70+ | `=1` | T014: 6 positions per thread in the prompt's attention scores |
| `WM_GDN_REC=0` | on, sm_70+ | `=1` | T015b: pipelined GDN recurrence |
| `WM_MOE_SORT=1` | on, sm_70+ | `=3` | T016: whole-card expert sort |
| `WM_GDN_CONV=0` | on, sm_70+ | `=1` | T017: GDN conv over 8 rows per CTA |
| `WM_PLE_ROWS=0` | on, sm_70+ | `=1` | T018: PLE rows of a half chunk in one pass |
| `WM_PF_XPIECES=1` | 4, sm_70+ | `=4` | T019: prompt exchange in pieces, uploads on their own stream; 1 = whole, one stream |
| `WM_PF_AHEAD=0` | on, sm_70+ | `=1` | T020: prompt staging by a worker, one chunk ahead |
| `WM_MTP_GRAPH=1` | **off** | `=1` | T005: graphed drafter passes; no gain measured |
| `WM_KV_STORAGE=paged` | auto | `=resident` | T023, sm_70+: past 64K, resident if the whole KV fits and leaves `WM_KV_RESERVE` MiB (4096) free per card |
| `WM_PREFILL_CHUNK=N` | 2048 | | T010: rows per prompt chunk, up to 8192 (sm_61: 2048); larger is not faster |

Worth one A/B session on a P5000 (untested guess, 5-15% of the prompt, little in decode): T014 and T015b fix thread-level
bottlenecks that are not Turing's alone; T018-T020 save host and transfer time. The rest needs Turing hardware or a
latency-bound decode.

Kernel scratch is per card and per stream slot (`set_side`). A new grow-on-demand buffer used by a kernel that can run on
the side stream needs both slots.

## Measuring
- Prompt and decode, 8K–128K: `BIN=<binary> bench/ctx/sweep.sh <run dir> 400 greedy,mtp <fixtures>`; alternate the two
  binaries and repeat. GPU clocks move by 10–20% between short runs, so in kernel benches compare only ratios taken in the
  same process.
- Kernel benches: `bench/kern/{tc,vt,qf,sc,gdn}_bench.cu`; each prints time and a bitwise comparison with the old kernel.
- Where the prompt goes: `nsys profile -t cuda --cuda-graph-trace=node`, export to sqlite, then `bench/m5/nsys_phase.py`
  (kernels) and `bench/m5/nsys_prompt_idle.py` (idle gaps by neighbouring kernels, copy rates).
- `WM_PF_TIME=1` prints host time per chunk.

## Gates before a commit
1. `WM_GPU_TESTS=1 cargo test --release -p wm-cuda`, `strata-wm window-test`, `tools/check_isa.sh <binary>`.
2. Greedy ids == MTP ids at 8K and 32K, and == the previous commit.
3. Determinism, for anything that touches streams, events or scratch: `bench/qual/determinism.sh <binary> <8K tokens> 20`.
   All hashes must equal each other and RC2's (eb830047 on the 8K fixture). Equal ids are not enough (T022).
4. `bench/qual/pascal_code.py` and `launch_compare.py` (T024).
5. `bench/qual/serve_turns.py` when state that lives between requests changes.
6. A change that is not bitwise: `bench/qual/kl_paired.py`, with the threshold written down first. `WM_ACT=f32` runs the
   prompt through windows, not chunks, so it never exercises a chunk kernel; it is a reference only.
