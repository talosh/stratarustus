# HANDOVER — RTX 6000 specifics

The general guide is `HANDOVER.md` at the top of the repository. This page holds only what the RTX 6000 (sm_75) work added.

## Build and run
- Fat binary: `WM_CUDA_ARCH=sm_61,sm_75 cargo build --release -p strata-wm`. Kernels are chosen at run time by compute
  capability (7.0 and up, or 7.5 and up for the tensor cores), so one binary serves both machines.
- Run with `WM_Q8_PLANES=1 WM_GRAPH=1`, as production does. The parallel graph branches (T009, T013) exist only with graphs.
- NVLink (T048): where both cards report peer access with native atomics, the exchanges are peer writes (`[nvlink]` line at
  start); else pinned host memory. Never enable peer access on the P5000 machine: over its PCIe it was about 2000x slower.
  Check the link: `nvidia-smi nvlink -s` / `-e`, `bench/kern/nvlink_bench.cu`.
- Speed A/B and output identity over the serve protocol: `bench/serve/engine_ab.py`; a background job beside the
  foreground: `bench/serve/bgspec_interleave.py`.

## Which card runs what
`kernels/cc.cuh` (`wm_cc`, `wm_turing`, `wm_on`) and `cu::turing` / `cu::on` / `cu::compute_capability` are the only places that
tell the cards apart. The P5000 path is the default. Changes that were measured to gain on the P5000 too (S2P-1, S2P-2 in
EXPERIMENTS.md at the root: T014–T020, T023) are on for every card; what only gains on Turing stays behind `wm_turing` or the
tensor-core check. `WM_CC=61` runs the Pascal path on any card; the draft hash must be the same both ways.

## Switches
Bitwise unless the row says otherwise: output ids do not depend on them. "Force" turns a change on for a P5000 test.

| Switch | Default | Force | Change |
|---|---|---|---|
| `WM_TC=0` | on, sm_75 | - | T006/T007: INT8 tensor-core GEMMs of the prompt (dense and experts) |
| `WM_TC_WIDE=0` | on, sm_75 | - | T027: 32 weight rows per warp in the large dense GEMMs, above 128 tokens |
| `WM_TC_LATE=0` | on, sm_75 | - | T092: the expert gate/up kernel asks for its next weight block late: no register spills |
| `WM_TC_FINE=0` | on, sm_75 | - | T096: GatedResidual down in small tiles, up to 576 tokens |
| `WM_GEMM_FILL=0` | on, sm_75 | `=1` | T095/T099: router (and other f32) GEMMs take the smallest tile that still runs as one wave of blocks |
| `WM_QSA_FILL=0` | on, sm_75 | `=1` | T100: the same for the indexer projections, with the router's kernel design |
| `WM_GDN_KEEP=0` | on, sm_75 | `=1` | T098: GDN recurrence with 2 warps per column set, k kept in registers |
| `WM_Q8T_TU=0` | on, sm_70+ | - | T008: verify matvec grid and load-ahead |
| `WM_MOE_CONC=0` | on, sm_70+ | `=1` | T009: shared expert as a parallel graph branch |
| `WM_QFUSE=0` | on, sm_70+ | - | T012: activation quantise inside the matvec (`WM_QFUSE_W`: warps per CTA, 16) |
| `WM_QSA_CONC=0` | on, sm_70+ | `=1` | T013: QSA keys and selection as a parallel graph branch |
| `WM_ATTN_SCMP=0` | on, all | - | T014: 6 positions per thread in the prompt's attention scores |
| `WM_GDN_REC=0` | on, all | - | T015b: pipelined GDN recurrence |
| `WM_MOE_SORT=1` | on, all | - | T016: whole-card expert sort |
| `WM_GDN_CONV=0` | on, all | - | T017: GDN conv over 8 rows per CTA |
| `WM_PLE_ROWS=0` | on, all | - | T018: PLE rows of a half chunk in one pass |
| `WM_PF_XPIECES=1` | 4, all | - | T019: prompt exchange in pieces, uploads on their own stream; 1 = whole, one stream |
| `WM_PF_AHEAD=0` | on, all | - | T020: prompt staging by a worker, one chunk ahead |
| `WM_MTP_GRAPH=1` | **off** | `=1` | T005 / T107: drafter passes replayed as CUDA graphs, sampled ones too (`WM_MTP_GRAPH_TOPK=0`: greedy only); no gain alone |
| `WM_MTP_PEER=0` | on, sm_70+ with NVLink | - | T108: the drafter's hand-overs between the cards written straight over NVLink |
| `WM_KV_STORAGE=paged` | auto | `=resident` | T023, all: past 64K, resident if the whole KV fits and leaves `WM_KV_RESERVE` MiB (4096) free per card |
| `WM_GR_FUSE=0` | on, sm_70+ | `=1` | T032: GatedResidual of 1–4 rows in two launches |
| `WM_GDN_WIN=0` | on, sm_70+ | `=1` | T038: the recurrent core of a window in one pass, rollback by replay |
| `WM_AR_PUT=0` | on, sm_70+ | `=1` | T040: a window's expert block writes its own exchange slot |
| `WM_MTP_DEPTH=3` | 5 on sm_70+, 3 on Pascal | `=N` | T041: drafts per window |
| `WM_MV_AHEAD=1` | **off** | `=1` | T039: router loads issued ahead; +0.1% |
| `WM_PRE_ROWS=0` | on, sm_75+ | `=1` | T031: window rows gathered while the drafter runs; +0.7% on replies |
| `WM_QSA_V3=0` | on, sm_75+ | `=1` | T104: decode selection chain rebuilt, up to 8 rows (AQ11, `WM_QSA_V3_ROWS`; `1s`: with separate projection launches) |
| `WM_ATTN_V3=0` | on, sm_75+ | `=1` | T106: attention scores and value sums over the selected positions rebuilt; also in the drafter |
| `WM_MTP_RULE=0` | on, sm_70+ | `=1` | T110: fitted stop rule for drawn drafts, up to 7. Off as soon as `WM_MTP_MIN_S` or a request's `mtp_min` is set; other texts per seed than the plain cut |
| `WM_MIX_PUT=0` | on, sm_70+ with NVLink | - | T111: a mixer's output projection fills the exchange slot itself |
| `WM_GDN_LAZY=0` | on, sm_70+ | `=1` | T112: a window applies the kept rows of the one before while it reads the recurrent state |
| `WM_MOE_JOIN=0` | on, sm_70+ | `=1` | T113: the experts' last kernel adds the shared expert and, over NVLink, fills the exchange slot |
| `WM_XSPIN=0` | 2, NVLink | - | T115 / T118: a window's exchanges without events, the reader waits for the values (`1`: not inside the output projection). A wait that runs out (4 s) fails the request, and the process goes back to events |
| `WM_GR_SPLIT=0` | on, sm_70+ with NVLink | - | T119: each card computes half of a window's GatedResiduals; needs `WM_XSPIN` |
| `WM_MOE_REG=0` | on, sm_75+ | `=1` | T122: a window's expert kernels keep x in registers and walk through the weight rows, one 512-thread block per SM |
| `WM_MOE_CHAIN=0` | on, sm_75+ | `=1` | T124: a window's expert block as three launches in a row, no graph branch; needs `WM_MOE_JOIN` and (for the shared expert on idle SMs) `WM_MOE_REG` |
| `WM_MTP_FUSE=0` | on, sm_70+ | `=1` | T125: about 25 fewer launches and copies per drafter pass |
| `WM_ROUTER_BF16=1` | **off** | `=1` | T105: router weights kept as BF16 when that is exact; no speed gain, -40 MiB per card |
| `WM_SPEC_DUMP=<file>` | **off** | - | T102, debugging: draft and model distributions of every verify window, one JSON line each (holds token ids of the reply) |
| `WM_SHORT_ROWS=0` | 40 (32 with NVLink), all | `=N` | T028, AQ6: prompt pieces up to N tokens through decode's windows (not bitwise: decode's rounding) |
| `WM_PF_ONE=0` | 1536 with NVLink, else 0 | `=N` | AQ6: a prompt chunk of up to N rows runs in one piece instead of two halves |
| `WM_PF_GRSPLIT=0` | on with NVLink | - | AQ12: a prompt's GatedResiduals split by rows between the cards (pieces of 128 rows and more) |
| `WM_CK_LATE=0` | on, sm_70+ | - | AQ10: an answer's checkpoint goes to RAM behind its first token |
| `WM_PF_SMALL=0` | 1024 with NVLink, else 0 | `=N` | AQ9: the scratch of prompts of up to N rows stays for the next one while 1.5 GiB are free |
| `WM_PF_PARTS=0` | on, sm_70+ | - | AQ8: a job's prompt waits between layers; `WM_BG_LONG` (16384, at most 4,096 rows are used): rows per chunk, 0: slices as before |
| `WM_COPY=0` | on, sm_70+ | request key `copy=0/1` | AQ3: drafts copied from the text where it repeats |
| `WM_BG_JOINT=0` | on, sm_70+ | - | AQ4: a job that writes shares the reply's windows |
| `WM_PLE_WARM=0` | on, all | - | AQ7: the n-gram table is read into memory from READY on, where it fits |
| `WM_TAIL_WIN=0` | on, all | - | T028c: the prompt's last tokens and the first answer token in one window |
| `WM_CK_PIN=0` | on, all | - | T028b: checkpoints in reused pinned memory |
| `WM_STATE_KEEP=0` | on, all | - | T029: a new conversation empties the state in place |
| `WM_TOPK_PIN=0` | on, all | - | T034: sampled read-back behind the head, through pinned memory |
| `WM_SPEC_SAMPLE=0` | T >= 0.95, all | `=1` | T035/T036: drafts drawn from the drafter's distribution (`WM_MTP_MIN_S` 0.9: their chain cut); same distribution, other text per seed |
| `WM_PREFILL_CHUNK=N` | 4096 on sm_70+ with room, else 2048 | | T049: rows per prompt chunk, up to 8192 (sm_61: 2048) |
| `WM_BG_SPEC=0` | on, sm_70+ | `=1` | T050: background generation drafts and verifies like the foreground's |
| `WM_NVLINK=0` | on where peer access has native atomics | - | T048: exchanges go straight into the other card's memory over NVLink |
| `WM_TIGHT=1` / `0` | auto: on for Pascal and for cards of 20 GiB or less, **off on the 24 GB RTX 6000** | `=1` | T068 (SC144-11 from the P5000 line): background jobs may demote the foreground's KV mid-reply (`WM_BG_FG_DEMOTE`), reserve = `WM_BG_MIN_FREE_MB` + 64 MiB kept `WM_BG_RESERVE_HOLD_S` (120) s after a generation job, `WM_PARK_SLOTS` 2 and the conversation a parked one replaces is parked in turn. Each part has its own override |
| `WM_SMS=48` | the card's | - | tests: every launch laid out as on a card with fewer SMs (48: Quadro RTX 5000), for the results, not the speed |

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
1. `WM_GPU_TESTS=1 cargo test --release -p wm-cuda`, `strata-wm window-test`, `tools/check_isa.sh <binary>`. The window test again as on the other machine (2x Quadro
   RTX 5000 without a bridge): `WM_NVLINK=0 WM_SMS=48`, results and times (T127).
2. Greedy ids == MTP ids at 8K and 32K, and == the previous commit.
3. Determinism, for anything that touches streams, events or scratch: `bench/qual/determinism.sh <binary> <8K tokens> 20`.
   All hashes must equal each other and the production binary's (34ecde31 71352af9 on the 8K fixture, 2026-12-23; RC2's was eb830047). Equal ids are not enough (T022).
4. `bench/qual/pascal_code.py` and `launch_compare.py` (T024).
5. `bench/qual/serve_turns.py` when state that lives between requests changes.
6. A change that is not bitwise: `bench/qual/kl_paired.py`, with the threshold written down first. `WM_ACT=f32` runs the
   prompt through windows, not chunks, so it never exercises a chunk kernel; it is a reference only.
