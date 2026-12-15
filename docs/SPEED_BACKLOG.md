# Prompt-speed backlog: what is left after the quick winners

The quick winners (`WM_GR_UPC`, `WM_MMQ_DUAL`, `WM_MOE_DP2`; ledger PS-1, PS-2, PS-5) are tested with [prompts/p5000-speed.md](prompts/p5000-speed.md). Nothing here is needed for that test. This page keeps the other ideas, in two parts: **Pascal** (2x Quadro P5000, sm_61) and **RTX** (2x RTX 6000, sm_75, tensor cores). They need judgement; they are not a checklist.

Where the time goes (P5000, 8K prompt, split mode, GPU kernels of both cards, `bench/runs/pp10`): dense GEMMs with SwiGLU 4,176 ms, GatedResidual up + combine 1,592, expert gate/up 2,294, expert down 1,572, GDN recurrence 804, GatedResidual norm 479, inject 196, expert combine 188; all kernels 14,137.

Gains below are estimates unless a run is named. Check `EXPERIMENTS.md` for what was already rejected before starting; the last section lists it for this area.

## Part A: Pascal (branch `p5k-speed`)

| ID | Idea | Code | Evidence so far | Next step | Pass mark |
|---|---|---|---|---|---|
| PS-4 | **Smaller loop code.** The hot loops are 8–18 KB of machine code (`bench/kern/sass_loops.py`). If GP104's first instruction cache is about 8 KB (from memory, not verified), every pass refetches them. `WM_ROLL=1` runs the two blocks of a K step as a loop: half the code. | done, opt-in, bitwise | RTX 6000: no gain, as expected from its larger cache. Says nothing about Pascal | 1. `bench/kern/icache.cu` (build line in its header): does the issue rate drop between 6 and 12 KB? 2. `ps.sh kernels` already times `WM_ROLL=1` and picks it for the engine if it helps by 1.5% | kernel time −3%, then `ps.sh engine` |
| PS-7 | **One activation plane for early prompt rows.** `WM_ACT_PREFILL_TAIL=N`: chunks that end N or more rows before the prompt's end run int8, the rest split / x2f. Recovers most of the remaining gap to int8 on long prompts. **Changes the output.** | done, opt-in; L0: early chunks are the int8 default's bit for bit, mixed-up planes are reported | none on quality | KL against exact as in `bench/prec/pp15.sh`, arms: split, tail 2048, tail 0 (int8 prompt), x2f; fixtures src-8k, src-32k, prose-24k, json-24k. Do it after the quick winners: they shrink the gap it would close | KL at most +5% against split (interval), prompt speed at least +3% |
| PS-8 | **Expert gate/up: decode a weight row once for more pairs.** It is the largest single kernel (16%); about 20% of its instructions decode Q6_K, once per tile of 8 pairs. Keep the partial sums of 32 pairs in shared memory between K blocks, so one decode serves 32 pairs. | not written | instruction counts only (207 of 1,035 per K block are integer decode and addressing). Reducing the four partial sums of a row per block (needed for the memory) changes the order of float additions: not bitwise | prototype in `bench/kern/moe_bench.cu` on a dumped call | gate/up −10%, error against f32 no larger than today's |
| PS-6 | **Inject dot products inside the GatedResidual norm.** `gr_inj_rows_k` reads back the planes that `gr_norm_rows_k` just wrote. | not written | 196 ms in total; at most about 1% of the prompt | only if the quick winners are in and this is next in the profile | bitwise, −100 ms |
| PS-9 | **Tile constants for the P5000.** `DUAL_COST` and `mmq_dual_for` (`kernels/dual.cuh`) hold RTX 6000 measurements. | one line each | `ps.sh kernels` writes `hint:` lines where they choose wrongly | take the hints from `bench/runs/ps/kernels/verdict.txt`, edit, run it again | no hint above 3% |

## Part B: RTX (2x RTX 6000; its own branch on top of `p5k-speed`, kernels gated by `tc_on()`)

Production there runs int8 on tensor cores. The two-plane modes (x2, x2f, split) bypass tensor cores today, so they cost much more than on Pascal.

| ID | Idea | Code | Evidence so far | Next step | Pass mark |
|---|---|---|---|---|---|
| TS-0 | **The Pascal kernels help the two-plane modes on RTX too.** | done (`WM_PS=1` with `WM_ACT=x2f` or split) | `bench/runs/ps-rtx6000/verdict.txt` (sm_61 build): kernel time for `WM_PS=1` x0.89 in split, x0.88 in x2f (mean of 1024 and 512 rows) | engine A/B when production is off (`ps.sh engine split`; the paths in its header need this host's values) | as PS-1 |
| TS-1 | **GatedResidual up + combine fused, on tensor cores.** The combine step is the same DRAM round trip PS-1 removes. Useful for today's int8 production. | not written | DP4A version on RTX: x0.46 of the DP4A pair. Not yet compared with the tensor-core pair | first time the DP4A fused kernel against `mmq_tc_k` + `gr_comb_rows_k` on an sm_75 build; then write the tensor-core one | bitwise, prompt +2% |
| TS-2 | **Two-plane GEMM and SwiGLU on tensor cores.** x2f: MMA over plane 1, shift the sums by 8, MMA over plane 2. x2: two sums, two scales. | not written | int8 tensor cores gave the RTX branch its prompt speed (T006) | `mmq_tc_k` with a MODE parameter, same float expressions as `mmq_x2f_k` MODE 0 / 2 | bitwise against the DP4A two-plane kernels; x2f prompt at most 1.15x int8's time |
| TS-3 | **Two-plane GatedResidual chunk on tensor cores**, with the fused combine. | not written | needs TS-1 and TS-2 | after both | as TS-2 |
| TS-4 | **Wide tile (32 rows per warp, T027) for two planes.** | not written | T027 halved shared-memory bytes per MMA for int8; that kernel is on the RTX production branch only | after TS-2 | dense GEMM −8% |

## Already rejected here: do not repeat without new evidence

Double-buffered shared tiles / one barrier per K step, K step 128, 1 or 3 blocks per SM, 128 / 512-thread blocks (Q6F-B2, Q6R); hardware int-to-float in the 4x4 GEMM; 128-row 4x4 tile (E098); R8 SwiGLU; tiles that hold more activations (PP-2: spills); split-K GatedResidual down (PP-10); SHFL register caches; expert tiles of 12 / 16 pairs or 4 rows per thread (Q6R).
