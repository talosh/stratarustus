# STATUS — branch `seamless-rtx` (2x Quadro RTX 6000) — 2026-12-24

Ledger: `docs/rtx6000/EXPERIMENTS.md` (T047–T127). Switches and gates: `docs/rtx6000/HANDOVER.md`.

## 2026-12-24: faster replies (T102–T127)

**Installed in production 2026-12-24 08:49 UTC**: strata-wm f76ecbef, a633ce4 without 5d8d15f, built for sm_75 only (`WM_CUDA_ARCH=sm_75`). Gate: `bench/runs/t6k-moe/gate.txt`;
afterwards on :8080 pictures 10 of 10, live text, unload, load and embeddings. Rollback: copy `bin/strata-wm.seamless-rtx-398c176` over `bin/strata-wm` and
`VERSION.seamless-rtx-398c176` over `VERSION`, then `sudo llama-ctl restart`. The service was left off, as it was found.

The whole engine profiled, production use included, then the ranked ideas worked through: **`docs/rtx6000/SPEED_SURVEY.md`** (time budget, ideas with their results, what was dropped).
Sampled replies against the engine before (398c176), 256 tokens, n = 24 each, separate processes a b b a (`bench/runs/t6k-moe/`):

| Context | empty | 35K | 110K |
|---|---|---|---|
| Reply t/s, before → now | 265.2 → 306.8 (**+21%**) | 236.8 → 282.6 (**+19%**) | 224.1 → 276.3 (**+21%**) |

Prompts unchanged (8K to 64K: +0.1 to +0.7%, `engine-ab.txt`). Everything but the stop rule gives the same tokens as before; the rule (T110) works from temperature 0.95 up and gives
other texts for a fixed seed, from the same distribution. With the old rule, so with the same tokens: +18% empty, +23% at 35K, +22% at 110K
(`same-ab-*.txt`, `prod-ab-35k.txt`).

- **DFlash2 as the drafter (T109): dropped.** On our replies its first draft is kept 67–71% of the time, the MTP head's 73–77%; with the best rule for each, +0.8 to +5.8% by
  calculation, half of which the new stop rule gives alone. Again if a checkpoint keeps as many first drafts, or a pass takes 0.4 ms or less.
- **Open, each about +1% or less by estimate:** draft token picked on the card, a 4-bit shortlist for the draft head (`SPEED_SURVEY.md`, ideas 6 and 7).
- **The other machine now has two Quadro RTX 5000 without a bridge (T127).** The new kernels are on there after its next update. In that layout the first version was 2–4 times
  slower, now it is faster than before; its speed on those cards is not measured (`docs/SPEED_BACKLOG.md`, first section).
- **Not installed here:** the other machine's compaction and out-of-memory fixes (5d8d15f, 13983c4; engine and API server), which are in this branch. The owner chose on 2026-12-24
  not to test and install the first of them here: ask before an install brings them in.

## 2026-12-23 evening: launches that leave the card idle (T030, T091–T100)

**In production from 2026-12-23 23:33 to 2026-12-24 08:49 UTC** (398c176, strata-wm dc76b1a9; with it the merged engine of T090). Prompted by VectorWare's "Beating optimized CUDA with ordinary Rust". Its compiler fits neither of our cards; two
of its principles applied to our CUDA kernels: every lane busy, and more work per read. `bench/m5/nsys_fill.py` lists the launches with too few
blocks: 22% of the kernel time of a 32K prompt, far more of a short one (a 256-token prompt ran the router on 5 of 72 SMs).

| Prompt tokens | 256 | 512 | 1024 | 1536 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|---|
| Prompt t/s, switches off → on (one process, interleaved) | 1570 → 1901 | 2346 → 2709 | 3168 → 3430 | 3235 → 3599 | 3408 → 3457 | 3736 → 3877 | 3843 → 3998 |
| Gain ± standard error | 22.7 ± 1.2% | 16.2 ± 0.7% | 8.6 ± 0.5% | 11.4 ± 2.2% | 2.6 ± 0.9% | 3.6 ± 1.6% | 4.0 ± 0.8% |

Against the production binary (`engine_ab.py`, p n n p, identical output): 8K 3544 → 3704 (+4.5%), 32K 4050 → 4184 (+3.3%), 64K 3948 → 4081 (+3.4%) t/s;
decode within 1%. Run package: `bench/runs/t6k-fill/`.

Five switches, all bitwise, on from sm_75 (`HANDOVER.md`): `WM_GEMM_FILL`, `WM_QSA_FILL`, `WM_GDN_KEEP`, `WM_TC_LATE`, `WM_TC_FINE`. Pascal machine code
unchanged (`pascal_code.py`: 789 kernels identical, 0 changed). Decode does not use these kernels.

- **The cards run at their 260 W limit during prompts** (`clocks_throttle_reasons` 0x4, 1860 → 1620 MHz over a minute), so a kernel's gain only partly
  reaches the prompt. Next gains must save energy (reads, conversions), not only time.
- **Next, by size (a guess from the profile, nothing measured):** the GDN recurrence is still 9.9% of a 2048-token prompt, on 64 blocks of 2 warps. Two prompt
  chunks in flight, one layer apart, would run other kernels beside it; needs a second set of prompt buffers.
- For the P5000: PS-10 to PS-12 in `docs/SPEED_BACKLOG.md`.
- **Rust for GPU kernels (T101, `docs/RUST_GPU.md`):** rustc nightly, cuda-oxide and Rust-CUDA all build our kernels for `sm_75`, bitwise and as fast as nvcc on full
  launches. No speed to win, so the kernels stay CUDA C++.
- **Gate before installing** (old engine f83a3dd against this binary): `vision_text_ab.py --vision` 475 / 475 lines, `feed_ab.py` 235 / 235 lines, `rust_real_gate.py --pictures`
  39 / 40 cases equal; the 40th (`picture-tool-result-broken`) has a Python object address in its prompt and differs between two calls on the same engine too. **After installing**, on :8080:
  `vision_test.py` 10 / 10, `rust_routes_live.py` (live text, unload, load), embeddings, NVLink line. Then `llama-ctl use off`, as it was found.

## 2026-12-22 overnight (T056–T067)

**Deployed (see the last paragraph for the time):**
- **EM7 (T058).** The P5000 line's CPU embedding service, ported (commit 4ed9a2b): embeddings run on the CPU by default
  (6 threads, nice 10); the GPU backend is opt-in (`backend="cuda"`). While eight 430-token embedding batches ran back to back, decode at 30K
  context was 254–256 t/s on the CPU backend (-0.4%, noise) against 156–159 t/s on the GPU backend (**-39%**); batch 1.79 s against 0.03 s. Vectors
  agree with the GPU's to 1-cos <= 3.8e-13.
- **Background jobs on sm_70+ (T064–T066, `serve_bg.rs`).** While the foreground decodes, a job (compaction prefill) is fed in 512-row slices
  instead of 8-row windows (4.2x the rows per unit of decode loss: 5632 against 1328 rows during one long reply, same -25% decode tax). Two things
  make that safe for short replies: the share accounting carries the background's overshoot into the next request (`WM_BG_CARRY`), and
  the idle slice right after a request is a ramp of 8-row windows for 0.3 s, then 512 rows, then 1024 rows after 5 s of quiet (`WM_BG_RAMP`).
  14 short resumed replies with a job queued: -33.0% against alone with the old windows, **-18.9%** now; first-token wait 241 -> 26 ms; idle job 2234 -> 2548 t/s.
  Soak (4 x 20 min, a b b a, T067): compaction time, recall and failures equal; decode during compaction median 205 -> 210 / 241 t/s; the price is the
  slowest 10% of decode at 94 t/s instead of 136 (the slice pauses, up to ~250 ms between tokens; a voice stream would hear it).
  Revert only this: `WM_BG_WIN_ROWS=8 WM_BG_CHUNK=128 WM_BG_CARRY=0 WM_BG_RAMP=0` in `bin/run.sh`. Pascal is unchanged (`after_pascal()` gate).
- Output identical to the previous production binary (`engine_ab`, sc165-final-ab; speed -0.1 to -0.8%, within noise).

**Option for the 16 GB Turing machine (T068, SC144-11 from the P5000 line): `WM_TIGHT`.** Background jobs may demote the reply's KV
mid-reply, the reserve gets 64 MiB of slack and is held 120 s after a summary job, two conversations are parked. Auto: on for Pascal
and for cards of 20 GiB or less, **off here** (24 GB: the whole KV fits resident, so there is nothing to demote). Checked with paged KV
(what a 16 GB card does): the job that was refused ran, the reply identical to the reference; A and B both resume after parking (9730 / 8524, one slot: 9730 / 0).
Default behaviour identical to production. Branch `seamless-rtx-sc1411`. Overrides: `WM_TIGHT`, `WM_BG_FG_DEMOTE`, `WM_BG_RESERVE_MB`, `WM_BG_RESERVE_HOLD_S`, `WM_PARK_SLOTS`.
16 GB emulation (T070, `bench/serve/vram_stub.py`): the engine fits 15.9 GB cards, the **vision reader must be elastic**
(`STRATA_VISION_ELASTIC=true`; resident it takes 1.2 GB and the engine dies of OOM), a background session needs 492 MiB there (`WM_TIGHT`
sets `WM_BG_MIN_FREE_MB` to it; at 1536 every compaction was refused). A long-context soak under the stub is still to run.
Bring-up on the new machine: look for `[bg] WM_TIGHT on (15 GiB per card ...)` in the engine log, then run `bench/serve/midreply_demote_test.py` and `park2_test.py` there.

**P5000 line:** the memory-loss fix (T052) is on branch `seamless-mem-t052` (`docs/SEAMLESS_MEMORY_FIX.md` there).

**Rejected / explained:** idle slices of 2048 / 4096 rows (job +50–58% t/s but an arriving request waits 600 / 1100 ms, T059); `WM_BG_CHUNK` has no effect
while the foreground decodes (T060, the job goes through windows); longer windows (T061); keeping the prompt-pass buffers (`WM_PF_KEEP`, 5–35 ms per call, ~1 GB per card, T063);
GPU memory clock (cannot be raised on this card, T056); `performance` governor (helps only decode with logprobs, T057; set at runtime, lost on reboot).

**What the real production logs said** (2026-12-20 11:54 → 12-21 06:52, the old build): 22 compactions (median job 93 s, max 634); decode 173 t/s with no job,
~105 while one runs (-38%); 82 big fresh re-reads (3.3M tokens, ~900 s) that the SC144 port already removed (0 in every soak since). **110 replies a day
ended with "reached max tokens while still thinking" (requests with max_tokens 100–300 and thinking on): proposal, not done** — give `reasoning_budget()`
in `serve/server.py` an automatic budget of about half of `max_tokens` when the client sets none.

**Server cost per request (T069, both lines):** the hash chain of the history is taken over from the last request (75 MB / 28k messages: next
request 0.11 s, was 2.7 s+), and the `strata_base` protocol lets the client send only what follows the compacted part
(`docs/SEAMLESS_BASE_PROTOCOL.md`, prompt for chatus `docs/prompts/chatus-seamless-base.md`). Offline 71 tests; staging end to end under the stub. **Not deployed to
production** (the owner asked for the branches): `tools/seamless/server/seamless.py`, `seamless_memory.md`, and `patch -p1 < server-seamless-base.patch` in `terminal/`.
**One tree for both machines (2026-12-23, T090):** `seamless` and `seamless-rtx` hold the same commit; the card decides the path at start (`HANDOVER.md`, first section). Results: T090.
**Rust server (`docs/RUST_SERVER.md`; T071-T089): every route and setting the Python server has for this engine**, refused at the start where it is another engine's. On the final
binary with the real engine (T089): 38 / 39 gate cases equal (the 39th holds a Python object address), chatus's `bench_context` passes, live routes equal in kind, 20 min agent soak
199 / 199 turns, recall 32 / 32, 15 compactions, none failed. First token of a warm follow-up 69-85 ms against 79-141 ms (32K-100K), decode equal. 66 MB chat: 0.23 s a turn (Python 2.62 s).
**In production here since 2026-12-23 12:53 UTC** (strata-api c51152bd; engine: first section). Back to Python: `tools/serve/cutover.sh disable; llama-ctl use 144k q6`.
The merged engine is not installed here: same output and speed, so nothing to gain yet but the embedding review fixes.
Switch: `tools/serve/cutover.sh install | enable | disable | uninstall | status`, then `llama-ctl use 144k q6`.

**Open:** (1) governor `performance` should survive a reboot (a service or boot setting: ask the owner); (2) HTTP-level response time under both governors;
(3) the new background slices have not seen real traffic; (5) the 2nd governor round (T057), one unexplained 4.5 min process.

**BUILD NOTE:** the default build covers both cards since 2026-12-23. Never set `WM_CUDA_ARCH=sm_61` here (such a build computes
garbage on Turing cards). Check any new binary with `engine_ab.py` (must say IDENTICAL).

## 2026-12-21 (production before the overnight work)

Ledger: `docs/rtx6000/EXPERIMENTS.md` (T047–T055). Switches and gates: `docs/rtx6000/HANDOVER.md`.

**In production since 2026-12-21 06:53 UTC** (off 07:00–07:58 for the T053–T055 screens, then the same build restored) (`/nvme/stratarustus-prod`, unit `stratarustus@144k`): `seamless-rtx-nvlink`
7b06fff, with START 65536 / RETAIN 12288 at 144k (T051, set in `bin/run.sh`) and the memory fix (T052). Checked there:
health, text, code (drafter), picture, seamless header and settings, live feed, NVLink line in the log.
Replaced files are kept as `*.pre-20261221`. To roll back:

    P=/nvme/stratarustus-prod
    for f in bin/strata-wm bin/run.sh terminal/serve/{server.py,seamless.py,seamless_memory.md} VERSION; do
        cp -p $P/$f.pre-20261221 $P/$f; done
    sudo -n llama-ctl use 144k q6

To undo only the thresholds: remove the `if [ "$1" = 144k ]` block from `bin/run.sh` and restart.

**Memory could drop older facts (T052, fixed).** A rewritten memory sometimes said "as recorded previously" instead of
carrying values over; the previous memory is discarded, so they were gone. It had happened once in real use here (four
memories of one conversation). The `seamless-mem` branch has the same prompt and code path: port it there.

- **`seamless-rtx`**: the SC144 port from `seamless-mem` (anchor checkpoint, stable view, paced share, lazy background
  pool, checkpoints kept across adoption, parking), picture-aware, plus the fix for read-aheads of conversations with
  pictures (they re-read everything). T047.
- **`seamless-rtx-nvlink`**: on top, exchanges over NVLink (T048), 4096-row prompt chunks (T049), speculative background
  generation (T050). All output-identical to the previous production binary for greedy and sampled requests; background
  summaries are sampled with the same accept rule as replies.

Previous production binary → this build, A B B A, 2 reps, identical output (`bench/runs/sc149-headline`):

| | 8K | 32K | 64K | 112K |
|---|---|---|---|---|
| Prompt t/s | 3581 → 3745 | 3744 → 3952 | 3670 → 3873 | 3519 → 3709 |

| Decode t/s | short prose / code / JSON | 32K | 112K |
|---|---|---|---|
| Greedy (drafter on) | 219 / 275 / 222 → 232 / 292 / 234 | 100 → 102 | 87.5 → 89.9 |
| Sampled T 0.7 | 205 / 262 / 235 → 216 / 279 / 249 | 186 → 194 | 138 → 145 |

Background job generation (idle engine): 140–156 → 200–263 t/s (`sc147-bgspec`).

Next levers (not done): the prompt pass is kernel-bound (cards 97–99% busy); decode cards are 71–77% busy, with the
drafter serial on card 0 and host gaps between windows.

Screened and rejected (T053–T055, identical output): pinning to one CPU socket, ptxas load-cache flags, LTO with one
codegen unit.

Memory clock (T056): stays at 6500 of 7001 MHz under CUDA load; no driver tool can change it on this card. Do not set
application clocks (`nvidia-smi -ac`): it caps the core clock and costs 7–12%.

CPU governor (T057): **set to `performance` on 2026-12-21, kept for now (owner); a reboot brings back `schedutil`.**
Greedy decode with logprobs at 32K / 112K: 102 / 89 t/s in every process, against 86 / 77 in 2 of 3 under `schedutil`;
other engine rates unchanged. To undo:
`echo schedutil | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor`.

Next tests (evening of 2026-12-21): finish the second governor round (a schedutil process took 4.5 min against about 1,
cause unknown); measure turn latency and time to first token over HTTP under both governors (it can be switched with
production running); if `performance` stays, make it survive a reboot (needs a unit or boot setting: ask first).

Unexplained: one empty greedy reply to a recall question in a low-threshold soak (`sc148-final`, turn 372); not seen
again in `sc150`/`sc152` except as the T052 misses.

---
Below: the 2026-12-13 record of branch `rtx6000-s2`.


Ledger: `docs/rtx6000/EXPERIMENTS.md` (T005–T027). Switches, measuring and gates: `docs/rtx6000/HANDOVER.md`.
Based on `main` 206f1ff (RC2).

## Result (Q6, source-code prompts with a needle, 400 new tokens, RC2 → this branch)
| Context | Prompt t/s | Greedy t/s | MTP t/s | Peak VRAM per card |
|---|---|---|---|---|
| 8K | 2211 → **3465** (+56.7%) | 126.5 → **136.2** (+7.7%) | 235.6 → **250.8** (+6.4%) | 14.9 → 14.9 GiB |
| 32K | 2285 → **3722** (+62.9%) | 124.8 → **134.3** (+7.7%) | 161.7 → **172.5** (+6.7%) | 15.1 → 15.1 GiB |
| 96K | 2023 → **3593** (+77.6%) | 119.8 → **129.8** (+8.3%) | 166.6 → **176.6** (+6.0%) | 15.5 → 15.8 GiB |
| 128K | 1939 → **3500** (+80.5%) | 118.5 → **127.5** (+7.6%) | 143.9 → **152.1** (+5.7%) | 15.8 → 16.1 GiB |
Medians of 2–4 runs per cell; output ids identical to RC2 in every run. Raw rows: `bench/runs/t6k-s2-20261213/`.
The table predates T027, which adds about 1.6% to the prompt at 32K (3 pairs) and nothing to decode.
Verify window (window-test, ms): T1 6.6, T2 8.2, T3 9.6, T4 10.9, T8 16.9. Both cards are busy 95–97% of a 32K prompt (83–85%
before T018) and about 66–70% of MTP decode.

Every default is bitwise: draft probabilities hash the same as RC2's, with resident and with paged KV.

## `main` and the P5000
- `main` (4eb5d29) holds this branch up to T023, with the T022 race fixes, and the P5000 machine runs it (db3b305): prompt +8.3% at 32K over
  RC2, bitwise. T014 / T015b are on for every card there. T024–T027 are only on this branch, and `main` is not merged back yet.

## Not done
- T024–T027 were not run on a P5000 (the earlier changes were: S2P-1 to 4 in `main`'s EXPERIMENTS.md). T024 gates more than it needs to:
  T014, T015b and T016–T020 gain on Pascal too.
- The Q8 trunk was not measured; its experts take other kernels, so do not carry the numbers over.
- Next steps, in order: [PLAN.md](PLAN.md).

## Largest remaining opportunities on Turing, by measurement
1. **Tensor-core GEMMs, 40% of prompt GPU time before T027** (dense 19.7%, experts 14.3 + 5.7%). They are bound by the bytes read
   from shared memory per MMA and by the float accumulation (T026). Using each read for twice the weight rows gave ×1.2 on the
   large dense matrices (T027). Next: the same in the SwiGLU and expert kernels.
2. **Idle time in decode, 30–34% of each card with MTP.** Kernels are short and serial, about 1000 launches per token and card.
   Overlapping independent work gave +7.8% (T009) and +0.9 / +1.6% (T013). Next: fuse the GatedResidual norm / combine pair
   (13% of MTP decode kernel time), feed the token back on the card (host gap about 0.24 ms per greedy token, 3%).
3. **An adaptive MTP draft policy.** Fixed policies are exhausted: the sweep (T025) is flat around depth 3 / cut 0.8, and the best
   alternative (5 / 0.65, +0.9%) gains 5–6% on tool calls and math but loses 4% on JSON. Choosing by the running acceptance rate
   might keep the gains only. Estimated ceiling 2–3%.
