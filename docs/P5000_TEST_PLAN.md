# Tests and experiments for the dual-P5000 host (branch `seamless`)

Status 2026-12-16. Everything on this branch was developed and measured on the RTX 6000 host, running the Pascal
kernel path (`WM_TC=0`, because the p5k-speed tensor-core prompt path is wrong on sm_75). **Nothing here has run on a
P5000 yet.** This page lists what to run there, in order, with the commands, what to record and how to decide.

**To run it:** `bench/p5k/sc.sh` does the gates (G1 to G5) and P1 to P4 and the thinking parts of P2, step by step;
`docs/prompts/p5000-seamless.md` is the prompt for the agent on the P5000 host. P5 to P10 stay manual.
The RTX production line (`seamless-rtx`) uses lambda 0.3 by default since 2026-12-16; this branch keeps it opt-in
until P1 has P5000 numbers.

## What the branch adds on top of `p5k-speed`

| Item | Default | Switch | Where it was measured |
|---|---|---|---|
| Background sessions on the shared model (JOB / JSTOP / JSTAT / JSHARE), sliced between foreground tokens, adoption at GEN | on (idle unless a client sends JOB) | `WM_BG_*` | RTX host, Pascal path: `SEAMLESS_COMPACTION.md` sections 4 and 6 |
| Compaction controller (`tools/seamless/seamless.py`): memory job, shadow build, catch-up, commit at a turn boundary; old thinking dropped (chatus `keep_thinking`) | client side | policy in the script | section 6.1 to 6.3 |
| Background window slices: a session with resident KV is fed through decode's 8-row windows between foreground tokens instead of a prompt chunk (ported from `seamless-rtx`) | off in effect: background KV stays paged on Pascal | `WM_BG_KV=auto` (or `resident`), `WM_BG_WIN_ROWS` (8; 0 = chunks), `WM_BG_CHUNK_MAX`, `WM_BG_TRACE=1` | RTX build: longest added gap 145 ms -> 50 ms (section 6.4) |
| T043 lenient draft acceptance (lossy, opt-in): a sampled draft is also kept when the model rates it at least lambda x its top token | 0 = exact | request key `lenient=F`, env `WM_SPEC_LENIENT` | RTX build: lambda 0.3 +8.7% decode, no measurable quality loss (`rtx6000/EXPERIMENTS.md` T043) |
| T046 fused window expert block (routing + gate/up + down in one persistent kernel) | not wired into decode | L0 test only | RTX: bit-identical, -7% at 1 row, +5 to +18% at 4 to 6 rows: rejected there |
| `bench/serve/ids_ab.py` (exact gate between two binaries), `bench/mtp/sampled.py`, `ab_sampled.py`, `lenient_quality.py` | tools | | |

Differences from the RTX branch that matter here: Pascal has no drawn drafts (T036), so acceptance is `rng < p(draft)`
and lenient acceptance replaces that test; the default draft depth is 3 (`WM_MTP_DEPTH`); 16 GB cards, so resident
background KV fits only for shorter contexts.

## 0. Setup

- `git fetch && git checkout seamless`; build for the P5000 only: `WM_CUDA_ARCH=sm_61 cargo build --release`.
  (A binary that must also run on Turing needs `sm_61,sm_75`: an sm_61-only binary runs there but computes garbage.)
- Keep the current production binary as the reference (`OLD`); the new one is `NEW = target/release/strata-wm`.
- Environment for every run: the model directory in `MD` (trunk + PLE shard + `mtp-rt`), `GPU_LOCK`, fixtures in
  `FX` (`bench/ctx/make_fixture.py`), `CUDA_DEVICE_ORDER=PCI_BUS_ID`, production's `WM_*` settings.
- Stop the production service (and anything that restarts it) for the runs, with a trap that starts it again.
- Do not change clocks, power limits, fans, IOMMU, boot or firmware settings.
- Record for every run: `nvidia-smi -q` (clocks, temperatures, PCIe link generation and width under load), the
  commit, the environment.

## 1. Gates (must pass before any measurement)

| ID | Test | Command | Pass |
|---|---|---|---|
| G1 | CPU unit tests | `cargo test --release -p strata-wm -p wm-engine` | all pass |
| G2 | GPU kernel tests, one at a time (in parallel they compete for one card) | `WM_GPU_TESTS=1 WM_GPU=0 WM_GGUF=<trunk> cargo test --release -p wm-cuda -- --test-threads=1` | all pass, incl. `fused_window_expert_block_bit_identical` |
| G3 | Defaults unchanged | `python3 bench/serve/ids_ab.py $OLD $NEW <trunk> <ple> runs/gate` and again with `--keys lenient=0` | `PASS: identical` (greedy and seeded sampled, prefix reuse, reset) |
| G4 | Background sessions | `python3 bench/serve/bg_test.py $NEW <trunk> <ple> runs/bg.json` | parity, bggen, catchup, stop: same ids as a cold run; isolate: foreground ids unchanged |
| G5 | Fault injection | `bg_test.py ... --fault create`, `--fault slice` | JERR, foreground ids equal a cold run |
| G6 | Existing deployment gate | the window test and score-tail checks of `docs/P5000_ACTIVATION_PRECISION.md` | as documented there |

## 2. Experiments

Register each under the next free ID in `EXPERIMENTS.md` (hypothesis, method, numbers, verdict); raw output under
`runs/` (not committed).

**P1. Lenient acceptance on the P5000 (T043 there).** Hypothesis: the gain is at least as large as on Turing, because
drafting pays more on Pascal (+43 to 59% against +12 to 26%).
- Speed: `bench/mtp/sampled.py <workloads> runs/p1/speed --exe $NEW --seeds 4 --new 256 --cfg exact: --cfg l1:lenient=1 --cfg l05:lenient=0.5 --cfg l03:lenient=0.3`,
  then the same with `mtp_depth=4` and `5` added to the two best.
- Quality: `bench/mtp/lenient_quality.py runs/p1/qual --exe $NEW --seeds 2 --cfg exact: --cfg l03:lenient=0.3` (and the
  best depth).
- Adopt a lambda only if math, needle and JSON stay within one answer of exact, the thinking task is not visibly
  worse, stories show no new repeats, and decode gains at least 5%. Production then sets `WM_SPEC_LENIENT`.

**P2. Seamless compaction end to end.** `bench/serve/seamless_e2e.py $NEW <trunk> <ple> runs/p2 --profiles chat --turns 40 --modes none,sync,async`,
then `--profiles tools` and `--profiles think,think-all` (old thinking dropped once a turn is settled, and all thinking kept until compaction). Compare with sections 6.1 to 6.3 (same code, RTX cards). Record:
decode speed during compaction against none (brief target 70 to 85%), longest gap, first-token time of the commit
turn, wall time, quiz score, number of synchronous fallbacks.

**P3. Background memory on 16 GB cards.** `JS free=` from `bg_test.py --only memory` at 32K, 64K and 96K contexts, with
`WM_BG_KV=paged` and `auto`. Question: up to which context does a resident background session fit beside the
foreground (and its expert cache, if any) without trimming?

**P4. Window slices against chunks.** Where P3 says resident fits: `bg_test.py --only isolate` with `WM_BG_KV=auto`,
`WM_BG_WIN_ROWS=8` against `0`, and paged with `WM_BG_CHUNK_MAX` 128 / 256 / 512. Record the foreground ratio, the
longest added gap and the background rows per second. Decide the Pascal default (it stays paged unless windows win
clearly and memory allows).

**P5. Fast tool output.** The open problem: when tool output arrives at about 1,000 tokens a second, the summary
(15 to 18 s on Turing) falls behind and compaction falls back to stopping. Pascal reads prompts more slowly, so the
context grows more slowly too: measure whether the async path keeps up, then try an earlier soft threshold in the
controller's policy.

**P6. Fused expert block on Pascal (T046 there).** The L0 test prints graph-timed three-launch against fused times.
P5000: 20 SMs, about 288 GB/s, so the block is probably bandwidth-bound too; one run, recorded either way.

**P7. Whole-program optimisation on the Westmere host (T044 there).** `CARGO_PROFILE_RELEASE_LTO=fat CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 cargo build --release`,
G3 against the normal build (must be identical), then P1's speed run with `exact:` only, both binaries interleaved
(`bench/mtp/ab_sampled.py`).

**P8. Decode profile (T045 there).** `nsys` over 2 s of sampled decode, then `bench/m5/nsys_kernels.py`,
`nsys_gaps.py`, `nsys_busy.py`: kernel shares, launches per token, idle time per card. Decides whether launch overhead
(megakernel direction) or bandwidth (fewer bits) is worth work on Pascal.

**P9. Stability.** `bench/serve/soak.py` for 1 h, then 8 h, with the compaction controller cycling (repeated
compaction). Watch: `JS free=` over time (leaks), zero lost or duplicated tokens, no repeated tool calls, restarts.

**P10. Hardware characterisation (brief section 3), read-only.** PCIe link per card under load, peer access
(`cudaDeviceCanAccessPeer`) and peer against host-mediated copy bandwidth, simultaneous transfers, NUMA locality of
each card.

## 3. Results already measured (RTX 6000 host, Pascal kernel path)

See `SEAMLESS_COMPACTION.md` section 6.4 and the port check below (`runs/p5k-port`). Add a section 6.6 "P5000" with
the P1 to P9 numbers.
