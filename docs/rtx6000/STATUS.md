# STATUS — branches `seamless-rtx` / `seamless-rtx-nvlink` (2x Quadro RTX 6000) — 2026-12-21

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
