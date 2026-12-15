# AGENTS.md — standing instructions

These apply to any agent or person working here. Read this file first, then `STATUS.md`, then `HANDOVER.md`.

## Goal

- The fastest correct Qwen4-35B-A3B inference engine for **one machine**:
  - Mac Pro 5,1;
  - 2x Xeon X5680 (Westmere, SSE4.2, no AVX);
  - **2x Quadro P5000** (GP104, sm_61, 16 GB, no tensor cores).
- Written mainly in Rust. GPU kernels are CUDA C++ built for `sm_61` with CUDA 12.9.
- Targets: Qwen4 UD-Q6_K_XL, UD-Q8_K_XL and Ultra.strata (+ PLE-Q8_0), all running on **both** cards.
- The spec is `docs/BRIEF.md` (the owner amendments at its top take precedence). The plan is `ROADMAP.md`.

## Hard rules

1. **Accuracy first.**
   - The default mode never lowers model quality.
   - Lossy options are opt-in flags and each has its own accuracy test (CORRECTNESS.md).
2. **Every speed claim needs:**
   - the same model, quantisation, context, sampling and prompts as its baseline;
   - interleaved A/B runs with repeats;
   - raw data plus the resolved config under `bench/runs/`.
   Results that don't meet this go in as "unverified".
3. **Leave production alone.** These are read-only for this project:
   - `$PROD_0222`, `$PROD_0229`;
   - `$PROD_DATA*`, `$SSD_DATA`;
   - `$SWEEP`;
   - `/usr/local/bin/{llama-ctl,trainctl}`, systemd units, `/etc/agentctl`.
   Read them and link to them, but never modify them unless the owner directs it (the RC2 cutover changes of 2026-12-12/13 are recorded in docs/Q6_DEPLOYMENT.md).
4. **GPUs are shared.**
   - Production uses `llama-ctl`: since 2026-12-13 the profile `rc2-96k` (q6-rc2; also `rc2-112k`, `rc2-128k`) holds both cards and serves embeddings on :8095. Training uses `trainctl`.
   - Before any GPU run, check `nvidia-smi` and `llama-ctl status`.
   - Never stop production or a training job unless the owner has said so for that session.
5. **Ask the owner first** before changing clocks, power limits, fans, kernel parameters, hugepage reservations, services, firmware or boot settings.
6. **Never in Git:**
   - weights;
   - tensor dumps;
   - credentials (the local API key included);
   - large artefacts — keep `bench/runs/**/raw/` out.
7. **Upstream.**
   - Never edit `upstream/strata` by hand. Change it only through `patches/upstream/*.patch` and `tools/upstream.sh` (see `docs/UPSTREAM.md`).
   - Ported code carries a header naming its upstream path and the pinned commit. The licence goes in `THIRD_PARTY_NOTICES.md`.
8. **One hypothesis per experiment.**
   - Log it in `EXPERIMENTS.md` before running: ID, hypothesis, test, result, decision.
   - Revert losing experiments, or keep them behind a flag.
   - Don't retry a rejected idea without new evidence, and cite that evidence.
9. **Nothing above SSE4.2 in a binary for a Westmere host** (the P5000 and RTX 6000 machines), dependencies included.
   - The build detects its CPU (`target-cpu=native`, owner, 2026-12-15): build on the kind of host that runs the binary.
   - Audit every Westmere binary for AVX instructions with `objdump` (`tools/check_isa.sh`).
   - The P40 host (Haswell) may use AVX2 / FMA / F16C / BMI2. Hand-written AVX code sits behind
     `cfg(target_feature)` with a path without it.

## Commits

- Commit at each validated step, with a short message saying what changed and how it was checked.
- Push to `origin` (`talosh/stratarustus`, **public**) every so often, at validated checkpoints. Never push secrets or details of host access.

## Documentation

| File | Contents | Update when |
|---|---|---|
| STATUS.md | current state, blockers, next actions, open owner decisions | end of every working session |
| HANDOVER.md | how to resume: environment, commands, where things are, gotchas | anything a newcomer would trip on changes |
| ROADMAP.md | milestones, deliverables, done-criteria, hypotheses | plan changes |
| ARCHITECTURE.md | runtime design as built (planned parts marked *planned*) | design changes |
| HARDWARE.md | measured machine facts, each with source/run ID | new measurements |
| BENCHMARKS.md | results tables, each row with run ID + config | new results |
| EXPERIMENTS.md | ledger of every hypothesis, wins and losses | every experiment |
| CORRECTNESS.md | validation levels, thresholds, how to run them | thresholds/tests change |
| docs/BRIEF.md | owner's spec + amendments | only with the owner |
| docs/UPSTREAM.md | pin/patch/update workflow | workflow changes |

Write facts with their source (a run ID, a command, or file:line), and mark guesses as guesses.
Keep these files short: replace stale content instead of appending history, since Git keeps the history.
