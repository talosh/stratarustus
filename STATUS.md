# STATUS — 2026-12-09

**Milestone:** M0 (audit, measurements, baselines), just started.

## Done
- Repo set up: rules (AGENTS.md), spec (docs/BRIEF.md with amendments A1–A3), plan (ROADMAP.md), and the doc set.
- Upstream pinned: v0.2.29 `3f72fa2` (UPSTREAM.lock). Checkout is in `upstream/strata`, gitignored.
- Patch 0001 (`Q4LITE_ISA_FLOOR_NONE`) applies cleanly at the pin.
- `tools/upstream.sh` (sync, build, status, update, diff) works for sync and status.
- Pre-project baseline B0 and experiments E001–E008 recorded (BENCHMARKS.md, EXPERIMENTS.md).
- First hardware snapshot in HARDWARE.md. Key finding: only **one NUMA node is visible** (no SRAT).

## In progress
- M0.1 `tools/upstream.sh build`: first build of both reference engines from the pinned checkout.

## Next actions (M0, in order)
1. M0.1: finish the build; a short Q6 2x run with the repo build, compared with the production engine's output.
2. M0.4: model inventory (per-tensor quant types and bytes per layer for Q6, Q8 and Ultra). Settle the Q8 shard-2/PLE question.
3. M0.3: source audit → `docs/UPSTREAM_AUDIT.md`. Priorities: the decode critical path and layer split, MTP verify, sm_61 expert kernels, `.strata` host single-GPU limits.
4. M0.2: `bench/hw/` suite. Priorities: host-routed card-to-card latency (gates H2), GPU bandwidth, launch and graph overhead, socket locality.
5. M0.5: section-20 baseline suite on the reference engine.
6. M0.6: recommendation to the owner.

## Open owner decisions
- **First target:** Q6, Q8 or Ultra. Recommendation: Q6. It fits on both cards and runs on the reference engine, so iteration is fastest.
- **GPU time:** benchmarks need both cards, which means production (`llama-ctl` `qwen4-q6-2x`) off. Long stretches, or set windows? Until the owner answers, run only CPU-side work and ask before taking the GPUs.
- **Q8 shard 2 download (size still to check):** only needed if the PLE tables differ between shards (M0.4).

## Blockers
- None for CPU-side M0 work. GPU benchmarks need the owner's go-ahead (see above).
