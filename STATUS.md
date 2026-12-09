# STATUS — 2026-12-09

**Milestone:** M0 (audit, measurements, baselines), just started.

## Done
- Repo set up: rules (AGENTS.md), spec (docs/BRIEF.md with amendments A1–A3), plan (ROADMAP.md), and the doc set.
- Upstream pinned: v0.2.29 `3f72fa2` (UPSTREAM.lock). Checkout is in `upstream/strata`, gitignored.
- Patch 0001 (`Q4LITE_ISA_FLOOR_NONE`) applies cleanly at the pin.
- `tools/upstream.sh` (sync, build, status, update, diff) works for sync and status.
- Pre-project baseline B0 and experiments E001–E008 recorded (BENCHMARKS.md, EXPERIMENTS.md).
- First hardware snapshot in HARDWARE.md. Key finding: only **one NUMA node is visible** (no SRAT).
- Model inventory (docs/MODELS.md). Key finding: routed experts are only about 25% of per-token bytes; dense attention/SSM/hyper-connection weights are about 56%. ROADMAP H2 revised to split each layer, not just the experts.

## In progress
- M0.1: `tools/upstream.sh build` succeeded (2026-12-09): `upstream/build/gguf/strata` (99 MB) and `upstream/build/host/strata-q4-lite` (80 MB).
  - A static scan finds VEX/AVX instructions in both (about 117k in the GGUF engine, 144 in the host). Upstream picks its CPU paths at runtime, and the production build with the same flags runs on this CPU, so these are expected to be unreachable here.
  - Left for M0.1: a Q6 2x smoke run with this build, compared with production output. It needs a GPU window.

## Next actions (M0, in order)
1. M0.1: Q6 2x smoke run with the repo build (GPU window needed).
2. M0.4: GGUF part **done** (docs/MODELS.md). Q8 shard 2 is identical to the Q6 shard 2, so no download is needed. Left: the Ultra.strata inventory (needs the format reader from M0.3), and checksums of the local files.
3. M0.3: source audit → `docs/UPSTREAM_AUDIT.md`. Priorities: the decode critical path and layer split, MTP verify, sm_61 expert kernels, `.strata` host single-GPU limits.
4. M0.2: `bench/hw/` suite. Priorities: host-routed card-to-card latency (gates H2), GPU bandwidth, launch and graph overhead, socket locality.
5. M0.5: section-20 baseline suite on the reference engine.
6. M0.6: recommendation to the owner.

## Audit leads (M0.3)
- **Size.** Upstream `engine/src` is about 250k lines. The Qwen4 path is `src/q4lite/` (39k lines, 102 files). The big files are `q4_engine.cu`, `q4_hc.cu` (hyper-connections), `q4_moe.cu`, `q4_mtp.cu`, `q4_attn.cu`, `q4_verify_bw.cu`, `q4_prefill_bw.cu` and `q4_gdn.cu`.
- **`src/tp/`** is NCCL/MPI tensor parallel; **`src/mgpu/`** has a PCIe link probe, a transport choice and a topology tool. Check whether q4lite can use either. That could test H2 in C++ before any Rust work, and `mgpu/probe` may cover part of M0.2.

## Open owner decisions
- **First target:** Q6, Q8 or Ultra. Recommendation: Q6. It fits on both cards and runs on the reference engine, so iteration is fastest.
- **GPU time:** benchmarks need both cards, which means production (`llama-ctl` `qwen4-q6-2x`) off. Long stretches, or set windows? Until the owner answers, run only CPU-side work and ask before taking the GPUs.

## Blockers
- None for CPU-side M0 work. GPU benchmarks need the owner's go-ahead (see above).
