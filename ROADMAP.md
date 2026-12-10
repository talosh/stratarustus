# ROADMAP

The spec is `docs/BRIEF.md`; its owner amendments A1–A3 take precedence. The current position is in `STATUS.md`.
Milestone IDs follow brief section 22. The **order** below is changed according to expected end-to-end gain, which the brief allows.

## Targets

| Target | Weight files (outside Git) | Fit on 2x16 GB VRAM (measured with the upstream engine) | Role |
|---|---|---|---|
| Qwen4 **UD-Q6_K_XL** | `trunk40-UD-Q6_K_XL.gguf` 29.5 GB + PLE shard `…UD-Q6_K_XL-00002-of-00002.gguf` 21.8 GB | all routed experts on the GPUs | production today; decode limited by GPU bandwidth |
| Qwen4 **UD-Q8_K_XL** | `trunk40-UD-Q8_K_XL.gguf` 38.8 GB + the same PLE shard as Q6 (identical file, docs/MODELS.md) | 98.6% of routed mass on the GPUs | small CPU spill; exercises the hybrid path |
| **Ultra.strata** + PLE-Q8_0 | `Qwen4-35B-A3B-Ultra.strata` 28.1 GB, `…PLE-Q8_0.gguf` 21.8 GB, `…MTP.strata` 0.4 GB | upstream `.strata` host uses one GPU only: 59% of experts on the CPU | biggest gap between what we measure and what the hardware should allow |

Files live in `/mnt/ssd_cache/Strata-data-0229/models/qwen4-35b-a3b/`, with a Q6 runtime copy in `/home/agent/Strata-data-qwen4/`.
Which target comes first is the owner's decision; it is still open (STATUS.md).

## Hypotheses that drive the order

M0 confirms or rejects each one. Each becomes an EXPERIMENTS.md entry.

**M0 status:** H1 confirmed (E010); H3 rejected (E010: host ~1 ms of a 37 ms window); H2 viable over host-staged exchange (HARDWARE.md). E010 puts the reference engine at ~2x above the one-card bandwidth floor and ~4x above the two-card floor per verify window.

- **H1 — one card is idle during decode.**
  - With the upstream layer split, a single token's forward pass runs on card 0 and then on card 1.
  - Measured inventory (docs/MODELS.md): 3.39 GB per token at Q6 and 5.10 GB at Q8, which bounds non-speculative decode at about 85 and 56 t/s with one card working at a time, and about 170 and 113 t/s with both working.
  - M0.2 replaces the theoretical 288 GB/s with a measured figure.
- **H2 — split each layer across both cards (tensor + expert parallel).**
  - Routed experts are only about 25% of per-token bytes; attention, SSM and hyper-connection weights are about 56% and the output head 16%. So the experts **and** the dense projections must be split (heads, SSM groups, column/row halves, output-head vocab halves).
  - The cost is about two card-to-card exchanges per layer (fp32 residual 4×2048 = 32 KB), 80 per verify window; P2P with peer access enabled is pathologically slow (HARDWARE.md), so exchanges go through pinned host memory. Measured about 25 µs per 32 KB exchange even without peer access enabled, so about 2 ms per ~45 ms verify window (HARDWARE.md). The exchange cost doesn't rule H2 out.
- **H3 — host overhead between window graphs.** *Rejected by E010: ~1 ms of host time per 37 ms window.*
  - Upstream already replays each verify window as a CUDA graph (audit §7).
  - What's left is host time between graphs: commit/emit, draft, adapt, stage hand-off and the sync before the hand-off.
  - Measure it with `STRATA_DECODE_TIMING=1` / `STRATA_VERIFY_PROFILE=1` before planning any work on it.
- **H4 — MTP verification kernels.**
  - Verification runs 3–4 tokens per expert. DP4A kernels for M=2..4 that load the weights once and use them for every token in the batch.
- **H5 — prefill.**
  - Grouped expert GEMM (sort tokens by expert) with DP4A MMQ against dequantise-plus-SGEMM.
  - Both cards busy at once: different layers or different chunks.
- **H6 — Ultra on two cards.**
  - Most of the Ultra gap is the single-GPU `.strata` host.
  - The audit (docs/UPSTREAM_AUDIT.md §2b) shows the host has no multi-device code at all, and Ultra uses Strata-specific codes (S1.5…S8_K, E8P).
  - So Ultra needs native `.strata` loading plus kernels for those codes on both cards. It goes in our engine after the GGUF targets, not into an M1 patch.
- **H7 — CPU spill (Q8 cold experts, Ultra remainder).**
  - SSE4.2 int8 kernels (PMADDUBSW/PMADDWD) on a repacked layout.
  - A cost-model scheduler.
  - Socket-aware placement once socket locality is measured (the kernel sees one NUMA node).
- **H8 — PLE table.**
  - Explicitly populated RAM, copying only the needed rows to the GPU. This removes page-cache and mmap noise.

## Milestones

Every milestone ends with:
- a Git commit;
- STATUS.md updated;
- EXPERIMENTS.md entries, including losses;
- BENCHMARKS.md rows with raw data under `bench/runs/`;
- the CORRECTNESS.md checks passing.

### M0 — audit, measurements, baselines (in progress)

| # | Deliverable | Done when |
|---|---|---|
| M0.1 | Reference build from `UPSTREAM.lock` + patches (`tools/upstream.sh build`) | both binaries build and a Q6 2x smoke run matches production output |
| M0.2 | `bench/hw/`: machine-readable hardware suite (see list below) | `bench/hw/run.sh` writes `bench/runs/hw-<date>/*.json`; HARDWARE.md summarises it |
| M0.3 | Upstream source audit: the actual Qwen4 paths (decode, prefill, MTP verify, layer split, expert cache, PLE, KV, CUDA graphs, sm_61 kernels) | `docs/UPSTREAM_AUDIT.md`, with file:line references and a port / keep / replace verdict per component |
| M0.4 | Model inventory: per-tensor quant types and sizes for Q6, Q8 and Ultra; VRAM/RAM budgets; MTP compatibility; checksums | `docs/MODELS.md` + `config/models/*.toml` |
| M0.5 | Baseline suite: harness covering brief section 20 (512…256K prefill, 128/512/2048 decode, TTFT, p50/p99 inter-token latency), interleaved repeats; llama.cpp tried if it supports Qwen4 | BENCHMARKS.md has an upstream-baseline row per target |
| M0.6 | Recommendation to the owner: first target, ranked opportunities | owner picks the target; STATUS.md records it |

M0.2 measures:
- per-core-pair memory bandwidth and latency (to infer socket locality);
- SSE throughput; SMT on vs off;
- PCIe host-to-device and device-to-host, pinned and pageable, 4 KB to 256 MB, one direction and both;
- card-to-card copies through the host, and their latency;
- GPU bandwidth, FP32 and DP4A throughput;
- launch and graph overhead;
- clocks, temperature and power under sustained load.

### M1 — reference fork experiments (C++, in `upstream/strata` via patches)
- Config-only experiments on the GGUF engine: the flags in docs/UPSTREAM_AUDIT.md §3 (`STRATA_DENSE_F32`, `--prefill-pipe`, `--spec`, `layer_split` K). They tighten the baseline we have to beat.
- (H6 moved out of M1: the `.strata` host has no multi-device code, see the audit §2b.)
- Headless strip-down: done by not building the UI, installer or other backends; see the deviation note in `docs/UPSTREAM.md`.
- Done when: every flag in the audit table is measured A/B on Q6 2x and recorded in EXPERIMENTS.md. BENCHMARKS.md then gets a 'best upstream config' row (B2).

### M2 — Rust workspace and oracle
- Crates:
  - `wm-core`: model metadata, GGUF/`.strata` readers, config;
  - `wm-cuda`: FFI to sm_61 `.cu` built by `build.rs` with nvcc 12.9 `-arch=sm_61`;
  - `wm-cpu`: SSE4.2 kernels with scalar reference versions;
  - `wm-bench`;
  - the `strata-wm` CLI (`doctor`, `inspect-model`, `bench`).
- Oracle: the reference engine dumps tensors and logits at fixed points. `strata-wm` compares against those dumps.
- Target CPU: `-C target-cpu=westmere`. CI-style check: `objdump` finds no AVX instructions.
- Done when: `strata-wm inspect-model` reads all three targets, and the oracle dump/compare round-trips for one layer.

### Native Rust HTTP service (in progress)

The [Rust API cutover gates](docs/mvp/RUST_API.md) cover Qwen4 prompt parity, production client dialects and staged runtime validation. Python A2 provides the compatibility baseline.

### M3 — Rust orchestration of the first target on two cards
- Upstream kernels at first (linked through FFI), so the orchestration in M3 is checked separately from any new kernels.
- Done when: CORRECTNESS.md L1–L4 pass against the oracle at 32K context.

### M5 + M9 — sm_61 kernels and the decode engine (H1–H4)
- Expert parallelism over both cards, CUDA graphs, small-M DP4A verify kernels.
- Tuning profiles go in `config/tuning/p5000-*.toml`.

### M8 — prefill engine (H5)

### M11 — MTP in Rust
- Rollback of KV, recurrent state and positions.
- Adaptive draft width.
- Automatic off switch when speculation doesn't pay.

### M4 / M6 / M7 — Westmere CPU kernels, socket placement, hybrid scheduler (H7, H8)
- These come after the first target runs fast on the GPUs.
- They matter for Q8 and Ultra.

### M10 / M12 — long context
- 256K: prefix cache, checkpoints, KV budget.
- Then the investigation beyond 256K.

### M13 / M14 — Rust HTTP server, final campaign
- Tokenizer in Rust comes **with** the Rust server, not before it. Measured 2026-12-09: upstream's Python tokenizer encodes about 0.9 M tokens/s (a 252K-token prompt in ~0.3 s, against a 318 s TTFT) using ~130 MiB. The whole Python server is ~205 MiB next to a 54 GiB engine. Today a Rust tokenizer would save under 0.1% of TTFT.
- Acceptance: byte-identical ids to `strata_tokenizer.py` on a corpus (code, prose, CJK, emoji, chat template with special tokens), via the same round-trip check as its `--check`.
- An OpenAI-compatible server (brief section 18) that replaces the Python `serve/`.
- Then the final campaign and report.
