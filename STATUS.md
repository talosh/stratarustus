# STATUS — 2026-12-11

## Embeddings side track (branch `embed`, 2026-12-11)

- **`crates/strata-embed`** ([docs/EMBED.md](docs/EMBED.md)) replaces llama.cpp's CPU `llama-embed.service` on `:8095`. It serves the same model (bge-small-en-v1.5 Q8_0, 384 dimensions, so llama-chat's stored vectors stay valid) with our kernels: Q8_0 weights, x2 activations, DP4A, a host-side embedding table and one arena. The HTTP front end is our Rust stack (hyper, OpenAI-compatible). It is configurable (TOML plus flags) and has `enabled = true` by default.
- **Measured on GPU 1 of the RTX 6000 host:** 124 MiB while loaded (CUDA context about 98 MiB, arena 30 MiB) and **0 MiB once idle** (the context is released after 60 s). A query takes 1.6 ms and 8 × 430 tokens take 28 ms; llama.cpp CPU on production took 36 ms and 8.45 s (unverified comparison). x2 is within 1 − cos 2.3e-9 of the exact path. EM1–EM5.
- **Not installed.** The swap needs the owner (template `docs/embed/strata-embed.service`). P5000 measurements are still open.

## Prefill campaign (A4, night of 2026-12-10/11)

- **Prompt reading.** 2K with MTP went from 387 to **956 t/s** (upstream 542), 8K from 451 to **945 t/s** (upstream 768), and 32K is at **918 t/s** (upstream 967). All default changes are bitwise or within the established int8 accuracy (KL vs exact Q6 past 2K: 8.0e-3, top-1 100% on probes). Report: [docs/PREFILL_OPTIMISATION.md](docs/PREFILL_OPTIMISATION.md); tables in BENCHMARKS.md.
- **New opt-in: `WM_KV=f16` (E109).** Half-size KV: 16K reaches 1,012 t/s and 32K 992 (above upstream's 967); a 64K prompt fits (950 t/s; upstream 978), and MTP fits to 32K. It is lossy: KL +2.8e-3 in exact mode, invisible under int8 activations. Owner decision: whether this becomes the long-context default.
- **Open.** Context past ~64K needs a host KV tier (upstream reaches 252K). The drafter still stops at 2K. `WM_PLE_PRELOAD` default (cold fresh-text decode −5% without it) is an owner decision.


## Q6 MVP handover

- **A2 passed live.** On two P5000s at 2,048 context with MTP, the compatibility API passed 18/18 HTTP checks and matched all 72 direct greedy IDs. Staging shut down after the test. See [A2-LIVE](bench/runs/a2-q6-live-20261210/summary.json) and commit `b506a15`.
- **A4-4 passed.** Four paired runs reduced median TTFT from 9.98 s to 5.14 s (48.5% lower) with 2,016 input IDs and MTP. All eight runs emitted the same 32 IDs. See [resolved config and results](bench/runs/a4-q6-ctx2016-20261210/summary.json).
- Added the fresh-state prefix logit probe for A4-5. The final Westmere build, workspace suite and CLI input checks passed. The binary contains 12 sm_61 images and zero VEX/EVEX instructions. Live A4-5 logit comparisons and A4-6 512-row fit are queued for the next session. Both GPUs are idle at handover. Follow [the Q6 continuation commands](HANDOVER.md#q6-mvp-continuation).
- The saved continuation through `0b3a2a4` is integrated into main. The prior Westmere release build and workspace suite passed with zero VEX/EVEX instructions. Archived exact dense and GatedResidual logits reproduced mean KL 4.37e-13 over 202 matched inputs, versus 5.18e-3 for planar INT8.
- A3 context work is at `origin/mvp-ctx` (`193c307`). Runtime integration and long-context validation remain open. The current release serves at 2K.

**Native Rust API.** The separate checkout at /tmp/stratarustus-production-api is clean at f7dffd0 and includes the mvp-api engine protocol. Native Qwen4 text, token IDs and decoded bytes match pinned Python on five Q6 fixtures (API002). OpenAI Chat Completions covers JSON and SSE, reasoning, tools, stops, usage, logprobs and logit bias. Five frontend tests and four engine protocol tests passed, with zero AVX-class instructions in both release executables. That checkout was tested offline. Current live validation covers the compatibility front end. Cutover and client-specific gaps are in docs/mvp/RUST_API.md on the Rust API branch.

**Owner review, after E087.** The [experiment handoff](docs/EXPERIMENT_HANDOFF.md) verifies 312 saved Q6 A/B samples, identifies a short-sequence oracle discrepancy (16/16 greedy choices, KL 0.01355, top-five overlap 87.5%), and sets the Q8, prefix, sparse attention and Ultra experiments. First reconcile effective precision on fixed IDs and inventory Q8's per-card capacity. Its routed experts alone use 31.875 GiB. The [CUDA attention trials](docs/EXPERIMENT_HANDOFF.md#cuda-attention-and-kv-experiments-for-two-cards) include a kernel that reuses keys across two verifier rows and two-card KV placement alternatives. This session reviewed existing measurements and added instructions only.

**Research handoff.** [Optimization trials for the two P5000s](docs/OPTIMIZATION_TRIALS.md) gives the proposed order, source evidence, baselines and correctness checks for the next experiments. Trials 1–4 measured 2026-12-10 (E046–E053): stacked, bit-identical, **76.0 emitted t/s** (was 68.7 incl. host argmax), TTFT −11% on long prompts; direct exchange writes rejected (E051). Verifier pricing step 1 done (E054). Night of 2026-12-10 (E059–E067): exact speculative windows cheaper (T4 32.0 → 27.0 ms, E059) but lookup drafting still ≈ break-even; exchange add fused with inject (E061, −0.18 ms/token, **76.6 emitted t/s**); **window prefill (E066/E067): TTFT 512 tokens 6.24 → 2.96 s, 2048 tokens 26.8 → 15.1 s (T4 windows; T8 faster still)**, all bit-identical. Later the same night (E068–E074): batched PLE projections (E068) and one-launch window attention (E070) cut TTFT further, **512 tokens 2.57 s, 2048 tokens 11.4 s**; shared-K attention scores (E071) **−7% decode at 2k context**; SWAR Q6_K unpack (E072) **12.84 ms/token, 77.9 emitted t/s**. All bit-identical and default. Rejected: E062–E065, E069, E073, E074 (kernel variants without gain); MTP port deferred (E060). **MTP drafter (E077–E083, default with `--tp` when `<model>/mtp-rt` exists; `WM_SPEC=off` disables; L5 40/40), plus cheaper windows (E084–E087): greedy output identical to plain decoding; emitted t/s code 115.1 / JSON 119.0 / prose 108.2 (plain 76.8 / 74.9 / 75.9, +43–59%), TTFT +4–5%.** **Paused 2026-12-10 for owner review: plans in [docs/NEXT_PLAN.md](docs/NEXT_PLAN.md) (Q8 next, then prefix cache, then context / KV).** Offline acceptance from a CPU reference first (E077), then the GPU port (E078) batched drafter rows with faster expert kernels (E079), and confidence-gated depth 3 (E080).

**Milestone:** M0 done (first target Q6, owner decision). M1 done (B2 ≈ B1). M2 (Rust workspace) in progress, M5 started, M3 started (`docs/M3_PLAN.md`): CPU reference forward `wm-ref` reproduces the oracle (E026, E027); **GPU engine v0 runs Q6 end to end, argmax 16/16 vs the oracle** (E028, 0.42 s/token, one card, experts from host). **M3 v1: two cards, all weights resident, MoE/PLE on the device, 44.9 t/s plain greedy decode** (E029–E032, now 45.8 t/s; upstream B2 60.4 t/s with MTP). H2 (each layer split over both cards) under way: exchange primitive and head-parametrised kernels (E033–E034), `TpEngine` validated in E039. Kernel inventory and per-kernel profile: `docs/M3_KERNELS.md`. **Kernel pass (E035): dense Q8 repacking reaches 48.87 wall t/s vs 45.84 native on Q6 (+6.6%, four pairs).** All 202 code-sequence taps and logits are bit-identical between layouts, upstream argmax 48/48. Enable with `WM_Q8_PLANES=1`. See `bench/runs/m5-e035-20261209`. E038 fused shared-expert gate/up/SwiGLU: 49.06 t/s (+0.45%), bit-identical. **E039: H2 (`--tp`, every layer over both cards) validated (as close to the f32 reference as v1, oracle 16/16) and decodes at 62.9 t/s with planes, above upstream B2 60.4 (which uses MTP).** E040 mapped exchanges: **67.9 t/s**. E041 padded Q6_K experts: 68.5 t/s. E043 whole-token CUDA graph (host enqueue 9.4 → 0.5 ms; GPU-bound). E044 routing / router merge: **69.9 t/s** (14.31 ms/token). **Parked for independent review (owner, 2026-12-09): see docs/M3_IMPROVEMENTS.md**; E045 patch in docs/wip/.

## Done
- Repo set up: rules (AGENTS.md), spec (docs/BRIEF.md with amendments A1–A3), plan (ROADMAP.md), and the doc set.
- Upstream pinned: v0.2.29 `3f72fa2` (UPSTREAM.lock). Checkout is in `upstream/strata`, gitignored.
- Patch 0001 (`Q4LITE_ISA_FLOOR_NONE`) applies cleanly at the pin.
- `tools/upstream.sh` (sync, build, status, update, diff) works for sync and status.
- Pre-project baseline B0 and experiments E001–E008 recorded (BENCHMARKS.md, EXPERIMENTS.md).
- First hardware snapshot in HARDWARE.md. Key finding: only **one NUMA node is visible** (no SRAT).
- M0.1 done (E009): the repo build is byte-identical to production under deterministic settings.
- Audit underway (docs/UPSTREAM_AUDIT.md): the `.strata` host is single-GPU only (H6 moved out of M1); decode windows are already CUDA graphs (H3 narrowed).
- Model inventory (docs/MODELS.md). Key finding: routed experts are only about 25% of per-token bytes; dense attention/SSM/hyper-connection weights are about 56%. ROADMAP H2 revised to split each layer, not just the experts.

- M0.2 done (HARDWARE.md): 273 GB/s per card; PCIe ~6 GB/s per card; P2P unusable (use host staging, ~25 µs per 32 KiB); CPU 26 GB/s total; no per-socket memory locality found.
- M0.5 done (BENCHMARKS.md B1): Q6 2x decode 58–97 t/s, Q8 2x 56–79 t/s; prefill ~930–970 t/s at 32K, 781 t/s at 252K (Q8).
- Decode anatomy (E010): the cards run one after the other; host overhead is negligible; dense small ops dominate. Q8 is about as fast as Q6 because the engine re-quantises Q8's BF16 dense weights to Q8_0 (E011). Dense prefill GEMMs: an SGEMM route is 1.1–1.7x faster at some chunk sizes, worth ~5–10% of prefill (E012).

E036's shared-activation transpose saved only 1 µs on expert gate/up. E037 found the current four-warp launch within 1% of the best on all seven real projections. See `docs/M3_KERNELS.md`.

## In progress
- **M1 done:** every flag in the audit table measured (E013, E016–E019, E022–E024; the last three are null). Adopted: `--spec 4 --spec-min-p 0.5` (+3.4% decode), `STRATA_SPLIT_MTP_BATCH=1` (+2.3% prefill). Rejected: CPU prefill share (no gain, so bit-exact mode is free), `--pipeline-windows 0` (−10%), layer splits other than K=21 (±1%). B2 measured: ≈ B1 (decode +1.0%, prefill −0.9%, within cross-session drift). The upstream flag space is exhausted; gains must come from our kernels. The sm_61 table re-tune moves to M5.
- M5 started: fused GatedResidual kernel, split-K, correct on real Q6 weights, 44 µs at T=3 (cold) vs upstream 83 µs default BF16 / 71 µs Q8 measured head to head (E020, E021, E025). GGUF norms store γ = 1 + w (converter folds the +1): every engine norm multiplies by the GGUF weight.
- M3 prep: `docs/QWEN4_MATH.md` has the GDN decode spec (V heads tiled; `ssm_a` = −exp(A_log); output gate is sigmoid). Upstream `tests/q4lite/q4_attn_ref.py` is our L0 oracle for GDN and QSA. New `strata-wm tensor-stats`.
- M2: Cargo workspace (`crates/wm-core`, `crates/strata-wm`). Built with `target-cpu=westmere`; `tools/check_isa.sh` finds 0 AVX instructions.
  - `strata-wm inspect-model` reads the Q6 and Q8 GGUFs in ~0.1 s (mmap); all 1021 tensors' shapes and sizes match `tools/gguf_inventory.py`.
  - `strata-wm doctor` reports CPU flags and GPUs.
  - Oracle round trip done (E014): `bench/oracle/dump.sh` + `strata-wm oracle-compare`. It is bit-identical run to run and card to card in deterministic mode.
  - `wm-cpu` (Q8_0 scalar reference) and `wm-cuda` (nvcc sm_61 build, cudart FFI). First kernels (E015): Q8_0 matvec, f32 and DP4A; DP4A ≈ upstream speed on 8192×2048 at T=3, weak on narrow outputs.
  - Left for M2: the `.strata` reader (Ultra; deferred, since Q6 is first), the `wm-cuda` FFI crate, `wm-cpu`, and a fixed prompt set in `bench/prompts/`.

## Next actions (M0, in order)
2. M0.4: GGUF part **done** (docs/MODELS.md). Q8 shard 2 is identical to the Q6 shard 2, so no download is needed. Left: the Ultra.strata inventory (needs the format reader from M0.3), and checksums of the local files.
3. M0.3: source audit → `docs/UPSTREAM_AUDIT.md`. Priorities: the decode critical path and layer split, MTP verify, sm_61 expert kernels, `.strata` host single-GPU limits.
4. M0.2: `bench/hw/` suite. Priorities: host-routed card-to-card latency (gates H2), GPU bandwidth, launch and graph overhead, socket locality.
5. M0.5: section-20 baseline suite on the reference engine.
6. M0.6: recommendation to the owner.

## Audit leads (M0.3)
- **Size.** Upstream `engine/src` is about 250k lines. The Qwen4 path is `src/q4lite/` (39k lines, 102 files). The big files are `q4_engine.cu`, `q4_hc.cu` (hyper-connections), `q4_moe.cu`, `q4_mtp.cu`, `q4_attn.cu`, `q4_verify_bw.cu`, `q4_prefill_bw.cu` and `q4_gdn.cu`.
- **`src/tp/`** is NCCL/MPI tensor parallel; **`src/mgpu/`** has a PCIe link probe, a transport choice and a topology tool. Check whether q4lite can use either. That could test H2 in C++ before any Rust work, and `mgpu/probe` may cover part of M0.2.

## Open owner decisions
- **Embeddings (branch `embed`):** (1) whether to install `strata-embed` in place of `llama-embed.service`; (2) the default activation mode: x2 (now; 1 − cos 2.3e-9) or int8 (1.21 vs 1.56 ms per query, −17% per batch, 1 − cos 1.6e-4); (3) whether to build a llama.cpp CPU oracle to compare against the current service's vectors.
- ~~First target~~ **Decided 2026-12-09 by the owner: Q6 (UD-Q6_K_XL) on two cards first**, then Q8 on the same code, Ultra later (docs/M0_RECOMMENDATION.md).


## Blockers
- Live GPU checks require a session with CUDA device access and observable GPU ownership. The 2026-12-09 production-off permission was session-specific.
