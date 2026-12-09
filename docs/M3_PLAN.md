# M3 plan: Rust orchestration of Q6 on two cards

Status: draft, 2026-12-09. Owner decision: Q6 first (docs/M0_RECOMMENDATION.md). The ROADMAP M3 done-when is CORRECTNESS.md L1–L4 passing against the oracle at 32K context.

## Principle

M3 checks **orchestration**: weight placement, the layer sequence, state, KV, the two-card hand-off and sampling. Kernels are either ours (already L0-tested) or upstream's, linked unchanged. A wrong M3 result is then an orchestration bug, not a kernel bug. Speed is not an M3 goal. Every kernel is replaceable later (M5) behind the same Rust call.

## Amendment 1 (2026-12-09, after E026): our kernels first, checked op by op against wm-ref

The "upstream kernels first" rule existed to separate orchestration bugs from kernel bugs. `wm-ref` now gives that separation more directly: every GPU op is tested against the matching `wm-ref` function on the same inputs (L0), and every GPU layer against `wm-ref`'s layer (L1, no drift because inputs are identical). So M3 uses **our own simple kernels**, each correct first and fast later (M5). The upstream shim below stays the fallback for a kernel that turns out to be a blocker. It is no longer the default path.

**M3 GPU v0, one card, experts from host.** Dense weights are ~3.1 GB (29.5 GB GGUF minus 26.4 GB of routed experts) and fit one P5000 with room for state. The 8 routed experts per layer are copied from pinned host memory per token: 8 × 2.6 MB × 40 layers ≈ 0.84 GB per token, ~140 ms at 6 GB/s. That is slow but simple, and enough for L1/L2. Step two adds the static expert cache from `expert-profile-40x256.bin` (98–100% hits upstream), which needs both cards for capacity. That gives the two-card layer split, with the host-staged hand-off.

Kernel list for v0 (each with an L0 test against `wm-ref`): Q8_0 matvec (have), GatedResidual (have), Q6_K matvec for experts, F32/BF16 matvec (router, PLE), GDN conv + recurrent step + gated norm, attention decode (fp32 KV first), RoPE + q/k norms, router softmax top-8, PLE gather on host (row ids) + device math, elementwise (residual inject, SwiGLU, stream mean).

## Linking upstream kernels

- Upstream builds static libraries (`upstream/build/gguf/libstrata_kernels.a`, `libstrata_core.a`, …). Its kernel entry points are C++ functions with argument structs (`include/strata/kernels/*.hpp`, 6.9k lines of headers), e.g. `fused_gr_read_multi(const FusedGrArgs*, int n_tok, …)`, `native_mmvq`, `native_moe`, `native_gdn`, `native_qsa*`, `ple`, `native_router`.
- **Shim:** `crates/wm-upstream` holds one `extern "C"` C++ file per kernel family. It builds against upstream's headers and links its static libraries, and exposes a flat C ABI to Rust. Nothing in `upstream/` is edited (brief: the production install stays untouched; our clone is separate and already patched only by `tools/upstream.sh`).
- Build: `build.rs` compiles the shim with `-mno-avx` (Westmere) and links the `.a` files from the pinned build (`UPSTREAM.lock`). If the libraries carry AVX code, `tools/check_isa.sh` will say so. Upstream's own build already runs on this host, so this is a check, not an expected blocker.
- Risk: some kernels expect upstream's own weight repacks (S8_K, Hadamard-rotated HC weights, `STRATA_HC_Q8` variants). For those, we either call upstream's repack function at load time through the same shim, or use our kernel on the GGUF layout. Decide per kernel in the table below.

## Kernel table (first pass; filled in as each lands)

| Op (QWEN4_MATH.md) | M3 source | Weight layout | L0 test |
|---|---|---|---|
| hc GatedResidual (80/token + output) | **ours** (`hc_gated_residual.cu`, E021) | GGUF Q8_0 as is | done: synthetic + real weights |
| dense Q8_0 matvec (qkv, z, out, shared expert, router?) | **ours** (`q8_0_matvec_dp4a.cu`, E015) | GGUF Q8_0 | done |
| router (F32 [2048, 256], softmax top-8) | ours, simple | F32 | to write |
| routed experts Q6_K (gate/up/down, 8 of 256) | upstream `native_moe` / `native_mmvq` | GGUF Q6_K, expert cache in VRAM | upstream parity tests |
| GDN conv + recurrent update + gated norm | upstream `native_gdn` (then ours, M5) | F32 / Q8_0 | `q4_attn_ref.py gen --scenario gdn` |
| QSA attention + indexer (10 layers) | upstream `native_qsa*` | Q8_0 / BF16 | `q4_attn_ref.py gen --scenario attn` |
| PLE (layer 1; 160M × 128 table in host RAM) | upstream `ple` + host row gather | Q8_0 rows | `ple_parity` |
| embedding, output head (Q8_0 2048 × 248320) | ours (dp4a matvec; argmax on GPU) | Q8_0 | to write |
| sampling | greedy only in M3 | – | – |

## Order of work

0. **Done (E026): CPU reference forward** (`crates/wm-ref`, `strata-wm ref-forward`). Written only from QWEN4_MATH.md; argmax-equal with the oracle on every position. Every GPU path is checked against it layer by layer, without the drift that makes oracle-only comparisons hard to read: same inputs per layer, so differences are local.

1. **Single card, single token, no MTP, greedy, short prompt** (prompt processed token by token at T=1). The layers that don't fit on one P5000 go to the second card with a host-staged hand-off (never peer access, HARDWARE.md), at upstream's split K=21.
2. **L1**: per-layer hidden states vs the STAP oracle dump in deterministic mode (`bench/oracle/dump.sh`, `strata-wm oracle-compare`). Tolerances are in CORRECTNESS.md.
3. **L2**: logits and greedy tokens for 256 generated tokens on the fixed prompt set.
4. **Prefill** at T = chunk (upstream prefill kernels through the shim), then 32K context (L3/L4).
5. MTP comes in M11. M3 decodes one token per step.

## Open questions (resolve by reading, before writing the shim)

- Which of upstream's decode kernels need upstream-only repacks at load (S8_K experts? rotated HC?). Read `core/` weight load for the q4_lite geometry.
- **Expert placement: answered from B2's engine log.** Upstream fills a static VRAM expert cache from `expert-profile-40x256.bin`: 5230 of the 10240 experts (51%), 12.57 GiB. It reports a **98.0–100.0% hit rate** on every B2 case, including 252K prefill and code/json decode. M3 does the same: load the profile, place the top experts per card for its layer range, and fall back to host-resident experts for the 0–2% of misses. The miss path is CPU (M4/M7) or a host-to-device gather; upstream's policy is to be read in `core/` before choosing. A dynamic cache is not needed for Q6.
- **Load-time repacks** (`STRATA_Q6_PACKED`, `STRATA_Q8_SM60`, `STRATA_HC_Q8`, `STRATA_KV_ROT` Hadamard) are opt-in env switches, and `core/nv_defaults.cpp` does not enable them for Pascal. The default path reads the GGUF layouts, so the shim can call upstream kernels on unmodified GGUF weights.
- The KV layout for the 10 QSA layers (int8 KV, `--kv-resident 32768`).

## Before M3 starts

- ~~Close M1: sweep 2~~ done (E022–E024, all null).
- ~~Upstream test build and GatedResidual head-to-head~~ done: `upstream/build/gguf-tests`, `bench/upstream/build.sh`, E025.
