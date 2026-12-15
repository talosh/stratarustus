# ARCHITECTURE (as built, 2026-12-11)

The engine runs Qwen4-35B-A3B Q6 (UD-Q6_K_XL) on two P5000s. It is written in Rust, with CUDA C++ kernels for
`sm_61` (`crates/wm-cuda/kernels`). The upstream design notes are in `docs/UPSTREAM_AUDIT.md`.

## Crates

| Crate | Role |
|---|---|
| `wm-core` | GGUF reader, model metadata |
| `wm-cpu`, `wm-ref` | SSE4.2 / scalar kernels; `wm-ref` is the exact CPU reference forward (the L3 oracle) and holds the PLE n-gram table logic |
| `wm-cuda` | FFI to the kernels, device buffers, streams, events, graphs, the weight arena (VMM), memory accounting (`WM_MEM_LOG`), paged KV, the guest-release registry |
| `wm-engine` | The forward: `TpEngine` (H2) with `tp/prefill.rs` (chunked prefill), `tp/window.rs` (verify windows), `tp/mtp.rs` (drafter); the layer-split `Engine` (older path, ≤ 2K context) |
| `strata-wm` | CLI: `generate`, `ref-forward`, `window-test`, `mtp-accept`, `--serve` (line protocol, `serve.rs`), `doctor`, `oracle-compare` |
| `strata-embed` | bge-small embedding service; standalone binary, or hosted inside `strata-wm --serve` |
| `strata-api` | native Rust OpenAI-compatible front end (separate workspace; not in production use). The live API is upstream's Python `serve/server.py` driving `strata-wm --serve` |

## Placement (H2)

- **Splitting.** Every layer is split over both cards.
  - Attention and GDN heads and dense projections are split by heads or rows.
  - Routed experts are split along ff (each card holds half of every expert, 256 of 512 rows).
  - The vocabulary head is split by rows.
  - Hyper-connection and GatedResidual weights are replicated (349 MiB per card).
- **Exchange.** The two partial results are summed twice per layer through pinned, mapped host memory. P2P is unusable on this chipset.
- **Decode.** One token is one two-card CUDA graph.
- **MTP drafter.** It sits on card 0, and its experts are split over both cards (V9). It shares card 0's vocabulary-head rows.

## Prompt path (`tp/prefill.rs`)

- **Chunks.** Chunks are up to 2048 rows (planned from free VRAM). Each chunk runs as two pipelined halves, so one half's exchange overlaps the other half's compute (E101).
- **Kernels.**
  - Dense projections: DP4A GEMMs over Q8 planes. `mmq_r8_k` (8 weight rows per thread, Q6R-5) for plain projections; `mmq_q8p_k` for SwiGLU.
  - Routed experts: grouped Q6_K × two-plane int8 DP4A (near-exact). The fused path uses a transposed activation tile (Q6R-2).
    - gate_up: `moe_q6pf_k`, register-pipelined over K, 8-pair tiles (Q6R-3).
    - down: `moe_q6em_k`, expert-major with ≤ 128 pairs per CTA (Q6R-4).
    - `moe_dp4a_k` remains for the unfused and Q8 drafter paths.
  - GDN: a chunk recurrence.
  - Attention: dense up to 2K, sparse (QSA) past it, with an indexer over f16 compressed keys and top-k selection.
- **Drafter.** The drafter's rows for the last 2052 prompt positions run as a batched pass (E096).
- **Activations.** Activations to the DP4A kernels are int8 (one plane, dense) or two planes (prefill experts). `WM_ACT=x2|f32` are the exact modes. Decode and verify-window routed experts (`moe_gate_up_q6k_p`/`_pt`, `moe_down_q6k_p`/`_pt`) multiply f32 activations by the Q6_K codes with f32 accumulation in every mode.

## Decode path

Decode is verify windows of up to 4 rows: the last token plus up to 3 drafts.
- **Drafting.** The drafter proposes greedy drafts and cuts the chain when the product of draft probabilities falls below 0.5.
- **Verification.** The trunk verifies all rows in one pass. Rejected rows roll back the GDN state from per-row banks, and the KV by position.
- **Exactness.** Greedy output is identical to plain decoding (L5).

## KV and memory hierarchy

- **Storage.**
  - KV is f16 (default; `WM_KV=f32` exact).
  - Up to 64K capacity it is resident. Past 64K the host copy is authoritative: pinned, device-mapped, in 16K segments.
  - Decode then reads through a per-card page pool: the first 2048 positions fixed, the rest by CLOCK.
- **Promotion.** After each prompt, a paged state is promoted to resident buffers when it fits with a margin (C8): GDN banks + 64 MiB per card.
  - The buffers are sized to occupancy + 16K positions (C10), or the largest of + 8K / 4K / 2K / 1K that fits (Q2), not to the context ceiling. The QSA compressed indexer keys are sized and grown the same way (Q1). A 256K ceiling therefore promotes at 128K like a 128K ceiling does.
  - Resident KV grows in 4K steps at prefill entry and during decode, keeping 32 MiB free. When growth does not fit, the state demotes back to paged KV from the retained host copies (C10b). All three moves are exact copies.
  - The host copies are kept after promotion, so demotion only copies the rows written since.
- **Weights.** Weights live in a VMM arena; scratch is released after each prompt. A guest, the embedder, returns its memory when the engine is short.

## Serving (`strata-wm --serve`)

- **Protocol.** Upstream's line protocol: ids in, ids out. Tokenizer, chat template and HTTP live in the Python server.
- **State reuse.**
  - The state persists between requests. A prompt extending the fed tokens resumes (RESUME n).
  - Each prompt leaves host checkpoints just after its last two `<|im_start|>` (Q6F-I1/I2); up to `WM_CKPT_KEEP` (24) are kept, the older ones thinned so that gaps grow with age. A prompt that diverges after one rewinds to the latest at or before the divergence (a client that drops a turn's reasoning rewinds to the turn's start instead of reading everything).
- **Sampling.** Sampling with MTP uses speculative sampling (exact for point-mass drafts).
- **Embeddings.** `/v1/embeddings` is served on :8095 by the in-process embedder (EM6).
