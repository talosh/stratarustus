# M3 decode improvements: consolidated log for independent review

State: 2026-12-09, HEAD c8b4a56 (code). Parked at the owner's request for an independent review.

- **Workload.** Qwen4 35B-A3B UD-Q6_K_XL on 2× Quadro P5000 (sm_61), Westmere host. Single-stream greedy decode, T = 1, no MTP.
- **Rows.** Each row has its own entry in `EXPERIMENTS.md` (hypothesis, method, numbers, decision) and, where noted, a run directory under `bench/runs/`.
- **Speed metric.** `strata-wm generate` median forward ms/token over 128 generated tokens (12-token prompt) unless stated. E035/E038 used wall t/s from `bench/m5/q8_planes.py`.

## 1. Where decode speed came from

| Step | Commit | Change | Decode | Correctness evidence |
|---|---|---|---|---|
| v0 (E028) | 2b490a9 and earlier | One card, experts copied from host per token | 0.42 s/token | argmax 16/16 vs upstream oracle |
| E029 | d8dacbe | Two cards, layer split K = 21, all weights resident | 20 t/s | bit-identical to v0 |
| E030 | d8dacbe | Device MoE (routing on GPU, grouped Q6_K experts); dense Q8_0 on DP4A | 36.3 t/s | MoE L0 rel 1.6e-7, routing identical; oracle 16/16 |
| E031 | 13b19dc | PLE on the device | 44.9 t/s | layer-1 tap rel 1.2e-4 (summation order); 16/16 |
| E032 | 5dfeac7 | MoE activations in shared memory | 45.8 t/s | L0 rel 1.7e-7 |
| E035 (owner) | 71de210 | Q8 "planes" layout for dense DP4A (`WM_Q8_PLANES=1`) | 48.87 wall t/s | bit-identical, 202 positions |
| E037 (owner) | c88c054 | Warp-count sweep: keep 4 | — | bit-identical |
| E038 | a962d80 | Fused shared-expert gate/up/SwiGLU on planes | 49.06 wall t/s (+0.45%) | bit-identical (kernel, taps, logits) |
| **E039** | 08ec2a2 | **H2: every layer split over both cards (`--tp`)** | **62.9 t/s** (15.89 ms) | as close to the f32 reference as v1 at every depth; oracle 16/16 |
| E040 | 359a4e8 | Mapped-host all-reduce (kernels read/write pinned slots) | 67.9 t/s (14.74 ms) | bit-identical to E039 |
| E041 | 9a90969 | Q6_K experts padded to 212-byte blocks, 32-bit loads | 68.5 t/s (+1%) | not bit-identical: greedy ids diverge at token 62 (top-2 margin 0.17 logit); oracle 16/16 |
| E043 | a01f605 | Explicit per-device streams; device-resident positions; whole-token two-card CUDA graph (`WM_GRAPH=1`) | unchanged (GPU-bound); host enqueue 9.4 → 0.5 ms | bit-identical |
| **E044** | c8b4a56 | One-warp routing kernel; shared-expert gate merged into the router; padding default | **69.9 t/s (14.31 ms)** | bit-identical to E041 |

Upstream reference B2 (`BENCHMARKS.md`) is 60.4 t/s on decode512, with MTP speculation. Our 69.9 has no speculation. The workloads are not identical: B2 is the section-20 suite through the server, ours is a CLI greedy run. The like-for-like comparison is still pending (§6).

**Best configuration:**

`WM_Q8_PLANES=1 WM_GRAPH=1 strata-wm generate --gpus 0,1 --tp --tokens … <trunk40-UD-Q6_K_XL.gguf> <…-00002-of-00002.gguf>`

## 2. What each kept change does (design notes)

### H2 (E039) — `crates/wm-engine/src/tp.rs`
- **Replicated on both cards:** GatedResidual (attn, ffn, out_hc), router, PLE. Identical inputs, so h stays bit-identical on both cards.
- **Split per card c:**
  - GDN: K heads 8c..8c+7, plus V heads 8c..8c+7 and 16+8c..16+8c+7. Locally this is the j % 8 pattern, so nothing is replicated.
  - Attention: kv head c, q heads 8c..8c+7.
  - Routed experts: ff half c of every expert. Perfectly balanced.
  - Shared expert: ff half c.
  - Output head: vocab half c.
  - Output projections are column-split and produce partial sums.
- **Two all-reduces per layer:** the mixer output and the MoE output, 8 KB each. f32 addition commutes, so both cards end with the same bits.
- **Shards:** `shard_bytes` / `DevMat::shard` cut GGUF rows and block-aligned column ranges. The kernels take head counts as runtime parameters (E034).
- **Memory:** 13.75 GiB per card (13.87 with padding).

### Exchange (E033 → E040) — `Allreduce2` in `crates/wm-cuda/src/lib.rs`
- **Protocol:**
  1. Card c copies its partial into its own mapped pinned host slot (`copy_k`).
  2. It records an event.
  3. The other card's stream waits on that event (cross-device `cudaStreamWaitEvent`).
  4. An add kernel reads the slot straight from host memory.
- **Constraints:**
  - No peer access; that is pathological on this chipset (HARDWARE.md).
  - Two slots suffice; the argument is in the doc comment.
  - `WM_AR_MAPPED=0` selects the DMA-copy version (21 µs).
- **Cost:** ~8 µs per exchange, 80 per token. Skipping the exchanges entirely (timing-only hack) gives 13.76 vs 15.85 ms. That was the copy version; the mapped version recovered about half of that gap.

### Q6_K padding (E041), routing (E044)
- **Padding:** `q6k_pad212` appends 2 bytes per block so blocks are 4-byte aligned. In the `_p` kernels a half-warp owns a block with 32-bit loads and float4 activations from shared memory.
- **Routing:** `moe_route_warp_k` does softmax / top-k / renormalise in one warp. It uses the same `expf` arguments, lowest-index ties and sequential renormalisation as the block version, and is bit-identical, including on forced ties.
- **Router merge:** the router matrix gains the shared-expert gate row (257 × 2048 F32). `gated_add_at` reads logit 256.

### Streams and graphs (E043)
- **Streams:** every wrapper launches on `cur_stream()`, a blocking stream per device, so synchronous copies stay ordered. `WM_LEGACY_STREAM=1` reverts.
- **Positions:** attention and PLE read `pos` from device memory (`attn_decode_at`, `ple_at`). The old APIs upload the position first.
- **`TpEngine::forward` structure:**
  - `prepare`: synchronous uploads of the embedding, PLE rows and position.
  - `body`: every kernel and exchange.
  - `finish`: stream sync, then logits download.
- **Graph mode:**
  - With `WM_GRAPH=1` (taps off), the first token captures `body` from card 0's stream.
  - Card 1 is forked in and joined back by events, so the result is one graph spanning both devices.
  - Later tokens call `prepare` and then launch the graph.

## 3. Null and negative results (kept as evidence, not in the engine)

| Exp | Idea | Result |
|---|---|---|
| E032 | DP4A block-loop unroll 2/4/8 | no gain |
| E036 (owner) | Transposed shared-memory activations for the Q6_K dot | 86.0 → 85.0 µs, reverted |
| E042 | Device-synchronised exchange (sequence counters in host memory, spinning inject), to allow a thread per card | 22–78 µs per round depending on CTA count; engine 15.57 vs 14.57 ms (worse). Polling host memory over PCIe is slow on this IOH. Kernels and test kept (`kernels/xchg.cu`, `xchg2_two_threads`). |
| E044 (a) | Routing fused into the gate/up kernel (every CTA routes) | bit-identical but 95.2 vs 79.9 µs: routing latency is paid per CTA wave before any weight load |

## 4. Parked work in progress

**E045: fold `hc_inject` into the next GatedResidual.**
- **Status:** the patch is in `docs/wip/e045-inject-into-gr.patch`, not applied, not built or tested.
- **What it does:** `gr_a` applies the pending `h + o·inj` with the exact hc_inject arithmetic, writes h to a second buffer for `gr_b`, and the engine ping-pongs the h buffers.
- **Exceptions:** layer 1 keeps the unfused path because PLE sits between the inject and the GR; taps mode stays unfused.
- **Expected:** −80 launches per card per token.
- **Still missing:** the engine wiring in `tp.rs`.

## 5. Where the time goes now (per card, nsys, E041 config; E044 changes ~0.25 ms)

| | ms/token | Note |
|---|---|---|
| Dense Q8 DP4A (planes) + head half | ~4.9 | ~72% of 273 GB/s |
| Routed experts (padded) | ~2.8 | ~145 GB/s |
| GatedResidual, replicated | ~2.4 | latency-bound: 2.2 MB matvecs with per-CTA norm / reduction prologues |
| Router F32 + other f32 matvecs | ~0.9 | replicated |
| Exchange kernels + waits | ~1.3 | |
| Small glue kernels | ~1 | |

About 1,100 kernels per card per token. The GPUs are the bound; the host is not (E043).

## 6. Candidate next steps (ranked)

1. **E045** (parked patch), and more launch fusion of the same kind: exchange copy into the producer epilogue, gated_add into the shared down matvec.
2. **GatedResidual efficiency.** ~2.4 ms per card at ~55% bandwidth, replicated on both cards. Options: fewer, fatter CTAs; or split it over the cards at the cost of extra exchanges.
3. **MTP speculative decoding (M11).** The largest remaining lever: T = 2..4 verify windows reuse each weight read. The DP4A and GatedResidual kernels already take T ≤ 4. Still needed: multi-token GDN with rollback, multi-position attention, and MoE over the union of experts.
4. **Like-for-like benchmark against B2.** The same prompts and the decode512 / json / reason cases through a common harness, before quoting any speedup externally.
5. **Long context:** the QSA indexer beyond 2048 tokens (attention is exact only up to there), and prefill (T > 1 chunks).

## 7. Review checklist (suggested)

- **Correctness of H2 sharding:** the row / column ranges in `tp.rs` `TpEngine::load` against docs/QWEN4_MATH.md head layouts (GDN tiled V order, GQA mapping h / 8).
- **Exchange ordering:**
  - the two-slot reuse argument in `Allreduce2::run`;
  - the event record/wait order;
  - graph capture with cross-device events (`TpEngine::capture`).
- **Bit-identity claims:**
  - routing (`fused_route_gate_up_bit_identical`, ties);
  - E038 / E040 / E043 / E044 engine comparisons (`strata-wm oracle-compare` verdict BIT-IDENTICAL);
  - E041 is the one intentional non-bit-identical change.
- **Accuracy:** `oracle-compare bench/oracle/out/q6-ref-a <run>` (argmax 16/16) and against `wmref-q6` (f32 CPU reference: 25–26/27, mismatches at top-2 margins < 1 logit).
- **Statistics:** the A/Bs are 3–4 interleaved pairs on an otherwise idle machine. E041's +1% and E038's +0.45% are small; repeat them with more pairs if they matter.
- **Safety:**
  - no peer access is ever enabled;
  - no system / driver / power settings were changed;
  - production Strata untouched (off with the owner's OK, STATUS.md);
  - no weights or large artefacts committed (`bench/runs/**/raw/` is ignored).

## 8. Reproduce

```
M=<model dir>; F="$M/trunk40-UD-Q6_K_XL.gguf $M/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
cargo build --release
# L0 kernels (GPU 0; two-card tests need WM_GPUS=0,1)
WM_GPU_TESTS=1 WM_GPU=0 WM_GPUS=0,1 WM_GGUF=$M/trunk40-UD-Q6_K_XL.gguf cargo test --release -p wm-cuda
# accuracy (teacher-forced oracle tokens; ids in the oracle dump's seq / ref_tokens)
WM_Q8_PLANES=1 target/release/strata-wm ref-forward out/h2 --gpus 0,1 --tp --tokens-file <tokens> $F
target/release/strata-wm oracle-compare bench/oracle/out/q6-ref-a out/h2
# speed
WM_Q8_PLANES=1 WM_GRAPH=1 target/release/strata-wm generate --gpus 0,1 --tp --tokens 760,6511,314,9338,369,11751,13,561,6511,314,9564,369 --max-new 128 $F
```

Engine switches are listed in HANDOVER.md ("Engine switches").

## 9. Optimization trials, 2026-12-10 (E046–E076, docs/OPTIMIZATION_TRIALS.md)

Every kept change is **bit-identical** to the path it replaces (logits and 512 greedy ids on the three L4 prompts,
eager and graph; verify windows bitwise vs serial, rollback exact) and was measured with interleaved ABBA pairs
(run packages under `bench/runs/m5-e0NN-*`). Each has an env switch that reverts it (HANDOVER.md).

| Metric (H2, graph, greedy) | Before (E044) | Now | Main contributors |
|---|---|---|---|
| Decode, 12-token prompt | 14.3 ms, 68.4 emitted t/s | **12.84 ms, 77.9 t/s** | E048–E050, E052 (planes / packing / GPU argmax), E061 (exchange + inject fused), E072 (SWAR Q6_K unpack) |
| Decode at ctx ≈ 1950 | 15.5 ms | **14.4 ms** | E071 (shared-K attention scores) |
| TTFT, 512-token prompt | 7.46 s | **2.57 s** | E047 (no head on prompt), E066 / E067 (prompt as 8-row windows), E068, E070, E072 |
| TTFT, 2048-token prompt | 31.7 s | **≈ 11 s** | as above (E070 alone −14% at 2048) |
| Exact lookup speculation (opt-in) | net loss (E058) | **+1.4 / +11 / +2.9%** code / JSON / prose | E059 (grouped window experts, batched router), cheaper rows |

Design notes for the review:

- **Verify windows** (`crates/wm-engine/src/tp/window.rs`): up to 8 consecutive tokens in one pass. Dense
  projections, GatedResidual, router, PLE projections and routed experts run T-wide; GDN, routing and attention
  per row, but attention for all rows in one launch (E070: prep for all rows first; row j reads only positions ≤
  pos[j]). GDN rows chain through state banks; `window_accept(keep)` swaps bank keep−1 in (E057). Prefill uses the
  same path without the head and keeps every row (E066).
- **Grouped experts across rows** (E059, `moe_*_pt_k`): the single-row kernels' bodies with the (row, slot) index as
  the fastest grid dimension, so CTAs reading the same expert run together and L2 serves the repeats. A
  dedup-and-stage version was bitwise but slower (occupancy).
- **SWAR Q6_K unpack** (E072, `q6k_block_dot16`): on sm_61 I2F is quarter rate; the four 6-bit codes of a quad are
  assembled per byte in 5 integer ops and converted exactly with `__byte_perm` into 0x4B0000cc minus (2^23 + 32).
  Values and fma order are unchanged. Build with `-DWM_Q6_SCALAR` for the old unpack.
- **Attention scores** (E071, `attn_score8_k`): a coalesced K tile [32 positions][256] and the 8 q rows of the kv
  head in padded shared memory; thread (position, head) runs the original d-ordered chain. K is read once for 8
  heads instead of once per head with 32-row-per-load thrash.

Rejected tonight (bitwise but no gain, code reverted, patches under `docs/wip/` where useful): f32 register batching
(E062), expert rows-per-warp and L2 prefetch (E063 / E064), shared expert on a side stream (E065), prefill window
graph (E069: the gaps are exchange waits), GDN state in registers (E073), `gr_b` load hoisting (E074), attention V
split (E075). MTP port deferred (E060: projected +5–10% at the window costs of the time).

Where the time goes now (decode, card 0, eager profile, 12.2 ms kernel time per token): routed experts 2.6 ms, dense
Q8 projections 3.5 ms (GDN / attention packed ≈ 91% of 273 GB/s), head 1.0 ms (at bandwidth), GatedResidual 2.2 ms
(latency-bound, both cards), PLE key 0.25 ms (at bandwidth), router 0.43 ms, GDN rule 0.45 ms, exchange + inject
0.66 ms, small kernels the rest.
