# 256K context, memory hierarchy and VRAM — Q6, 2× P5000

Campaign report covering:
- full 262,144-token context with a host-backed KV hierarchy;
- VRAM efficiency across the engine;
- the 96K–128K prefill and decode speed;
- the embedding service for the memory system, hosted in the engine.

Every experiment has a row in `EXPERIMENTS.md` (C* = context / KV, V* = VRAM, EM* = embeddings, F* = fixes). This
file holds the current state (2026-12-11); Git keeps the history.

## Owner decisions in force

- **f16 KV storage is the default** (C3). Scores, softmax and accumulation stay f32. `WM_KV=f32` is the exact mode.
- The same f16-storage / f32-compute rule applies to the QSA indexer's compressed keys (V10). `WM_QSA_COMP=f32`
  reverts.
- VRAM work may not cost noticeable quality or the current speeds. Every V row is bitwise unless it says otherwise.
- **Embeddings for llama-chat memory are the engine's job** (EM6). `strata-wm --serve` serves them on
  127.0.0.1:8095. llama.cpp's `llama-embed.service` is retired (stopped and masked).
- Embedder priorities: reasonable quality, fast, and in the engine's way as little as possible.

## Results

Fixtures are source-code needle prompts (`bench/ctx/make_fixture.py`) with MTP drafts. The decode column is 400
generated tokens (252K: 64). Each "before" value is the first measurement of the campaign at that size. Every listed
needle answer was correct.

| Context | Prefill t/s, before | Prefill t/s, now | Decode t/s, before | Decode t/s, now | KV during decode |
|---|---|---|---|---|---|
| 8K | 999 | **1,021** | 81.7 | **83.1** | resident |
| 64K | 935.9 (paged) | **1,000.5** | 87.5 (paged) | **94.3** | promoted (C8) |
| 96K | 894.9 | **980.3** | 70.1 | **76.9** | promoted |
| 128K | 851.7 | **957.3** | 57.8 (paged) | **68.6** | promoted (C8b) |
| 252K | 665 | **868.4** | 59.7 | **64.9** | paged (2.5 GiB per card does not fit) |

Upstream Strata at 252K: about 793 t/s prefill.

**Serving.** `strata-wm --serve` matches `generate`: the 128K prompt takes 137 s, down from 167 s (C8c).

**Correctness.**
- The V rows are bitwise, except V10: f16 indexer keys measured KL-neutral and are not bitwise.
- The 8K and 128K token ids are identical across V11–V14.

**Free memory after model load, MiB.**

| Stage | GPU 0 | GPU 1 |
|---|---|---|
| Start of campaign | 544 | 1,422 |
| After V1/V2 | 1,110 | 1,896 |
| Now | **1,742** | **1,798** |

Decode per verify window at 128K is now within ~7% of 8K (27.4 vs 25.5 ms). The remaining t/s gap between sizes
comes from draft acceptance on the text.

## Memory inventory now (`WM_MEM_LOG=1`; MiB per card, GPU 0 / GPU 1)

| Category | GPU 0 / GPU 1 | Change in this campaign |
|---|---|---|
| Routed experts | 12,600 / 12,600 | 12,720: split Q6_K layout, no padding (V7) |
| Dense projections (attention, GDN) | 652 / 652 | |
| Hyper-connection / GatedResidual weights | 349 / 349 | replicated (next target) |
| Vocabulary head | 258 / 258 | asymmetric split costs decode (V4, opt-in) |
| Router + shared-expert gate | 81 / 81 | genuinely f32: no lossless saving |
| Shared expert | 64 / 64 | |
| PLE projections | 40 / 40 | 80: kept BF16 (V11) |
| QSA indexer weights | 25 / 25 | |
| MTP drafter | 370 / 315 | 774 / 0: shared draft head (V5), experts split over both cards (V9) |
| Untracked (CUDA context, allocator) | ~85 / ~85 | 637 / 616: weight arena (V2), VMM arena (V8), stack limit 256 B (V6) |

Session state at 128K:

| Category | GPU 0 / GPU 1 | Note |
|---|---|---|
| f16 KV resident after promotion | 1,295 / 1,290 | |
| QSA compressed keys | 80 / 80 | f16, V10 |
| GDN state | 32 / 32 | |
| GDN verify banks | 94 / 94 | 251 at the start: V1, V12 |
| Prefill scratch | 370 / 370 | released before decode |
| **Free after 400 decode tokens** | **106 / 136** | |

## How the hierarchy works

- **KV storage** (C2, `WM_KV_STORAGE=resident|paged|auto`; auto pages past 64K capacity):
  - The host copy is authoritative: pinned, device-mapped, in 16K-position segments.
  - Decode uses a per-layer page pool. Positions below 2048 are fixed; the rest go through a CLOCK resolve after the
    QSA selection.
  - Prompts use one whole-layer stage per card. The write-back and the next layer's history load overlap compute on
    a copy stream (C4).
  - Paged prompts are bitwise equal to resident ones.
- **Promotion** (C8, C8b, C8c):
  - After the whole prompt, a paged KV is uploaded into resident buffers if it fits.
  - The margin is the decode state still to come: GDN banks not yet allocated, plus 96 MiB for window scratch and
    graphs.
  - Paged decode is ~7% slower at 64K, so promotion is worth it up to 128K.
- **Drafter past 2K** (C5): a ring KV of 2,128 slots read through ring lists.
- **QSA indexer** (V10, V13):
  - f16 compressed keys.
  - Register-blocked scoring: 8 FMAs per shared load instead of 0.5.
  - Top-k is a one-pass 12-bit histogram, refined in shared memory, with ballot compaction. Same selection,
    bitwise.

## Embedding service in the engine (EM6; docs/EMBED.md)

- **Model:** bge-small-en-v1.5, Q8_0 weights, x2 activations. 1 − cos against the exact reference: 2.3e-9.
- **Where it runs:** on the second card inside the engine's CUDA context. It adds +32 MiB while loaded; the
  standalone process needed 98 MiB on a P5000.
- **Residency:** loaded on the first request, released after 60 s idle.
- **Yielding to the engine:** it loads only if 384 MiB stays free. It gives its memory back when the engine plans a
  prefill chunk below 2048 rows or a KV promotion that does not fit (`wm_cuda::guest_release`). Requests then run on
  the CPU (~75 ms per query).
- **Latency over HTTP:** first request 17 ms, then 2.7–2.9 ms.
- **Flags:** `--embed-port N`, `--embed-config FILE`, `--no-embed` (or `WM_EMBED=off`).

## Fixes found on the way

- **C2b:** paged KV map arrays misaligned at odd page counts (CUDA error 716).
- **C4:** the prefetch read the wrong layer's host copy.
- **C8c:** serve promoted the KV after its first 1024-token call. It now makes one engine call per prompt, with
  progress and STOP between chunks.
- **F1:** a 2–3 token prompt panicked in the drafter's prefill pass. Pre-existing; the prefill scratch now has at
  least 16 rows.

## Remaining opportunities (ranked)

1. **Fixed prefill GEMMs.** At 128K, the expert DP4A GEMM is 35% of GPU time and the dense Q8 GEMMs 23%. GDN is 6%,
   GatedResidual 6%, sparse attention 11% and the indexer 7%. Long-context gains now come mostly from the kernels
   shared with short prompts.
2. **Replicated hyper-connection weights**, 349 MiB per card. Sharding needs an exchange per layer.
3. **252K decode.** The KV stays paged because 2.5 GiB per card does not fit. Partial promotion (most layers
   resident) would need ~1.2 GiB more free per card.
4. **Prefill scratch**, 370 MiB per card. Shrinking it losslessly costs speed. It already frees before decode.
5. **Drafter on card 0**, 55 MiB more than card 1. Small.
