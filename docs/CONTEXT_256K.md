# 256K context and memory hierarchy — Q6, 2× P5000

Campaign report: full 262,144-token context with a host-backed KV hierarchy, and VRAM efficiency across the engine.
Every experiment has a row in `EXPERIMENTS.md` (C* = context / KV, V* = VRAM). This file holds the current state;
Git keeps the history.

## Owner decisions in force

- 2026-12-11: **f16 KV storage is the default** (C3). Scores, softmax and accumulation stay f32: every KV load converts
  to f32 in the kernel. `WM_KV=f32` is the exact mode; `v16` (V f16, K f32) and `k16` (K f16, V f32) are options.

## Memory inventory (C1, `WM_MEM_LOG=1`; `=2` adds peaks)

Q6 UD-K-XL, H2 over both cards, MTP drafter on card 0, 2K prompt; MiB, before → after V1/V2.

| Category | GPU 0 | GPU 1 | Notes |
|---|---|---|---|
| Routed experts | 12,720 | 12,720 | Q6_K padded to 212-byte blocks (E041) |
| Dense projections (attention, GDN) | 652 | 652 | Q8 planes |
| Hyper-connection / GatedResidual weights | 349 | 349 | replicated |
| Vocabulary head | 258 | 258 | half the vocabulary each |
| Router + shared-expert gate | 81 | 81 | f32, replicated |
| PLE projections | 80 | 80 | |
| Shared expert | 64 | 64 | |
| QSA indexer weights | 25 | 25 | replicated |
| MTP drafter | 774 | 0 | |
| **Untracked** (CUDA context 110 MiB + allocator rounding) | 637 → **153** | 616 → **142** | V2 weight arena |
| GDN verify banks | 251 → **126** | 251 → **126** | V1 sized to the window used |
| **Free after model load** | 544 → **1,110** | 1,422 → **1,896** | |

Findings:
- **cudaMalloc rounds every allocation above 1 MiB up to a multiple of 2 MiB** (probe: 100 × (2 MiB + 4 KiB) use
  400 MiB). With hundreds of weight tensors per card this cost ~480 MiB per card. V2 carves the weights from shared
  chunks (first fit, 512-byte aligned): +484 / +474 MiB free, ids identical.
- Card 0 is the binding card (the drafter). With V1 + V2, default f32 KV runs a 64K prompt (842 t/s; it was out of
  memory) and 32K with MTP enabled.

## KV storage (C2)

- `WM_KV_STORAGE=resident|paged|auto` (auto: paged past 64K capacity), `WM_KV_RESIDENT` = pool positions per layer
  and card beyond the fixed first 2048 (default 16384).
- **Host copy is authoritative**: pinned, device-mapped, in 16K-position segments allocated as the context grows
  (cudaHostAlloc measured 0.55 ms per MiB; a 256K f32 history is 10 GiB over both cards).
- **Decode**: per layer a page pool (4-row pages); slots 0..511 hold positions < 2048 permanently (the dense kernels
  address them directly). After the QSA selection a one-block CLOCK resolve (adapted from upstream `kv_stream.cu`)
  makes the selected pages resident, a copy kernel reads missing pages from mapped host memory, and the selection
  lists are rewritten to pool rows, so the attention kernels are unchanged. The prep kernel writes the host copy
  always and the slot only if the page is resident. Rows of one call are tiled so their pages always fit.
- **Prompts**: the pools are released; one whole-layer stage per card holds the layer's history, the resident kernels
  run on it unchanged, and new rows are written back to the host. C4 moves the write-back and the next attention
  layer's history load to a copy stream that overlaps the GDN / MoE layers in between. After the prompt the pools are
  rebuilt with the fixed rows and the most recent pages.
- **Correctness**: 8K, f32 KV — logits bitwise equal to resident with the default pool and with the minimum pool
  (2,056 positions: misses and evictions every step).

## Next

1. C4 measured: overlapped staging, then the 64K → 256K sweep (prefill, decode, hit rates, PCIe bytes).
2. MTP drafter ring KV past 2K (mandatory).
3. QSA compressed keys: 320 MiB per card at 256K (f32); single-owner or split ownership.
4. VRAM: asymmetric head split, drafter vocabulary sharing (84 MiB), Q6_K padding (120 MiB per card), the 349 MiB of
   replicated hyper-connection weights.
