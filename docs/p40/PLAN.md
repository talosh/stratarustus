# PLAN — Q4 / Q5 experts processed and streamed from RAM (branch `p40`)

Owner request, 2026-12-14: lay the foundation for Q4 and Q5 experts processed on the GPU and streamed from host RAM,
basic CUDA kernels included. Written **without the P40** (on the 2x RTX 6000 host, production running), so this plan
separates what is checked here from what only the P40 host can tell. Ledger: [EXPERIMENTS.md](EXPERIMENTS.md), P004 on.

## Facts the design rests on

| Fact | Consequence | Source |
|---|---|---|
| The Q4 trunk mixes Q4_K / Q5_K / Q6_K expert tensors, Q5 mixes Q5_K / Q6_K | gate, up and down each carry their own type; one kernel set takes every mix | HANDOVER.md, VRAM budget |
| Expert (gate + up + down, 3 x 512 x 2048 weights): Q4_K 1.77 MB, Q5_K 2.16 MB, Q6_K 2.58 MB | VRAM pool in **size classes** (one per distinct blob size); one slot size for all wastes ~19% on Q4 | block sizes, ggml |
| Q4_K blocks are 144 B, Q5_K 176 B: both multiples of 16 | no repacking: RAM holds GGUF bytes, the kernels read them as they arrive | ggml `block_q4_K` / `block_q5_K` |
| The P40 host has 31.3 GiB RAM; Q4 experts (19.9 GiB) + PLE shard (10.7 GiB) = 30.6 GiB, Q5 36.8 GiB | RAM cannot mirror every expert: tiers must be **exclusive** (an expert that never leaves VRAM has no RAM copy) | HANDOVER.md |
| 320 expert uses per token (40 layers x 8) | 1% of uses missing = 3.2 uploads = 5.7–8.2 MB per token | arithmetic |
| Expert types per layer (gate / up / down): Q4 file 4/4/5 in layers 0–15, 4/4/6 in 16–23, 5/5/6 in 24–39; Q5 file 5/5/6 in 0–31, 6/6/6 in 32–39 | three size classes for Q4, two for Q5 | GGUF headers of `unsloth/Qwen4-35B-A3B-GGUF`, read 2026-12-14 |
| Dense tensors are Q8_0 as in Q6. Exceptions: Q4 head Q6_K and token_embd IQ4_NL, Q5 token_embd Q6_K | no new dense GPU kernel for the trunk | same |
| PLE table: IQ4_NL (Q4), Q5_1 (Q5) | host-side decode only | same |

## Design

```
GGUF (mmap) --load--> RAM tier: page-locked blobs of the cold experts, up to --expert-ram
                          |            (past the cap: from the mmap through a page-locked staging ring)
                          v  copy stream, one async copy per miss
VRAM pool per size class: [ fixed slots: hot experts, loaded once | cache slots: LRU over cold experts ]
                          v  slot table (byte addresses per routed slot), passed as a launch argument
kernels: moe_qk gate/up -> down, any of Q4_K / Q5_K / Q6_K per tensor, f32 activations
```

- **Blob** = gate, up, down bytes of one expert, contiguous: one miss is one copy.
- **Per layer:** route on the device, read the 8 ids, resolve them (hit / miss), enqueue the misses, launch the kernels
  behind the copy event. A slot used by the current request is never evicted by it, and copies wait for the compute
  stream's earlier work, so no slot is overwritten while a kernel reads it.
- **Same bytes wherever an expert lives**, so logits must be bit-identical for every budget. That is the main test.
- **Pascal first:** plain sm_61 code, nothing gated on Turing.

## Steps

| # | Deliverable | Checked here by |
|---|---|---|
| 1 | `wm-cpu`: reference decoders for Q4_K, Q5_K and the host-side types (Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL); Q4_K / Q5_K quantisers for test models | bits against ggml's own decoders (fixtures) |
| 2 | `wm-cuda`: `qk.cuh` + `moe_qk.cu` (matvec, gate/up, down), slot-table addressing, 1–8 token rows | L0 against step 1; Q6_K bit-identical to the existing kernel |
| 3 | `wm-engine`: tier planner + slot cache, no GPU code | unit tests, randomised against a naive model |
| 4 | `wm-engine`: RAM tier, copy stream, wiring into the one-card engine; CLI flags | one short run, logits identical across budgets |
| 5 | Tools: test-model overlay, plan printout, routing trace replay (hit rate per budget, no GPU) | used by step 4 |
| 6 | Docs, handover for the P40 host | — |

## Not in this foundation (next, in this order; needs P40 measurements)

1. Pinned timings on the P40: kernels, PCIe copy rate, v0 vs streamed (P002, P010).
2. Routing mass on real prompts (P003) -> hot list, fixed / cache split.
3. Overlap: run the hits while the misses arrive; fetch ahead using the previous token's experts.
4. int8 activations (DP4A) for Q4_K / Q5_K, with their own accuracy test.
5. Prompt chunks (grouped experts), then the one-card H2 engine: graphs, windows, MTP, 96K KV.
6. CPU compute tier for cold experts, only if P003 shows the copies cannot keep up.
