# MVP plan (2026-12-10)

Owner direction: get to an MVP fast with the optimisations we already have, then refine in passes. The MVP gets extra
care in two areas: **prompt reading** and **long context**. Accuracy rules are unchanged (AGENTS.md): int8 activations
stay the default (`WM_ACT=x2|x3|f32` opt-in); speed claims need ABBA run packages; every change has a revert switch.

## Where we are

| Area | State | Gap to MVP |
|---|---|---|
| Decode | Q6 on 2x P5000: 115 / 119 / 108 emitted t/s greedy with MTP (production upstream ~66) | none for MVP |
| Engine protocol | `strata-wm --serve` (b0fcbce): GEN / T / PP / DONE / STOP / RESUME, prefix reuse, sampling with exact speculative sampling; `bench/serve/protocol_check.py` passes | done |
| API, tokenizer, chat format, tool calls | pinned upstream frontend drives the Rust engine; 18/18 live checks and 72 matching direct IDs ([A2-LIVE](../bench/runs/a2-q6-live-20261210/summary.json)) | A2 passed at 2K |
| Context | 2048 tokens: dense attention is the model's exact math only up to the QSA budget (2048 keys + tail); beyond it the indexer picks the keys | **A3** |
| Prompt reading | ~165 t/s (verify-style windows of 8 rows); upstream ~960 t/s at 30K | **A4** |
| Sampled decode | 67 t/s (1 MB of logits downloaded per row) | refinement B1 |

## Phase A: MVP

**A1. Engine protocol.** Done (b0fcbce).

**A2. API front end (about half a day).**
- Run upstream `server.py` from our pinned clone as a separate instance on its own port, with `exe = strata-wm`. Production is not touched.
- Config template under `config/serve/` (no host paths or keys in Git); the local copy lives outside the repo.
- Smoke checks: chat, streaming, thinking on and off, tool calls, cancel, a reused conversation (RESUME), and an over-long prompt (clean error).

**A3. Long context (the model's exact math past 2K).**
1. Reference first: add the QSA indexer to wm-ref (CPU), following the HF code:
   - projection `index_qk_proj`, 4 query heads and 1 key head of 128;
   - keys compressed per group of 4 (mean, norm, RoPE at the group start);
   - scores = relu(q·k) summed over the heads / √128;
   - top 512 complete groups (2048 tokens) plus the open tail.
   Validate it against transformers on the BF16 checkpoint over a sequence longer than 2K (the R0 setup).
2. Engine:
   - KV capacity becomes `--max-context` (no fixed 2048);
   - compressed-key cache per attention layer;
   - indexer scoring and top-k selection on the GPU (radix select over ctx/4 groups);
   - sparse attention over the selected indices, as split-K decode attention.
   Below the budget nothing changes, bitwise.
3. Memory: f32 KV is 40 KB per token over 10 layers, split across the cards. About 1.5 GB per card is free after weights and the drafter, so 32K fits in f32. 64K and up needs f16 KV (A3b, opt-in until it is measured against wm-ref).
4. Checks: L2-style KL against wm-ref at 4K and 16K; window/rollback still bitwise; MTP output still equals plain output; context-overflow handling in the server.

**A4. Prompt reading (the largest MVP item).**
- Measure first: profile the current window prefill at 2K and 8K, to see the split between experts, dense, GDN, attention and launch overhead.
- Then a real chunked prefill path, chunk T = 256–512 rows, each kernel loading its weights once per chunk:
  - dense Q8_0: tiled DP4A GEMM (int8 activations as today; the x2/x3 modes stay available);
  - routed experts: tokens grouped by expert (sort and offsets on the device), one DP4A GEMM per active expert. Every expert's weights are read once per chunk instead of once per token;
  - GDN: chunk kernel, with the recurrence stepped inside one kernel over the chunk (exact same order as the decode recurrence); the chunked-parallel form comes later if needed;
  - attention: flash-style prompt attention, using the A3 selection past 2K;
  - indexer scoring batched for the chunk (DP4A or fp32, measured against wm-ref);
  - PLE rows gathered for the whole chunk in one transfer, overlapped with compute;
  - both cards busy (tensor-parallel as in decode). The MTP drafter cache is filled from the chunk's hidden states.
- Correctness: KL against wm-ref (the summation order differs from the window path, so bitwise against windows is not expected). The first generated token and the decode that follows must match greedy expectations on the L4 prompts.
- Target: at least 1000 t/s at 32K (upstream 960) and TTFT on par with or better than production at 2K, 8K and 32K, by ABBA.

**A5. MVP gate.**
- L0–L5 checks; KL against wm-ref at 2K and 16K; protocol check; API smoke.
- ABBA against production upstream at 2K / 8K / 32K: TTFT, prompt t/s, decode t/s greedy and sampled.
- STATUS / BENCHMARKS / EXPERIMENTS updated. Tag `mvp-1`.

Order: A2 (short), then A3.1 (reference) and A4 measurement in parallel, then A3.2 and the A4 kernels.

## Phase B: refinement passes (each one an E### with an A/B)

| Pass | What | Why |
|---|---|---|
| B1 | Device-side sampling: top-64 / penalties on the GPU, only 64 candidates per row cross PCIe | sampled decode to greedy speed (67 → ~110 t/s) |
| B2 | Prompt reading, round 2: larger chunks, prefill pipelined across cards, PLE prefetch, indexer in int8 | long-prompt TTFT; the indexer grows with the square of the context |
| B3 | 128K–256K: f16 / int8 KV against wm-ref; prefix cache in RAM (owner: trade RAM for speed); Q8 spill policy, chosen by measurement | long context and Q8 target |
| B4 | Decode queue: drafter split over both cards, GatedResidual / router towards bandwidth, PLE in-register widening, MTP depth retune, cheaper `WM_ACT=x2` | decode t/s |
| B5 | RTX 6000: tensor-core (IMMA) GEMMs for the A4 prefill kernels; T005 drafter graphs | the biggest Turing gain is prefill |
| B6 | Quality suite `bench/quality/` (2K teacher-forced, code / prose / JSON / reasoning / multilingual) with wm-ref Q6 / Q8 / BF16 references; recalibrated L3 thresholds | guards every pass above |

Every pass follows the same loop: register it in EXPERIMENTS.md → implement it behind a switch → check correctness (bitwise or KL against wm-ref) → ABBA → keep or revert → STATUS.
