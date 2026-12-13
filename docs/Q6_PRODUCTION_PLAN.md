# Q6 production plan (2026-12-10, overnight run until 10:00)

Historical plan. Outcome: q6-rc1, then q6-rc2 in production since 2026-12-13 (Q6_DEPLOYMENT.md).

**Goal.** Q6 (UD-Q6_K_XL) on 2x P5000 as a production replacement for upstream Strata:
- context up to the model maximum (262,144, as production is configured);
- prompt reading at or above production at every length;
- decode at or above today's (about 110 t/s greedy with MTP);
- multi-turn reuse;
- an OpenAI API.

Owner rules for this phase:
- **int8 activations stay the default**; `WM_ACT=x2` (near-exact, E091) is an option, decided when everything is in place.
- Any technique that improves quality a lot for little cost ships as an **option**, with its KL vs wm-ref and its cost measured. Examples: KV precision, x2 activations.
- Accuracy rules, ABBA run packages and revert switches as in AGENTS.md.

## State at the start

| Area | State |
|---|---|
| Decode | 115 / 119 / 108 emitted t/s (code / JSON / prose, MTP, int8) |
| Prompt reading | chunked prefill (A4): 2,016 tokens 9.98 → 5.14 s TTFT (A4-4), about 390 t/s; production about 960 t/s at 30K |
| Context | 2,048 (dense attention). QSA indexer: wm-ref and kernels on `mvp-ctx` (193c307), engine integration WIP on `mvp-ctx-wip` (c5b9597) |
| API | Python compatibility API passed live (A2-LIVE). Native Rust API on `production-rust-api` (f7dffd0): needs tests |
| Multi-turn | thinking-on chats re-read the whole conversation (no state snapshot; API_STATUS Q1) |
| Quality | int8 5.2e-3 KL vs exact Q6 math (4.1e-3 of that error vs BF16 is the Q6 weights); x2 1.9e-7, x3 / f32 ~4e-13 |

## Workstreams, in order of production value

### P1. Long context (QSA), the release blocker
1. Merge `mvp-ctx` and `mvp-ctx-wip` into main. Below 2,051 keys the output stays bitwise unchanged (window-test, L4 ids, L5).
2. Finish the engine path:
   - capacity from `--max-context`;
   - `QsaDevState` per attention layer and card;
   - indexer keys and selection in decode, verify windows (with rollback) and chunked prefill;
   - sparse attention;
   - MTP drafter past 2K.
3. Validation:
   - wm-ref (CPU, overnight background) on a ~4K teacher-forced sequence: KL of the engine past 2K, selection-set agreement;
   - R0 HF vs wm-ref on the RTX host when it is back.

### P2. KV memory and capacity
- Per card and token over the 10 attention layers, half the KV heads: f32 20 KB, f16 10 KB, int8 about 5 KB.
- Free VRAM after weights: about 1 GB (card 0, drafter) / about 2 GB (card 1).
- Plan:
  - **f16 KV** behind a switch, measured against f32 by KL; default if its KL is negligible against int8 activations' 5e-3;
  - **int8 KV** option;
  - **host-RAM KV tier**: recent window resident, older rows in pinned host memory. QSA reads at most 2,051 rows per query, so selected rows are gathered over PCIe; the gather cost is measured.
- A capacity planner chooses the resident rows from measured free memory.

### P3. Prompt reading (target: ≥ 1,000 t/s at 2K–32K; above production at every length)
Ranked from the A4 profile (experts 35%, GatedResidual 26% before its GEMM form, GDN row loop, attention in 8-row sub-batches, PCIe exchange 7%):
1. **GDN chunk kernel.** The recurrence is stepped inside one kernel over the chunk's rows (same order, bitwise with the row loop); convolution over the chunk.
2. **Experts:**
   - launch only occupied tiles (a device-built tile list);
   - then a faster Q6_K x f32 GEMM: register tiling and a cheaper decode.
3. **Bigger chunks (512).** Lean scratch; fit measured with MTP.
4. **Prompt attention for long context:**
   - batched selection for the chunk;
   - attention kernel over many rows per launch (flash-style, dense below 2K, sparse past it);
   - the quadratic indexer scoring with an int8 option.
5. **Exchange:** overlap the two per-layer all-reduces with compute (half-chunk pipelining), or reduce their size.
6. **Host-side prepare** (embeddings, PLE rows) overlapped with the previous chunk; MTP prompt fill measured.

### P4. Context management (multi-turn)
1. **Prompt-end checkpoints.** Snapshot of the recurrent state (GDN, conv, PLE history, MTP rows) at the end of each prompt, kept in host RAM, restored when the next prompt shares that prefix. The KV rows before the point stay valid.
2. **Prefix cache across conversations** (owner: trade RAM for speed): KV rows plus checkpoints in host RAM, keyed by token prefix, LRU.
3. Check: first logits after restore bitwise equal to a cold run; TTFT cold vs restored (ABBA).

### P5. Decode
- Device-side sampling (top-64 on the GPU) so sampled ≈ greedy speed.
- MTP depth/gate retune on the cheaper verifier.
- Decode cost at long context (sparse attention t/s at 8K / 32K / 128K).

### P6. Quality options (each with KL vs wm-ref, R0 BF16 where available, and cost)
`WM_ACT=x2` (activations), f32 / f16 / int8 KV, indexer scoring precision. Documented as a table in CORRECTNESS.md.

### P7. API and release
- Native Rust API:
  - tests: unit tests, protocol tests against a mock engine, live smoke against the real engine;
  - then merge.
- Production launcher and config: max context, KV tier, GPU lock, no production files touched.
- Release gate:
  - L0–L5;
  - KL vs wm-ref at 2K and past 2K;
  - API smoke;
  - ABBA against production at 2K / 8K / 32K / 128K: TTFT, prompt t/s, decode t/s;
  - tag `q6-rc1`.

## Overnight order
P1 merge, then the overnight wm-ref long run started (CPU) → P3.1 GDN chunk kernel → P1 engine completion → P2 f16 KV → P3.2 / P3.3 → P4.1 → P5 sampling → P7 tests. Each item: register, implement behind a switch, correctness check, ABBA, keep or revert, commit, push.
