# NEXT PLAN (paused 2026-12-10)

Where the engine stands after the MTP and window work (E077–E087), what is still open on the speed side, and the
plan for the next phases (Q8, prefix cache, context / attention / KV). The owner paused the work here to review it.
Raw evidence for each entry is in `EXPERIMENTS.md`.

## 1. State at the pause

- **Default decode (Q6, `--tp`, `<model>/mtp-rt` present):** MTP speculation with confidence-gated chains (depth 3,
  cumulative probability ≥ 0.5). Greedy output is identical to plain decoding: L5 passed 40/40 (E082), and the
  window / rollback tests are bitwise.
- **Throughput:** 115.1 / 119.0 / 108.2 emitted t/s on code / JSON / prose (plain 76.8 / 74.9 / 75.9); TTFT +4–5% vs plain. `WM_SPEC=off` gives plain greedy decoding.
- **Every change has a revert switch:**

  | Switch | Reverts |
  |---|---|
  | `WM_SPEC=off` | MTP speculation |
  | `WM_MTP_DEPTH` / `WM_MTP_MIN` | Chain depth / gate |
  | `WM_MTP_ROWS=0` | Batched drafter rows |
  | `WM_WIN_STAGE=0` | Staged window prep |
  | `WM_Q8T_SMEM=0` | Shared-memory T-row matvec |
  | `WM_GR_PRE=0` | GatedResidual prepasses |

  `WM_MTP_SIDE=1` turns on the rejected side-stream prompt passes (opt-in only).

## 2. This session's speed items (1–3 and 5 of the agreed list)

| Item | Experiment | Result |
|---|---|---|
| 1. Cheaper drafter | E084 | Profiled first: the drafter passes are GPU-bound (draft head 382 µs at ~230 GB/s); the host gap was the trunk's window prep. Staged async prep, bitwise: small gain. |
| 2. Shared experts across window rows | (E085 notes) | Dropped with evidence: L2 already serves the shared reads; the grouped kernel runs below the unique-expert floor. |
| 3. Per-row window costs | E085, E086 | T-row planar matvec with shared-memory activations: T4 window 27.0 → 22.5 ms (head 1.57 ms at T4 was load-bound). GatedResidual prepasses: T8 37.9 → 36.3 ms. Both bitwise. |
| 5. TTFT | E087 | Drafter inputs via pinned staging: 512-token TTFT 2.47 → 2.41 s. Overlapping drafter prompt passes on a side stream made it worse (2.58 s) and is opt-in only. |

Bundled ABBA A/B (4 pairs, 512 new tokens, `bench/runs/m5-e084-87-{code1,json,prose}-20261210`), ids identical in every arm:

| Prompt | plain (`WM_SPEC=off`) | E083 | now (E084–E087) | now vs plain |
|---|---|---|---|---|
| code | 76.8 t/s, TTFT 756 ms | 107.7, 885 ms | **115.1, 786 ms** | +50% |
| json | 74.9, 3097 ms | 111.9, 3701 ms | **119.0, 3252 ms** | +59% |
| prose | 75.9, 1956 ms | 101.9, 2338 ms | **108.2, 2055 ms** | +43% |

## 3. Open speed items (not started)

- **Retune depth and gate after E085/E086.** Windows got cheaper (T4 −17%), so deeper chains may now pay. Re-run
  the E080 sweep: depth 3–5, `WM_MTP_MIN` 0.3–0.6.
- **Drafter head (45% of a drafter pass).** Options, all of which change drafts only, never output:
  - split the 40,525-row head over both cards (exact; card 1 idles during drafting; about 1%);
  - a smaller or lower-precision draft head (about 1.5%; acceptance must be re-measured).
- **TTFT:** the drafter's prompt passes still add about 0.11 s per 512 tokens. Options:
  - fill the drafter cache only for the last N prompt positions (changes drafts, not output; measure acceptance);
  - run the drafter's prompt passes on card 1, if memory allows a second drafter copy.
- **Cross-card exchange waits:** card 0 idles about 30% of a window's span waiting on the exchange. Better
  card-load balance or fewer exchanges per layer is the largest remaining structural lever.
- **Single-token path (plain mode and the last prompt token):** synchronous uploads, same fix as E084.

## 4. Phase plan agreed with the owner

### 4.1 Q8 (UD-Q8_K_XL) next, before context work

**Why first:** Q8 brings in the most new machinery. It is better to have Q6 and Q8 both streamlined on one
engine before the context and attention work, which depends on the VRAM budget Q8 leaves.

**What changes:**
- **Memory:** the Q8 trunk is 38.8 GB (routed experts 34.2 GB) against 2 × 16 GiB of VRAM. Upstream fits 98.6% of
  routed mass on the GPUs (ROADMAP targets), so a small expert spill to host RAM is needed. The plan:
  - choose resident experts by measured routing frequency;
  - handle the rest from pinned host memory, by a CPU expert path and/or prefetch over PCIe 2.0 (~6 GB/s);
  - measure hit rate and stall time per token.
- **New kernels:** attention, SSM and the shared expert are BF16 in Q8, so they need BF16 dense kernels
  (or planes-style repacks) and the Q8_0 expert kernels for the trunk.
- **Drafter:** about 1 GiB on card 0 still has to fit. Options are to move it to card 1 or shrink the draft head.
- **Gates:**
  - oracle comparison (L1–L4) against the deterministic upstream Q8 run;
  - L5 for MTP on Q8;
  - ABBA speed against the upstream B2 baseline.

### 4.2 Prefix / session cache in host RAM (after Q8, before long context)

- **What:** snapshot the full decode state after a prefix: KV, GDN recurrent and convolution state, PLE token
  history, and the drafter's KV. Restore it when a new request starts with the same tokens, so a repeated system
  prompt or a growing chat history skips prefill.
- **Size:** about 60–120 MB per snapshot at 2K context and 1–3 GB at 32K. Generous RAM makes many snapshots
  affordable.
- **Why it ranks high:** it is exact (state restore), which is what L6 checks (cache hit == cold run, exact
  logits), and it is the biggest TTFT win for chat-style use (2048-token prefill is 11.4 s today).

### 4.3 Context, attention and KV (after Q8)

- **Context length:** past 2048 needs the QSA indexer (attention's top-k selection; `docs/OPTIMIZATION_TRIALS.md`).
- **KV size today:** FP32, about 20 KiB per token per card: 40 MiB at 2K, 640 MiB at 32K, 2.5 GiB at 128K,
  5 GiB at 256K.
- **Precision policy (accuracy first):**
  - FP32 stays the reference and the default for as long as it fits.
  - FP16 KV is the measured candidate. It should be close to lossless, because q and k are RMS-normalised before
    caching; it needs L3 KL and L6 retrieval checks before any use.
  - 8-bit KV only as an explicit opt-in.
- **Using host RAM:** a full-precision KV tier in RAM behind a VRAM working set. Over PCIe 2.0 its speed depends on
  how many positions the indexer touches per token, so measure the indexer's selection size and locality first.
  Pinned staging and async copies (the E084/E087 machinery) are in place.
- **L6:** needle retrieval at 32K / 128K / 256K; cache-hit vs cold logits exact.

## 5. Owner decisions (2026-12-10, after the review)

1. Work the open speed items first; the owner's evidence review and trial queue is `docs/EXPERIMENT_HANDOFF.md`.
2. Q8 expert spill: decided empirically. Host RAM is plentiful but the link is PCIe 2.0, so profile CPU-computed misses
   against streamed / cached experts (handoff section 3) and keep whichever wins in ms per emitted token.
3. Prefix cache: optimise for speed and efficiency; RAM may be traded for it (no fixed scope or budget beyond the
   overall RAM budget).
