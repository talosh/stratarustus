# Where the time goes, and what is left to gain (2x Quadro RTX 6000, 2026-12-24)

Measured on branch `speed-survey` (engine 398c176 plus the compaction fixes of 5d8d15f; merged into `seamless-rtx` 2026-12-24), Q6_K_XL, both cards, sampled replies (T 1, top-k 20, top-p 0.95), exact verification.
Data and scripts: `bench/runs/t6k-survey/`. Ledger: T031, T102-T108. Tools: `bench/m5/decode_trace.py`, `decode_rank.py`, `bench/serve/decode_switch_ab.py`.

## The engine in one page

| Phase | Speed now | What limits it |
|---|---|---|
| Prompt (4096-row chunks, INT8 tensor cores) | 8K 3,700, 60K 4,090, 110K 3,930 t/s | both cards 97-99% busy at their **260 W limit**, the highest they allow (1,860 -> 1,620 MHz): only work that saves energy helps |
| Reply, empty context | 267 t/s | verify window on the GPU 82%, drafter 11%, CPU staging and launch 8% |
| Reply at 35K / 60K / 110K | 231 / 227 / 221 t/s | the same, plus sparse attention; also at the power limit (240-257 W, 1,845-1,890 of 2,100 MHz) |
| Reply while a compaction job runs | -33% | the job shares the cards |
| API server (Rust) | 3 ms (8K) to 13 ms (100K) of a 69-85 ms first token on a follow-up turn (`docs/RUST_SERVER.md`) | little to win |

One window = 1 + 2.2 drafted rows on average, 2.5 tokens kept. A further draft costs 1.55 ms: 1.1 ms for its row and 0.5 ms for the drafter pass. Of a pass, card 0 computes for 0.36 ms (the draft head alone 0.08).

A window of 3 rows at 35K before this survey (`decode_rank.py`, 9.6 ms from first to last layer):

| Part | Share | State |
|---|---|---|
| Routed experts | 23% | reads at 500-600 GB/s, close to the card's peak |
| Dense projections, shared expert | 26% | the large ones close to peak |
| GatedResidual (2 per layer) | 17% | bound by latency; weights already in L2 save only 2.4 of 15 us (T103) |
| **Attention over the selected history** | **16%** (19% at 110K) | **waited on memory, most kernels on 3-27 of 72 SMs: T104, T106** |
| Router and routing | 6% | 16-bit weights gave nothing (T105) |
| GDN state, injections, exchange, small kernels | 12% | many launches of 1.5-4 us |

## Where users wait (production log, 16-23 December, totals only)

4,378 replies took 8,825 s: 48% generating, **52% before the first token**. Automated test runs are in there (about 1,300 replies of exactly 35 tokens on one
evening), so read it as a direction: prompt speed matters as much as reply speed. The largest avoidable part, about 580 s of reading text again that shared its
system prompt with the text in memory, has been fixed since 21 December by the anchor checkpoint (SC144-4); none since. The long reads after that date were
evenly spaced test prompts, so there is still no evidence that parking more conversations would help.

## What to do, by value

**Ideas 1 to 5 are settled (2026-12-24, T109-T126, `bench/runs/t6k-draft/`, `t6k-moe/`):** 1, 2, 4 and 5 are built and on by default on the RTX cards; 3 was tried offline and dropped.
The tables above describe the engine before them; together they make replies 18% (empty) to 23% (35K) faster with the same tokens. Work is an estimate of Claude's own time with builds and measurements, from the pace of T104 and T106.

| # | Idea | Gain on replies | Evidence | Work | Output |
|---|---|---|---|---|---|
| 1 | **Attention kernels (T104, T106), window staging (T031), drafter hand-overs over NVLink (T108)** | **+1.8% empty**, **+6.3% at 35K**, +4.9% at 110K (without T108) | measured in the engine, same tokens | **done, on** | identical |
| 2 | **Fitted stop rule, up to 7 drafts (T110)** | **+1.0% empty**, **+2.4% at 35K** | 144 and 96 replies per rule | **done, on** | same distribution, other texts per seed |
| 3 | **A one-pass block drafter** (DFlash2, T109) | +0.8 to +5.8%, half of which idea 2 gives alone | its drafts for our replies are kept less often than the MTP head's (first draft 71 / 67% against 77 / 73%) | **dropped**; again if a checkpoint keeps as many first drafts, or a pass takes <= 0.4 ms | same distribution |
| 4 | **Fewer steps per window (T111-T113), exchanges without events (T115, T118), each GatedResidual split over the cards (T119)** | **+9.2% empty**, **+9.1% at 35K** | measured in the engine, same tokens | **done, on** | identical |
| 5 | **Experts with x in registers (T122), their block without a graph branch (T124), shorter drafter passes (T125)** | **+6.5% empty**, **+5.5% at 35K** | measured in the engine one after the other, same tokens | **done, on** | identical |
| 6 | **Next drafter pass without a round trip through the CPU** (token picked on the card) | up to +0.7% | by arithmetic: about 40 of 386 us per pass after T125, 1.6 chained passes per window | not estimated; the stop rule then needs a conditional node or a wasted pass | identical |
| 7 | **A draft head in 4 bits that only shortlists, exact scores for the shortlist** | about +1% | guess: the head is 82 of a pass's 376 us and at the memory limit; 4 bits for good cost 0.5-0.9% of the tokens (T121) | not estimated | same distribution |

Settings, the owner's choice:

- **Looser acceptance of drafts** (`WM_SPEC_LENIENT`, production runs 0 = exact): 0.3 gave +8.7% on sampled replies (T043, 2026-12-15) with no loss in its five
  answer tests, but it shifts the sampled distribution a little (0.05 total variation per token). Lossy, so it stays the owner's decision.
- **Later compaction.** It starts at 65,536 tokens (`STRATA_SEAMLESS_START`). Replies slow down by only 4% from 35K to 110K, but by 33% while a job runs, so a later start
  means fewer slow replies; the price is a longer re-read (about 25 s at 100K) when a conversation has to be read again.

## Looked at and dropped

- Pulling the next weights into L2 ahead of time (T103); block verification (T102: +0.5% at today's lengths); 16-bit router weights (T105);
  drafter passes as CUDA graphs (T107: launching gets cheaper, waiting longer).
- The injection as the first step of the next GatedResidual (T114: half the card idle); both launches of a split GatedResidual in one (T120: the waiting blocks crowd out
  the memory); a coarse first pass of the output head (a bound that keeps the result exact is about 45 times the real error, so most of the vocabulary would stay).
- Low-bit weights for the drafter (T121: loses more drafts than it saves time); the next weight row of a projection on its way while this one is computed (T123: 10-40%
  slower, memory is the limit there); card 0's drafter kernels launched before card 1's (T126: +0.2 to +0.3%).
- GPU clocks and power: the memory clock cannot be raised (T056) and the cards are at their highest power limit in both phases.
- Prompts: T091-T100 took what the launch shapes had to give. What is left is the GDN recurrence (9.9%) and overlapping two chunks.
