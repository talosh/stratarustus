# P5000 activation precision (PP campaign, branch `p5k-prec`)

Goal: raise numerical quality on the two Quadro P5000s (sm_61: DP4A / DP2A, no tensor cores, no BF16) while
keeping as much of production's prompt and decode speed as possible. Q6 weights, resident trunk experts, 96K
primary context. Production defaults are unchanged; every mode here is opt-in.

**How modes are judged** (owner note, 2026-12-14): a mode that raises accuracy is expected to differ from
production, so it is judged by error against the reference and by task quality, not by identity with production.
Bitwise gates apply to the int8 default only. The method is in CORRECTNESS.md, section *Activation-precision modes*.

## Modes

| `WM_ACT` | Activations of the dense projections | Status |
|---|---|---|
| unset (int8) | one int8 plane per 32-block, d = amax / 127 | production; bitwise unchanged on this branch |
| `x2f` | two int8 planes, plane 2 at the **fixed** scale d1 / 256 (clamped); one integer chain I = 256·dot(w, q1) + dot(w, q2), one scale | PP-3; MTP drafter int8 (`WM_MTP_X2=1` opts in) |
| `x2` | two planes, adaptive plane-2 scale (E091); chunked prefill on one-pass kernels (PP-7, `WM_X2_GEMM=two` = X2P-3's two GEMMs + window GR) | opt-in |
| `x2f` + `WM_ACT_PREFILL=x2` (**split**) | adaptive x2 for prompt chunks, x2f for decode / verify (explicit phase guard; every plane read checks the quantiser's mode stamp) | PP-15, opt-in |
| `x3` | three adaptive planes | window prefill only |
| `f32` | f32 activations (E089) | diagnostic |
| exact | `WM_ACT=f32 WM_KV=f32 WM_QSA_COMP=f32` | the reference for KL |

Routed experts already use two fixed-scale planes in prefill (E092 / E107) and f32 activations in decode, in every mode.

## How to read the KL numbers (PP-3d / PP-3e)

Every KL vs exact of a two-plane mode is almost entirely **router flips**: at a near-tie between the 8th and 9th
expert, a tiny difference in the router input picks another expert, and that position's hidden state moves by a
whole expert's contribution. Forcing exact's experts (`WM_ROUTE_REPLAY=<routing.txt>`, eager decode, PP-3d) drops
KL vs exact from 5.8e-3 (x2) / 9.7e-3 (x2f) to **5e-8 / 8e-8** at 2K; int8 stays at 1.2e-3 (its arithmetic error
is real). So:

* a single fixture's KL is a lottery over which flips land: x2f is worse than x2 at 2K (1.02e-2 vs 5.8e-3) and
  better at 8K (3.9e-3 vs 5.3e-3);
* the stable measure is the **number of flips** against exact, plus KL pooled over several fixtures;
* the f16 KV cache alone sets a flip floor: f32 activations and x3 flip exactly as often (72 at 2K, 816-832 at 8K).

| Mode | Flips 2K | Flips 8K | Above the KV floor | Replay KL 8K | KL pooled, 5 fixtures (1280 rows) |
|---|---|---|---|---|---|
| int8 (production) | 18804 | 93878 | — | 9.3e-4 | 1.43e-2 |
| x2f | 122 | 984 | +50 / +168 | 1.9e-7 | 6.45e-3 |
| x2 | 98 | 936 | +26 / +120 | 9.9e-8 | 4.81e-3 window prefill, 4.70e-3 chunk (X2P-3) |
| x3 | 72 | 832 | 0 / +16 | 1.5e-7 | 3.86e-3 |
| f32 activations | 72 | 816 | 0 | 1.6e-7 | 4.10e-3 |

Flips and replay KL: token-by-token decode of every position (`bench/prec/ppreplay.sh`); flips = route choices `WM_ROUTE_REPLAY` overrode, per card and layer, over src-2k / src-8k
(`bench/runs/pp3d/replay-{2k-all,8k}.txt`). Pooled KL: `bench/runs/pp3/kl-table.txt` (src-2k, src-8k, src-32k,
prose-24k, json-24k; 256 score-tail rows each). x2f is x2-class: about 1.4x x2's excess flips, all of it
from the fixed plane-2 scale (CPU emulation: fixed-scale error 1.05-1.38x adaptive per family, attention highest).
**Above x2, activation precision can only remove 26-120 flips; the rest is the KV cache (next lever).**

## Findings

1. **Where the int8 error comes from** (CPU emulation, `WM_REF_QACT` per family, l2-code1, KL vs wm-ref f32): all
   families int8 4.6e-3; each family alone causes most of the damage, because any error that reaches the router
   produces the same near-tie flips. So the gain needs every trunk family in two planes (engine bisection:
   single-family x2f 2.5-6.1e-3 vs all families 2.1e-4, `bench/runs/pp3d/l2.txt`).
2. **No lost plane in x2f** (PP-3d): precision trace (`WM_PREC_TRACE=1`, `WM_PREC_STRICT=1`) shows every Q8 trunk
   projection in two planes in prefill and decode; x2f window prefill = chunk prefill; GR fusion and rows GR make no
   difference; adaptive x2 restricted to x2f's families is byte-identical to x2.
3. **Matvec (decode / verify), PP-1**: x2f costs 1.00-1.13x int8 at T = 1 (the head shard 1.007x), 1.0-1.12x at
   T = 2..4, 1.5-1.9x at T = 8. Adaptive x2 1.14-1.41x at T = 1. DP2A is bitwise x2f and no faster in matvecs.
4. **Prefill GEMM, PP-2 / PP-6** (engine kernel `mmq_x2f_k`, t = 1024): fixed-scale one chain (MODE 0) 1.23-1.76x
   int8 plain, 1.77-1.81x SwiGLU; two chains (MODE 1, bitwise MODE 0) the same plain and 1.67-1.72x SwiGLU (no
   register spill); **fused adaptive (MODE 2) 1.23-1.77x / 1.71-1.81x, error equal to two-pass adaptive** (X2P-3's
   two passes: 2.0-2.6x). Bank conflicts: 2-way on the producer stores only; occupancy is register-bound (2 CTAs).
5. **Kernels, L0** (`crates/wm-cuda/tests/x2f.rs`, `x2a.rs`): every x2f / x2 kernel at least 30x closer to f64 than
   int8 (x2f 1.0-1.6e-5 rel L2, int8 6-10e-4); GatedResidual chunk / window 4-5e-6; plane 1 bitwise int8;
   adversarial blocks finite.
6. **Default int8 of the branch**: score-tail logits byte-equal to the production binary (2K, 8K); `window-test`
   60/60 + rollback 60/60; window timings equal to production.

## Task quality

`bench/qual/tasks.py`, 140 scored items (arith 60, code 24 with hidden tests, JSON 40, needles 8 at 32K and 8
at 96K) plus 24 free-text prompts, greedy:

| Arm | arith | code | JSON | needle 32K | needle 96K | all | McNemar vs int8 |
|---|---|---|---|---|---|---|---|
| int8 | 20 | 23 | 40 | 8 | 8 | 99 / 140 | — |
| x2f | 21 | 24 | 40 | 8 | 8 | 101 / 140 | 5 vs 3, p = 0.73 |
| x2 | 22 | 23 | 40 | 8 | 8 | 101 / 140 | 5 vs 3, p = 0.73 |
| split | 22 | 24 | 40 | 8 | 8 | 102 / 140 | 6 vs 3, p = 0.51 |
| exact (to 32K) | 20 | 23 | 40 | 8 | — | 91 / 132 | 3 vs 3, p = 1.00 |

No measurable task difference at this size (the suite cannot resolve a 2-item gap). Free text: x2 and x2f share
148 tokens of greedy prefix on average, int8 and x2f 43: the two-plane modes are much closer to each other than
to int8. `bench/runs/pptask-split/score.txt`. Next-token NLL on the fixtures' own text agrees: every mode within 0.01 nats/token of exact, none significant (`bench/runs/pp15/nll.txt`, docs/ERROR_LOCALISATION.md).

## Speed (PP-11 DP2A dispatch + PP-15 split; binary prec11)

Interleaved rotations int8 -> x2f -> split -> split -> x2f -> int8, MTP and greedy, 400 new tokens; 8K / 32K two
rotations, 96K and 112K (capacity 128K, the auto residency of the 128K profile) one. `bench/prec/ppspeed6.sh`,
`bench/runs/ppspeed6/summary.md` (`bench/prec/speedsum.py`). A CPU reference job (nice 19) ran during part of the
rotation; the arms interleave, so it loads them equally.

| Context | Mode | Prefill t/s | MTP t/s (accepted / drafted) | Greedy t/s | Peak MiB (card 0 / 1) | greedy == MTP ids | runs |
|---|---|---|---|---|---|---|---|
| 8K | int8 | 1261.8 | 132.6 (1128 / 1204) | 69.95 | 15183 / 15173 | yes | 4 + 4 |
| 8K | x2f | 1131.0 (89.6%) | 132.4 (99.9%) (1160 / 1184) | 68.60 (98.1%) | 15209 / 15199 | yes | 4 + 4 |
| 8K | split | 1107.0 (87.7%) | 124.8 (94.1%) (1124 / 1228) | 68.70 (98.2%) | 15213 / 15201 | yes | 4 + 4 |
| 32K | int8 | 1284.2 | 91.8 (736 / 1032) | 69.30 | 15463 / 15449 | yes | 4 + 4 |
| 32K | x2f | 1152.4 (89.7%) | 87.4 (95.3%) (716 / 1044) | 67.95 (98.1%) | 15487 / 15475 | yes | 4 + 4 |
| 32K | split | 1126.2 (87.7%) | 86.8 (94.6%) (704 / 1036) | 68.00 (98.1%) | 15491 / 15477 | yes | 4 + 4 |
| 96K | int8 | 1206.7 | 86.6 (376 / 648) | 67.80 | 15815 / 15823 | yes | 2 + 2 |
| 96K | x2f | 1088.2 (90.2%) | 88.4 (102.1%) (400 / 614) | 66.45 (98.0%) | 15817 / 15823 | yes | 2 + 2 |
| 96K | split | 1063.1 (88.1%) | 77.0 (89.0%) (318 / 618) | 66.35 (97.9%) | 15815 / 15821 | yes | 2 + 2 |
| 112K | int8 | 1191.0 | 99.7 (454 / 638) | 67.70 | 16095 / 16103 | yes | 2 + 2 |
| 112K | x2f | 1074.9 (90.3%) | 98.0 (98.3%) (464 / 650) | 66.35 (98.0%) | 16097 / 16103 | yes | 2 + 2 |
| 112K | split | 1052.2 (88.4%) | 98.2 (98.5%) (462 / 642) | 66.25 (97.9%) | 16097 / 16103 | yes | 2 + 2 |

* x2f prefill 89.6-90.3% of int8 (PP-9: 88.1-88.7%; the gain is PP-11's DP2A GEMM). split costs a further 2 points
  (87.7-88.4%).
* Greedy decode: split = x2f (97.9-98.2% of int8): decode runs x2f's path. MTP decode depends on acceptance on the
  generated text, which differs between modes; split's 8K and 96K MTP cells have lower acceptance (91% vs 98%, 51%
  vs 65%) on 2-4 runs. *Unresolved*: needs more prompts before a claim either way.
* KV resident in every cell; peaks within 30 MiB of int8; greedy and MTP ids equal in every run; needles pass.

PP-9 (commit 01daf05, before DP2A): x2f 88.1-88.7% prefill, 98% greedy, 95-101% MTP; x2 87.4-88.2% prefill, 90%
greedy (`bench/runs/pp9`, `pp9-96k`).

## Memory

Peak VRAM per card: +26 MiB (x2f), +28 MiB (x2) over int8 at 8K / 32K. The chunk planner counts the extra
per-row scratch: x2f +12.5 KiB per row and card (Qx plane 2 + GatedResidual planes), x2 +13.5 KiB (plus the GR
plane-2 scales); every mode keeps 2048-row chunks at 32K. Activation planes are owned by `QxReg` (Rust) and leave
the registry when their buffer is freed (PP-4).

## Pareto frontier (8K / 32K / 96K / 112K)

| Mode | KL vs exact, pooled (5 fixtures) | NLL vs exact (nats/token) | Tasks | Prefill | Greedy | MTP |
|---|---|---|---|---|---|---|
| int8 (production) | 1.43e-2 | +0.004 (CI spans 0) | 99 | 100% | 100% | 100% |
| **x2f** | 6.36e-3 | -0.001 | 101 | 89.6-90.3% | 98% | 95-102% |
| **split** (x2 prompt, x2f decode) | 4.83e-3 (**-24% vs x2f**, CI -34..-13%) | -0.005 | 102 | 87.7-88.4% | 98% | 89-99% (acceptance, unresolved) |
| x2 | 4.45e-3 | -0.005 | 101 | 87.4-88.2% (PP-9) | 90% | 84-94% |

KL: `bench/runs/pp15/summary.txt` (paired block bootstrap). x3 and f32 activations run the window prefill path and
are not on the frontier.

## Rejected / not pursued (measured)

* GR-down split-K (PP-10): GR-down already runs at 88% of the big GEMMs' MAC rate; < 1% of prefill to gain.
* R4T2 tiles (PP-6): slower than R8T2 on every shape, including the grid-starved GR-down.
* Fixed-scale as the cause of x2f's gap (PP-3d): no; route replay shows both modes at ~1e-7 KL apart from flips.
* Subset-family two-plane policies (X2P-4, CPU emulation): every family must be two-plane.
* DP2A in matvecs (PP-1): bitwise x2f, no faster.
* Interleaved int4 [q1 x8 | q2 x8] activations for the T = 1 matvec (PP-1 bench): 1.04-1.08x int8 vs 1.055-1.076x
  separate planes, about 1% of decode, at the cost of a third activation layout: not built.
* K / V / QSA-key storage in f32 under x2f (PP-13): no reproducible change.
* Q8 / BF16 donor rows for routed expert downs (PP-14, 14b, 14c): with routes forced, 5x the budget closes 5% of
  the Q6-vs-Q8 gap; within budget nothing measurable.
* Layer-22 refit towards BF16 (PP-16): the error sits at the attention-sink position and does not propagate.

## Where the remaining error is (PP-12..17, docs/ERROR_LOCALISATION.md)

* Free-running KL is ~94% route-flip cascade; with the reference's routes forced, Q6 is 1.34e-3 from Q8.
* Per decision: int8 activations add as much error as the Q6 weights (+92%); x2f adds 0.0%. Activation precision is
  done at x2f / split.
* The weight error is spread across depth (residual error grows x1.0-1.24 per layer to layer 23, then flat) and
  across tensors (routed downs: 5% of it at 5x budget). No small byte budget closes it.
* None of it shows on NLL or tasks at the current sample size (~1.3K scored tokens, 140 items).

## Next highest-value work

1. A larger held-out yardstick (10-20K scored tokens of NLL over many documents) before any further quality claim.
2. Per-family weight attribution under route replay (dense families from the Q8 file, routed gate / up), if a
   higher-precision weight variant is wanted; the per-layer curve says to expect a spread, not a hot spot.
3. MTP acceptance under split at 8K / 96K on more prompts.


## Recommendations

* **Fast**: int8 (production default), unchanged and byte-compatible.
* **Balanced: `WM_ACT=x2f`.** KL vs exact 2.2x lower than int8 (pooled), x2-class router behaviour, 90% of prefill,
  98% greedy, 95-102% MTP, +26 MiB per card. Meets the brief's gates.
* **Quality (96K): `WM_ACT=x2f WM_ACT_PREFILL=x2`.** 24% lower KL than x2f (significant), x2's quality at x2f's greedy
  decode, 88% of prefill (gate >= 85%). MTP parity is not yet established (acceptance-dependent cells).
* **128K fallback**: the same switches; 112K prompt at 128K capacity runs resident with MTP in all three modes
  (peak 16.1 GB per card).
* None of the modes differs measurably from int8 on NLL or the task suite at the current sample size.
