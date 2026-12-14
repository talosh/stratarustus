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

No measurable task difference at this size (the suite cannot resolve a 2-item gap). Free text: x2 and x2f share
148 tokens of greedy prefix on average, int8 and x2f 43: the two-plane modes are much closer to each other than
to int8. *Exact arm (to 32K; f32 KV does not fit 96K): pending.*

## Speed (PP-9, binary of commit 01daf05)

Interleaved rotations int8 → x2f → x2 → x2 → x2f → int8, 400 new tokens, 4 runs per cell (spread <= 0.5%),
`bench/runs/pp9/*/rows.tsv`:

| Context | Mode | Prefill t/s | MTP t/s (accepted / drafted) | Greedy t/s |
|---|---|---|---|---|
| 8K | int8 | 1258 | 134.4 (282 / 301) | 70.65 |
| 8K | x2f | 1109 (88.1%) | 135.6 (290 / 296), 100.9% | 69.25 (98.0%) |
| 8K | x2 | 1099 (87.4%) | 121.8 (281 / 307), 90.6% | 63.3 (89.6%) |
| 32K | int8 | 1283 | 93.4 (184 / 258) | 70.0 |
| 32K | x2f | 1131 (88.1%) | 88.8 (179 / 261), 95.1% | 68.6 (98.0%) |
| 32K | x2 | 1124 (87.6%) | 87.7 (189 / 261), 93.9% | 62.8 (89.7%) |
| 96K | int8 | 1209 (TTFT 81.3 s) | 88.2 (188 / 324) | 68.2 |
| 96K | x2f | 1072 (88.7%, TTFT 91.6 s) | 89.4 (200 / 307), 101% | 66.7 (97.8%) |
| 96K | x2 | 1067 (88.2%, TTFT 92.1 s) | 74.3 (157 / 309), 84% | 61.4 (90.0%) |

96K: KV resident in every mode, 2 runs per cell (`bench/runs/pp9-96k`). Greedy and MTP give identical ids in every mode. MTP speed differs between modes partly
through acceptance (different outputs). Before this campaign, x2 prompts cost 2.34x int8 (X2P-3); they now cost 1.14x
(PP-7). The decode gains came from PP-8 (no GR prepasses at T = 1) and the window-path gr_a staging (PP-5).

## Memory

Peak VRAM per card: +26 MiB (x2f), +28 MiB (x2) over int8 at 8K / 32K. The chunk planner counts the extra
per-row scratch: x2f +12.5 KiB per row and card (Qx plane 2 + GatedResidual planes), x2 +13.5 KiB (plus the GR
plane-2 scales); every mode keeps 2048-row chunks at 32K. Activation planes are owned by `QxReg` (Rust) and leave
the registry when their buffer is freed (PP-4).

## Pareto frontier (8K / 32K / 96K)

| Mode | Flips 8K | Pooled KL | Prefill | Greedy | MTP |
|---|---|---|---|---|---|
| int8 (production) | 93878 | 1.43e-2 | 100% | 100% | 100% |
| **x2f** | 984 | 6.45e-3 | 88-89% | 98% | 95-101% |
| x2 | 936 | 4.45e-3 | 87-88% | 90% | 84-94% |
| f32 activations (window prefill) | 816 | 4.10e-3 | — (window path) | — | — |

x3 and f32 activations reach the KV-floor flip count but run the window prefill path, so they are not on the frontier.

Where x2f's remaining cost sits (PP-10, nsys at 8K): the dense prompt GEMMs, at 1.46-1.65x int8 per shape, which is
the two-plane DP4A issue bound (~1.67x); everything else is within 1%. Decode: matvecs +5% (second activation plane
load), GatedResidual now equal (PP-8).

## Rejected / not pursued (measured)

* GR-down split-K (PP-10): GR-down already runs at 88% of the big GEMMs' MAC rate; < 1% of prefill to gain.
* R4T2 tiles (PP-6): slower than R8T2 on every shape, including the grid-starved GR-down.
* Fixed-scale as the cause of x2f's gap (PP-3d): no; route replay shows both modes at ~1e-7 KL apart from flips.
* Subset-family two-plane policies (X2P-4, CPU emulation): every family must be two-plane.
* DP2A in matvecs (PP-1): bitwise x2f, no faster.
* Interleaved int4 [q1 x8 | q2 x8] activations for the T = 1 matvec (PP-1 bench): 1.04-1.08x int8 vs 1.055-1.076x
  separate planes, about 1% of decode, at the cost of a third activation layout: not built.

## Next highest-value work

1. **KV precision** (quality): the f16 KV cache is now the dominant source of router flips (816 of x2f's 984 at 8K).
2. **DP2A prompt GEMM** (speed): q16 = 256 q1 + q2 packed at staging, bitwise x2f, 6-8% faster GEMMs in PP-2's bench,
   ~2% of prefill.
3. x2 decode (adaptive plane-2 staging in the window GR and a fused adaptive T = 1 matvec), only if x2 is to be the
   default quality mode.

## Recommendations

* **Fast**: int8 (production default), unchanged.
* **Balanced: `WM_ACT=x2f`.** 95x fewer router flips than int8, KL vs exact 2.2x lower (pooled), at 88% of
  prefill and 95-101% of MTP decode, +26 MiB per card. Meets the brief's speed targets.
* **Quality: `WM_ACT=x2`.** About 5% fewer flips than x2f, at the same prefill and ~90% decode. The quality step from x2f
  to x2 is small and inside fixture noise on KL; x2f is the better trade unless every flip counts.
* **Beyond x2**: the f16 KV cache is the floor (f32 activations flip as often as x3). A KV-precision option is the
  next quality lever, not more activation planes.
