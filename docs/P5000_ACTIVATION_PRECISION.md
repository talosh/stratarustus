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

*pending: `bench/qual/tasks.py`, arms int8 / x2f / exact / prod / x2.*

## Speed

PP-0 production baseline (p5k-s2 db3b305, 400 new, `bench/runs/pp0/speed`): 8K prefill 1242-1285 t/s, MTP decode
134 t/s, greedy 70.6 t/s; 32K prefill 1283-1290 t/s, MTP 93.2 t/s, greedy 70.0 t/s. *x2f A/B pending.*

## Memory

The chunk planner counts the extra per-row scratch: x2f +12.5 KiB per row and card (Qx plane 2 + GatedResidual
planes), x2 +6.5 KiB. Activation planes are owned by `QxReg` (Rust) and leave the registry when their buffer is freed (PP-4).

## Recommendations

*pending*
