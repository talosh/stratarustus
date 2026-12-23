# Where the error lives: method and findings (Q6 on 2x P5000; reusable for Q4)

Branch `p5k-prec`, EXPERIMENTS PP-12..PP-17, 2026-12-14. Model Qwen4-35B-A3B; the engine runs UD-Q6_K_XL. This note
records **how to measure** where a quantised model's error comes from, and what the measurements showed for Q6.
A Q4 (or any other weight format) study should rerun the same steps: section *Recipe*.

## References

| Name | What | Where (outside Git) |
|---|---|---|
| RB | CPU `ref-forward` (wm-ref, f32/f64 arithmetic) on the **BF16** trunk (`trunk40-BF16.gguf`, converted from the original safetensors) | `/mnt/StorageMedia/agent/pp-weights/rb-bf16-cpu/src-2k` |
| RW | the same on the **UD-Q8_K_XL** trunk | `/mnt/StorageMedia/agent/pp-weights/rw-q8-cpu/src-2k` |
| R6 / `none` | GPU engine, **Q6**, exact arithmetic (`WM_ACT=f32 WM_KV=f32 WM_QSA_COMP=f32`) | `/mnt/StorageMedia/agent/pp-weights/tf/none` |

Every reference uses the PLE shard of the Unsloth Q6 file. Fixture: `src-2k` teacher-forced (2,048 tokens, logits
for the last 257 positions; the CPU references take ~1.9-2.2 s per position on 16 Westmere threads, ~70 min).
Each dump holds `logits.bin`, `routing.txt` (routing v2: exact expert ids and f32 weights per position and layer,
with a token hash) and `taps.bin` (the residual stream after every layer, every position).

## Four instruments

1. **Route replay** (`WM_ROUTE_REPLAY=<reference routing.txt>`, PP-12). The test model's MoE layers use the
   reference's experts and weights (`moe_route_forced`). This removes the **route-flip cascade**: without it any
   tiny difference flips a near-tie expert choice and the run then follows its own trajectory. Replay checks the
   header hash against the fixture, refuses partial coverage, and reports identical / order-only / changed
   decisions. Self-replay is byte-identical (PP-12 control).
2. **Tap curve** (`bench/prec/tapcurve.py <ref dump> <dump>`, PP-17). The median and p90 relative L2 of the
   residual stream per layer, over positions >= 4 (past the attention sink), plus position 0 separately and the
   growth per layer. With routes replayed, this shows the layer where error enters or grows.
3. **Paired KL** against a reference (`bench/oracle/kl.py`; `bench/qual/kl_paired.py`, block bootstrap): for
   arm-vs-arm decisions on the same rows.
4. **Next-token NLL on the real text** (`bench/prec/nll.py`, paired block bootstrap pooled over fixtures). KL to a
   reference cannot tell "worse" from "different"; NLL can.

Arms that change weights: `WM_DOWN_DONOR` + `WM_DOWN_DONOR_SET` (routed-expert down rows from a Q8_0 or BF16
GGUF, per expert), `WM_Q6_PATCH` (zero-byte re-encoded Q6_K blocks from `strata-wm q6-refit`). The calibration
behind a ranking is `WM_CALIB_MOE` (E[a²] per expert channel over a calibration set) and `strata-wm expert-delta`
(per-column weight error vs a donor). Always include a **random control** of the same size.

## Findings (Q6)

### 1. Free-running KL is mostly the route-flip cascade

The router has many near-ties (median rank-8/9 logit margin 0.028; 0.011 at the decisions that flip). Free-running
KL vs RW, src-2k: exact Q6 2.30e-2, x2f 2.19e-2, int8 2.58e-2 (PP-14). With RW's routes forced the same Q6 is
**1.34e-3** (PP-14c): ~94% of the free-running number is cascade. Even the Q8 model is KL 1.5e-2 from BF16 when
both run free (`bench/runs/pp17/rb.txt`).

### 2. The cascade costs no measurable quality

NLL on the fixture's own text, nats/token (`bench/runs/pp15/nll.txt`, `bench/runs/pp17/rb.txt`):

| Arm | vs exact Q6, 5 fixtures / 1,280 tokens | vs BF16 (RB), src-2k / 256 tokens |
|---|---|---|
| Q8 CPU (RW) | — | +0.0037 (-0.010 .. +0.016) |
| Q6 exact | 0 | -0.0034 (-0.045 .. +0.036) |
| Q6 int8 (production) | +0.0038 (-0.0035 .. +0.0114) | -0.0010 (-0.026 .. +0.022) |
| Q6 x2f | -0.0007 (-0.0075 .. +0.0055) | -0.0018 (-0.024 .. +0.019) |
| Q6 split (PP-15) | -0.0055 (-0.0119 .. +0.0004) | — |
| Q6 x2 | -0.0047 (-0.0108 .. +0.0011) | — |

All within about 0.01 nats/token of each other, none significant. Tasks (140 items): int8 99, x2f 101, x2 101,
split 102 (McNemar vs int8 p >= 0.5). **The yardstick is the limit now**: resolving 0.004 nats needs ~10x more
scored tokens (a held-out NLL set of many documents, 10-20K tokens).

### 3. Per decision, with routes forced: weights ~ int8 activations, x2f adds nothing

KL vs RW with RW's routes forced, src-2k, 257 rows (`bench/runs/pp14/kl-rw-replay.txt`):

| Arm | KL vs RW | Paired vs Q6 exact (95% CI) |
|---|---|---|
| Q6 weights, exact arithmetic | 1.34e-3 | — |
| + x2f activations | 1.34e-3 | +0.0% (-0.1 .. +0.2) |
| + int8 activations | 2.57e-3 | +92% (+69 .. +110) |
| Q8 down rows, top 256 routed experts (~31 MiB per card) | 1.33e-3 | -0.8% (-1.8 .. +0.3) |
| Q8 down rows, top 1,280 (5x the budget) | 1.27e-3 | **-4.9% (-7.8 .. -1.7)** |
| Q8 down rows, 1,280 random experts | 1.36e-3 | +1.5% (-2.1 .. +5.1) |
| Layer-22 refits (hot / all) | 1.34e-3 | 0.0% |

* Q6 weights cost about 1.3e-3 KL per decision against Q8; int8 activations add about as much again; x2f's
  activation error is invisible next to the weights. **Activation precision is finished at x2f.**
* The routed down projections hold a small slice of the weight gap: even 5x the memory budget closes 5%. The
  ranking carries signal (top beats random) but the gap is spread over many tensors.

### 4. The weight error is spread over the depth, not concentrated

Tap curve, Q6 exact with RW's routes forced vs RW (`bench/runs/pp14/tapcurve-rw-replay.txt`): median relative L2
of the residual 5.9e-3 after layer 0, growing x1.0-1.24 per layer to 3.4e-2 at layer 23, flat (2.7-3.0e-2) from
there to the last layer. No single layer dominates; the largest steps are layers 2, 3, 5, 11-13 and 17. Layer 0
alone already carries ~20% of the final error (*guess*: tensor types that differ between the two files at the
input end; check with a per-tensor type diff). Against BF16 the curve is the same (section *PP-17*).

### 5. Activation-energy rankings mislead: the layer-22 sink

The calibrated score E[w² a²] put 96% of the weight on one column: layer 22, expert 140, channel 137 (activation
8,963). That activation fires **only at position 0** (the first token, the attention sink). Fixing it does what it
should (zero-byte refit: column error vs BF16 4.9e-4 -> 8.4e-6, identical in effect to the BF16 donor) and changes
nothing downstream (KL 3e-6 vs unpatched; paired vs RW +0.0-0.1%). A random single-expert swap moves the logits
1000x more (KL 4e-3, all cascade). Rank by measured downstream effect under replay, not by summed energy, and
exclude the sink positions from calibration.

### 6. K/V/QSA storage

With x2f activations, f32 K, V or QSA keys make no reproducible difference (PP-13, paired bootstrap CIs span 0).

## PP-17: per-layer curves

Median relative L2 of the residual stream after each layer, positions >= 4, src-2k teacher-forced, the
reference's routes forced (`bench/runs/pp17/curves.txt`, all layers):

| Layer | int8 vs exact Q6 | x2f vs exact Q6 | Q6 vs Q8 (RW) | Q6 vs BF16 (RB) |
|---|---|---|---|---|
| 0 | 9.1e-3 | 2.5e-5 | 5.9e-3 | 6.1e-3 |
| 5 | 1.2e-2 | 4.9e-5 | 1.1e-2 | 1.1e-2 |
| 10 | 1.4e-2 | 6.2e-5 | 1.4e-2 | 1.4e-2 |
| 15 | 1.7e-2 | 1.1e-4 | 1.9e-2 | 1.9e-2 |
| 20 | 2.1e-2 | 1.3e-4 | 2.6e-2 | 2.6e-2 |
| 23 (peak) | 3.4e-2 | 2.0e-4 | 3.4e-2 | 3.3e-2 |
| 30 | 2.6e-2 | 1.4e-4 | 2.9e-2 | 2.8e-2 |
| 38 (last tap) | 2.6e-2 | 1.4e-4 | 3.0e-2 | 2.8e-2 |

* **Q6 weights vs BF16 = Q6 vs Q8** within 1-8% at every layer: Q8 is a faithful stand-in for BF16, and the Q6
  error is the Q6 rounding itself.
* **int8 activations put in as much error per layer as the Q6 weights**, with the same shape (more at layer 0, where
  the input embedding is quantised: 9.1e-3 vs 5.9e-3). This is the per-layer view of finding 3's +92%.
* **x2f's activation error is ~200x below the weight error at every layer** (2.5e-5 -> 2e-4).
* All three curves grow steadily to layer 23 and then shrink slightly: the second half of the stack does not
  amplify error. No layer stands out; a fix has to cover many layers.

## Recipe for a new weight format (e.g. Q4)

1. **References**: RB (BF16) is the target; RW (Q8) is the faster second reference. Both exist for src-2k; add
   fixtures with `strata-wm-tools ref-forward <out> --tokens-file <f> --logits-from <p> <trunk.gguf> <ple.gguf>`
   (`WM_REF_THREADS=16`, ~2 s per position).
2. **Test model, routes forced, taps on**: `WM_ROUTE_REPLAY=<ref>/routing.txt strata-wm ref-forward <out> --gpus 0,1
   --tp --tokens-file <f> --logits-from <p> <trunk> <ple>` with exact arithmetic (`WM_ACT=f32 WM_KV=f32
   WM_QSA_COMP=f32`) to isolate weights, then with the production activation mode. Templates:
   `bench/prec/pp17.sh`, `pp17b.sh`, `pp14c.sh`.
3. **Curve and per-decision KL**: `tapcurve.py <ref> <run>`; `kl.py <ref> <run> --from <p>`. Compare with this
   note's Q6 numbers (1.34e-3 KL vs RW; 3e-2 residual median at the last layer).
4. **Attribute**: if the curve shows steps, swap that layer's or family's tensors from the donor (Q8/BF16) and
   measure the step's disappearance under replay. Rank candidates by measured KL drop per MiB with a random control.
5. **Decide on quality, not distance**: free-running NLL on held-out text (`nll.py`, paired bootstrap) and the task
   suite (`bench/qual/tasks.py`). Expect the cascade to make any two formats look ~1e-2 KL apart free-running.

Fixtures: `/mnt/StorageMedia/agent/stratarustus-ctx/{src-2k,src-8k,src-32k,prose-24k,json-24k}.tokens`.
Donor and reference files: HANDOVER.md, *Model files*.
