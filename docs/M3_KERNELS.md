# M3 kernels: what exists, how each is tested, where the time goes

State on 2026-12-09, commit after 5dfeac7.

The engine is `crates/wm-engine`. Kernels are in `crates/wm-cuda/kernels/*.cu`; build.rs compiles them for sm_61.

GPU tests run only with `WM_GPU_TESTS=1` (`WM_GPU=<dev>`; `WM_GPUS=0,1` for two-card tests). Real-weight tests also need `WM_GGUF=<trunk40-UD-Q6_K_XL.gguf>`.

## 1. Stages so far

| Stage | Experiment | What changed | Decode (greedy, 2x P5000, Q6) | Check vs oracle |
|---|---|---|---|---|
| v0 | E028 | One card. Dense weights resident; experts copied from the host per token; PLE on the host. | 0.42 s/token | argmax 16/16 |
| v1 | E029 | Two cards at K = 21, every weight resident (13.95 + 13.05 GiB). h handed over through the host. | 50 ms (20 t/s) | bit-identical to v0 |
| v1 + device MoE + DP4A | E030 | Routing / top-8 / experts on the device, no host sync per layer. Dense Q8_0 matvecs on DP4A. | 27.6 ms (36.3 t/s) | 16/16 |
| + device PLE | E031 | The host only gathers 16 n-gram rows (8 KB); the rest runs on the device. | 22.3 ms (44.9 t/s) | 16/16 |
| + MoE in shared memory | E032 | Activations staged in shared memory. DP4A unroll tried, null. | 21.8 ms (45.8 t/s) | rel 1.7e-7 (L0) |
| H2 step a | E033 | Two-card all-reduce primitive (no engine change). | — | bit-identical on both cards |
| H2 step b | E034 | GDN / attention head counts become runtime parameters (no engine change). | — | L0 unchanged |
| H2 steps c–d | — | `TpEngine` (`src/tp.rs`): every layer split over both cards. **Builds, not run yet.** | — | — |

Upstream reference: B2 decode512 is 60.4 t/s, which includes MTP speculation with 4 drafts. We have no speculation yet.

## 2. Kernel inventory

Each kernel has an L0 test against wm-ref or a scalar reference. The "measured" column is from the L0 timing tests (median of 50 runs, weights mostly cold since they are larger than L2).

| Kernel (file) | Does | L0 test (`crates/wm-cuda/tests/`) | Accuracy | Measured |
|---|---|---|---|---|
| `gr_a` / `gr_b` (hc_gated_residual.cu) | GatedResidual: grouped RMS × γ, Q8_0 down/up with int8 activations, split-K partials | hc_gated_residual.rs (synthetic, real weights, cold bandwidth) | vs wm-ref, γ fix E021 | 43.8 µs per GatedResidual, vs upstream 82.9 / 70.7 (E025) |
| `quantize_x_k` + `q8_0_matvec_dp4a_k<T>` (q8_0_matvec_dp4a.cu) | All dense Q8_0 projections, T = 1..4 tokens | q8_0_dp4a.rs | vs f32 kernel | T=1: 8192×2048 88 µs (202 GB/s); 2048×4096 49 µs (181); 512×2048 8.2 µs (136); 256×8192 20.5 µs (109) |
| `q8_0_matvec_f32_k` (q8_0_matvec.cu) | Q8_0 with f32 activations (v0 path, kept) | q8_0_matvec.rs | exact-order f32 | — |
| `q6_k_matvec_f32_k` (q6_k_matvec.cu) | Single-expert Q6_K (v0 host-expert path) | q6_k_matvec.rs | vs dequant | 15.7 µs per expert matvec |
| `moe_route_k`, `moe_gate_up_k<NB>`, `moe_down_k<NB,K>` (moe_q6k.cu) | Softmax / top-8 / renormalise; grouped gate+up+SwiGLU; down with weighted sum. One launch each for all 8 experts. | moe_q6k.rs (real layer-7 experts, 4 random trials) | routing identical; y rel L2 1.6e-7 | gate+up 86 µs (160 GB/s), down 47 µs (146 GB/s) |
| `gdn_conv_k`, `gdn_rule_k` (gdn_step.cu) | GDN conv4 + SiLU; delta rule with state S [nv][128][128] in global memory | gdn_step.rs (6 steps, real weights) | o 2–4e-7, state ~1e-7 | 21 µs per layer (rule) |
| `attn_prep_k`, `attn_dec_k` (attn_decode.cu) | q/k norm, partial RoPE, KV append, softmax attention × sigmoid(gate); ctx ≤ 2048 | attn_decode.rs (40 positions) | 6e-7 | 20 µs per layer |
| `ple_mix_k`, `ple_conv_k` (ple.cu) | PLE gate and dilated conv (layer 1) | end-to-end only: layer-1 tap vs host PLE rel 1.2e-4 | summation order | 8 µs |
| elementwise.cu | f32 matvec (router, shared gate, PLE key/value), hc_inject, swiglu, axpy, gated_add, stream_mean | covered via the engine | — | — |
| `Allreduce2` (lib.rs, cudaMemcpyAsync + events) | Two-card sum through pinned host memory, cross-device stream waits, no CPU block | allreduce2.rs | bit-identical on both cards and equal to the host sum, 20 rounds | 21.5–23.8 µs per 8 KB exchange |

## 3. Where one decode token goes now (nsys, 64 tokens, `strata-wm generate`)

Wall time is 22.30 ms/token (44.8 t/s). GPU kernel time is ≈ 21.1 ms. Only one card is busy at any moment (layer split), so these times add up serially.

| Kernel | Share | ms/token | Calls/token | Avg µs |
|---|---|---|---|---|
| q8_0_matvec_dp4a (dense: qkv, z, β, α, ssm_out, attn q/k/v/o, shared expert, head) | 49.6% | 10.45 | 311 | 33.6 |
| moe_gate_up | 16.4% | 3.46 | 40 | 86.5 |
| moe_down | 9.7% | 2.05 | 40 | 51.3 |
| gr_b + gr_a (GatedResidual ×81) | 11.3% | 2.38 | 162 | 14.7 |
| f32_matvec (router F32 2 MB/layer, shared gate, PLE) | 4.5% | 0.95 | 82 | 11.6 |
| gdn_rule | 3.0% | 0.63 | 30 | 21.0 |
| moe_route | 1.6% | 0.34 | 40 | 8.5 |
| quantize_x | 1.2% | 0.26 | 161 | 1.6 |
| everything else (inject, attention, conv, swiglu, gated_add, PLE) | ~2.4% | ~0.5 | | |

The output head alone (Q8_0, 248k × 2048 = 0.54 GB) is ~2.7 ms of the DP4A time.

### 3b. H2 per card (E041 config: `--tp`, `WM_Q8_PLANES=1`, `WM_Q6_PAD=1`, mapped exchange; nsys, per card per token)

Decode is 14.6 ms/token (68.5 t/s). GPU work per card is ≈ 13.3 ms; exchanges take ≈ 0.7 ms; the rest is launch gaps.

| Kernel | ms/token per card | Calls | Avg µs | Notes |
|---|---|---|---|---|
| q8 planes DP4A (dense halves + head half) | 4.52 + 0.34 | 271 | 19.5 / 8.5 | Biggest item. |
| moe_gate_up_p (ff 256 shard) | 1.89 | 40 | 47.3 | |
| gr_a + gr_b (replicated) | 2.43 | 162 | 15 | Same on both cards. |
| f32_matvec (router 2 MB F32, replicated; shared gate; PLE) | 0.95 | 82 | 11.6 | |
| moe_down_p | 0.95 | 40 | 23.7 | |
| gdn_rule (16 V heads) | 0.45 | 30 | 14.9 | |
| exchange kernels (axpy reading host, copy_k) | 0.37 + 0.27 | 160 | 4.7 / 3.4 | |
| moe_route (replicated) | 0.34 | 40 | 8.6 | |
| everything else | ~0.6 | | | |

## 4. Kernel facts learned (for the next pass)

- **DP4A Q8_0 sits at 74% of 273 GB/s on big shapes and 40–50% on skinny ones.**
  - Unrolling the block loop by 2/4/8 changed nothing (E032), so it is not latency-bound.
  - Each lane issues 7 narrow loads per 34-byte block: one 2-byte scale, four 2-byte quant loads, the int2 activation, and the activation scale.
  - Q8_0 blocks are 34 bytes, so only 2-byte alignment is possible.
  - Candidates:
    - a repacked layout (scales separate from quants, 16-byte aligned) loaded with `int4` loads;
    - several rows per warp for skinny shapes;
    - x in shared memory;
    - split-K for 256×8192-like shapes.
  - Repacks must stay opt-in (M3_PLAN).
- **Q6_K MoE is at 146–160 GB/s.** Shared-memory activations gave 158 → 133 µs per layer. Full unrolling was worse (register pressure); unroll 2 is best.
  - The remaining cost is ~9 narrow loads per 210-byte block (2-byte aligned).
  - The same repack idea applies: a 16-byte aligned ql / qh / scales split.
- **GatedResidual (~29 µs per call pair, 81 calls)** is already about 2x upstream (E025).
  - Fusing the previous `hc_inject` into `gr_a` saves one launch and one h round trip per call.
- **Router** is F32 (2 MB/layer); converting it to BF16/F16 halves its 0.95 ms. Routing must stay exact, so test it with the moe_q6k-style routing-identity check over real tokens.
- **Launch overhead:** wall minus GPU ≈ 1.2 ms/token. A CUDA graph per card (0.55 µs/node, HARDWARE.md) would remove most of it.
- **Structural lever (H2, in progress):** both cards working on every layer. The non-replicated ~19 ms halves; replicated GatedResidual (2.4 ms) and 80 exchanges × ~23 µs (1.9 ms) are added. Expected ~13–14 ms/token (~70 t/s).

## Kernel pass on the P5000

**E035.** `WM_Q8_PLANES=1` repacks the dense T=1 DP4A projections at load time, placing the original signed quant bytes and fp16 scale bytes in two contiguous planes. The same four lanes own each block. The warp can load eight aligned weight bytes per lane and keeps the native reduction order. The device allocation has exactly the original byte count. A temporary host buffer holds one matrix during repacking.

| Shape (rows × K) | Native, µs | Planes, µs |
|---|---:|---:|
| 8192 × 2048 | 87.024 | 76.800 |
| 2048 × 4096 | 48.128 | 40.928 |
| 512 × 2048 | 8.192 | 7.168 |
| 248320 × 2048 | 2316.288 | 2044.400 |

Each entry is a median across four interleaved batches of 50 CUDA-event samples on GPU 0. The matrix is reused within each batch. End-to-end data and correctness are in `bench/runs/m5-e035-20261209`. Reproduce with `python3 bench/m5/q8_planes.py "$MODEL_DIR" bench/runs/<fresh-run>`.

**E036.** Transposing each group of 256 expert activations to place adjacent warp lanes in different shared-memory banks saved 1 µs on the layer-7 gate/up and 0 µs on down (four pairs, `bench/runs/m5-e036-20261209`). The engine keeps the E032 layout. Bank mapping follows the [CUDA 12.9 Best Practices Guide](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks).

**E037.** The packed matvec keeps four warps per CTA. A 1/2/4/8/16 sweep on seven real Q6 projections found four within 1% of the best median for every shape. `bench/hw/q8_planes_warps.cu` captures 64 launches per timing sample and rotates weight addresses. The run `m5-e037-20261209` records real tensor offsets, shapes and all 350 timings. Build with `nvcc -O3 -std=c++17 -arch=sm_61 -Xcompiler=-march=westmere,-mno-avx`, then pass the model path, tensor byte offset, rows and K. Launch configuration and coalescing are tuning priorities for GP104. [NVIDIA Pascal Tuning Guide](https://docs.nvidia.com/cuda/archive/12.9.0/pascal-tuning-guide/index.html)

**E038.** With planes on, the shared expert's gate, up and SwiGLU run as one kernel (`wm_q8_planes_swiglu`). It is bitwise equal to the separate path. The kernel goes 17.4 → 12.3 µs; decode goes 48.84 → 49.06 t/s over 4/4 pairs. Run `m5-e038-20261209`.

**E039 (H2).** `--tp` splits every layer over both cards (`crates/wm-engine/src/tp.rs`). Each card holds half of every projection; GatedResidual, router and PLE are replicated; two `Allreduce2` exchanges per layer. Decode is 15.89 ms/token (62.9 t/s) with planes. The per-kernel profile in §3 is for the layer split; per-card times under H2 are roughly halved, except the replicated GatedResidual/router.

**E040.** The all-reduce writes and reads mapped pinned host memory from kernels, with no DMA copies: 8 µs per exchange instead of 21 µs; 63.2 → 67.9 t/s.

**E041.** Q6_K blocks padded to 212 bytes: L0 gate/up −19%, down −11%. In the engine the gain is only +1%, so it stays opt-in.

**Next candidates:**
1. The replicated GatedResidual (2.4 ms on each card).
2. The F32 router (0.95 ms; any change must keep routing exact).
3. CUDA graphs, for the launch gaps of ~650 kernels per card.
4. Why E041's L0 gain only partly shows up in the engine.
5. MTP (M11) for the step beyond kernels.

## 5. How to reproduce

```
# L0 kernels (one card)
WM_GPU_TESTS=1 WM_GPU=0 WM_GGUF=$M/trunk40-UD-Q6_K_XL.gguf cargo test --release -p wm-cuda -- --nocapture
# two-card exchange
WM_GPU_TESTS=1 WM_GPUS=0,1 cargo test --release -p wm-cuda --test allreduce2 -- --nocapture
# end to end vs oracle (taps + logits), then compare
strata-wm ref-forward <out> --gpus 0,1 --tokens-file <ref_tokens.txt> $M/trunk40-UD-Q6_K_XL.gguf $M/...-00002-of-00002.gguf
strata-wm oracle-compare bench/oracle/out/q6-ref-a <out>
# decode speed (add --gpus 0,1 --tp for H2, WM_Q8_PLANES=1 for E035)
strata-wm generate --tokens 760,6511,314,9338,369,11751,13,561,6511,314,9564,369 --max-new 64 <trunk> <ple-shard>
# profile
nsys profile -t cuda --cuda-event-trace=false -o dec <abs path>/strata-wm generate ...
```
