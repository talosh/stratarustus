# Qwen4 (`qwen4exp`) forward pass — the spec our engine implements

**Source of truth:** Hugging Face transformers 5.22.2, `transformers/models/qwen4_exp/modeling_qwen4_exp.py` (Apache-2.0; found in the local uv cache, not vendored here). Line numbers below refer to that file. The reference engine (upstream Strata) computes the same function with implementation tricks: Hadamard (FWHT-128) rotations around the hyper-connection GEMVs, S8_K re-packs, Q8_0 re-quantisation. Those are equivalences, not model changes.

Constants (Q6/Q8 GGUF metadata, `strata-wm inspect-model`):
- D = 2048 hidden, hc = 4 streams, rank 256, 40 layers;
- 30 linear-attention (GDN) layers + 10 full ("indexed") attention layers: layer i is full attention when (i+1) % 4 == 0;
- 256 experts, top-8, expert FF 512, shared expert FF 512;
- rms eps 1e-6; vocab 248,320.

## Residual stream: hyper-connections

The model carries **H = 4 × D = 8192** values per token instead of a D-vector.

- **Input.** `h = repeat(embed(token), 4)` (`:1497`): four identical copies of the embedding.
- **Each decoder layer** (`:1252-1306`):
  1. If the layer has a PLE block, `h += PLE(h, ple_ids)` (`:1288`). Only **layer index 1** (the second layer) has one: GGUF `ple.layers = [1]` is 0-based (the converter writes HF's 1-based `ple_layer_ids` minus 1, `converter/conversion/qwen4exp.py:72`), and the tensors are `blk.1.ple_*`.
  2. `x, h_in, inj = attn_hc(h)` (a GatedResidual, below).
  3. `o = mixer(x)`: GDN (`:456`) or indexed attention (`:811`), D → D.
  4. `h = h_in + concat_s(o * inj[s])` for s = 0..3: every stream gets the block output scaled by its own injection weight.
  5. `x, h_in, inj = mlp_hc(h)`; `o = MoE(x)`; `h = h_in + concat_s(o * inj[s])`.
- **After the last layer**, `x = final_mixer(h)` (`:1509`), a GatedResidual without injection (GGUF `output_hc_*`). Then the output norm and the LM head.

### GatedResidual (`:995-1030`)

Given h ∈ R^8192:

| step | formula | GGUF tensor | Q6 bytes |
|---|---|---|---|
| norm (`hc_attn_norm` / `hc_ffn_norm` / `output_hc_norm`) | `n = RMSNorm_grouped(h)`: RMS over each 2048-group separately, then `* (1 + w)` with w ∈ R^8192 (`:143-166`; note the **1 + w**) | `hc_*_norm` F32 | 32 KB |
| down | `t = silu((W_down · n) / 4)`, W_down 256×8192 | `hc_*_down` Q8_0 | 2.2 MB |
| up | `g = sigmoid(W_up · t)`, W_up 8192×256 | `hc_*_up` Q8_0 | 2.2 MB |
| mix | `x = mean_s(g_s ⊙ n_s)` over the 4 streams → R^2048 | – | – |
| inject | `inj = 2 · sigmoid((W_inj · n) / 4)`, W_inj 4×8192 | `hc_*_inject` Q8_0 | 35 KB |

- **What `h_in` is.** It is `h` itself, not `n`: the residual adds onto the un-normalised streams (`:1029`).
- **Per layer:** two GatedResiduals, so ~8.9 MB of weights and 4 dependent GEMVs.
- **Data dependencies:** norm needs all of h, down needs all of n, up needs all of t, and mix and inject need n and g. So a single-kernel implementation needs one grid-wide reduction after `down`; or two kernels: (norm + down + inject) then (up + mix).
- **Why it matters.** E010 measures this chain (hc norm/down/up, both instances) at ~3.7 of 19 ms per stage. It is the largest group of small ops, and the first fusion target (M5).

### MoE block (`:896-993`)

Given x ∈ R^2048:
- **Router:** `logits = W_r · x` (F32, 256×2048); `p = softmax(logits)` in f32; top-8 by p. Renormalise the 8 weights to sum to 1 (`norm_topk_prob`, default True in `configuration_qwen4_exp.py:162`; the GGUF carries no override).
- **Experts:** for each chosen e, `y_e = W_down_e · (silu(W_gate_e · x) ⊙ (W_up_e · x))`; `routed = Σ w_e · y_e`.
- **Shared expert:** `shared = sigmoid(w_sg · x) · MLP_shared(x)`, where w_sg ∈ R^2048 is a scalar gate (GGUF `ffn_gate_inp_shexp`, F32 [2048]).
- **Output:** `routed + shared`.

## Mixers (to transcribe in M3; line refs)

- **GDN / gated delta net** (`:456-618`; chunked form `:254`, recurrent form `:391`; `causal_conv1d_update` `:203`; `l2norm` `:247`; gated RMSNorm `:171`, here with weight w, **not** 1 + w). Decode uses the recurrent form. State per layer: conv window (kernel 4) plus the delta-rule state.
- **Indexed attention ("QSA")** (`:811-894`, indexer `:665-772`): 16 query heads, 2 KV heads, head dim 256, partial RoPE (64 dims, interleaved M-RoPE sections [11,11,10,0], `:76`, base 1e7). The indexer has 4 heads of dim 128 and keeps top-2048 keys; layers use a compress ratio of 4 (metadata `attention.compress_ratios`). There is an output gate (`attn_gate`).
- **PLE: per-layer n-gram embeddings** (`:1033-1250`). Hashed 3-gram ids (splitmix64-based multipliers, primes) index a 160M × 128 Q8_0 table (21.76 GB, host RAM), with a conv and projection into the residual at layer 1. Only the needed rows reach the GPU (H8).

## Notes for our implementation

- **All norms are computed in f32.** The HF code casts the norm output back to the input dtype. Our engine keeps the residual in f32 throughout, as upstream does (`hc_norm` on f32 R).
- **Two "RMSNorm" conventions.** Residual-path norms use `x̂ * (1 + w)`; the GDN output norm uses `w * x̂`. Getting this wrong shows up immediately in L1 oracle diffs.
- **The reference engine's numerics differ from HF on purpose.** It uses Q8_1 activations, int8 dot products and FWHT rotations. So our engine is compared against the **reference engine's deterministic dumps** (CORRECTNESS.md), not against HF.
- **HF in f32 on CPU would be a third reference.** It would make an independent check of both engines on short prompts (M3 task), but needs the BF16 weights (not on disk) or dequantised GGUF weights.
