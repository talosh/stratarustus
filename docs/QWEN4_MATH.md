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
| norm (`hc_attn_norm` / `hc_ffn_norm` / `output_hc_norm`) | `n = RMSNorm_grouped(h)`: RMS over each 2048-group separately, then `* (1 + w)` with w ∈ R^8192 (`:143-166`; HF initialises w to 0). **The GGUF stores γ = 1 + w** (the converter adds 1 to every `*norm.weight` except `linear_attn.norm`, `converter/conversion/qwen.py:401`), so engines multiply by the GGUF value directly | `hc_*_norm` F32 | 32 KB |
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

- **GDN / gated delta net**: see the GDN section below.
- **Indexed attention ("QSA")** (`:811-894`, indexer `:665-772`): 16 query heads, 2 KV heads, head dim 256, partial RoPE (64 dims, interleaved M-RoPE sections [11,11,10,0], `:76`, base 1e7). The indexer has 4 heads of dim 128 and keeps top-2048 keys; layers use a compress ratio of 4 (metadata `attention.compress_ratios`). There is an output gate (`attn_gate`).
- **PLE: per-layer n-gram embeddings** (`:1033-1250`). Hashed 3-gram ids (splitmix64-based multipliers, primes) index a 160M × 128 Q8_0 table (21.76 GB, host RAM), with a conv and projection into the residual at layer 1. Only the needed rows reach the GPU (H8).

## GDN mixer, decode (recurrent form) (`:456-618`, `:391-446`)

Shapes on the GGUF: 16 K heads and 32 V heads, head dim 128 for both; key_dim 2048, value_dim 4096, conv_dim 8192, conv kernel 4.

| step | formula | GGUF tensor |
|---|---|---|
| projections | `qkv = W_qkv x` (2048 → 8192: q 2048, k 2048, v 4096), `z = W_z x` (→ 4096), `b = W_b x`, `a = W_a x` (→ 32 each) | `attn_qkv`, `attn_gate` (= z), `ssm_beta`, `ssm_alpha`; all Q8_0 |
| conv | depthwise causal conv over the last 4 positions of qkv, per channel, no bias, then SiLU. State: the previous 3 qkv vectors (3 × 8192 f32) | `ssm_conv1d` F32 [4, 8192] |
| q/k norm | `q = l2norm(q_h) / sqrt(128)`, `k = l2norm(k_h)` per head; `l2norm(v) = v * rsqrt(Σv² + 1e-6)` (`:247`) | – |
| gates | `β = sigmoid(b)`; `g = A · softplus(a + dt_bias)` with `A = -exp(A_log)` | `ssm_a` **already holds −exp(A_log)** (`qwen.py:395`); `ssm_dt.bias` |
| state update, per V head j (state S_j ∈ R^{128×128}, f32, [k][v]) | `S ← S · exp(g_j)`; `kv = Sᵀ k`; `δ = (v_j − kv) · β_j`; `S ← S + k δᵀ`; `o_j = Sᵀ q` | – |
| output norm and gate | `o_j ← ssm_norm ⊙ (o_j · rsqrt(mean(o_j²) + eps)) ⊙ act(z_j)`, with act = config `output_gate_type`, which is **sigmoid** for this model (upstream's reference `engine/tests/q4lite/q4_attn_ref.py:137`; HF falls back to `hidden_act` = silu only when the field is unset, `configuration_qwen4_exp.py:192`). Gated RMSNorm `:171`, plain `w ⊙ x̂`, not folded, mean ≈ 0.95; eps 1e-6 (GGUF `rms_eps`) | `ssm_norm` F32 [128] (shared by heads) |
| out projection | `y = W_out o` (4096 → 2048) | `ssm_out` Q8_0 |

- **Head mapping.** HF orders V heads grouped by K head (v = k·2 + r) and repeats q/k with `repeat_interleave`. The converter reorders V to **tiled** order (`_reorder_v_heads`, `qwen.py:467`) in the V rows of `attn_qkv`, in `attn_gate`, `ssm_beta`, `ssm_alpha`, `ssm_a`, `ssm_dt.bias`, the V channels of the conv, and the input columns of `ssm_out`. So on the GGUF, **V head j uses q/k head j mod 16**.
- **State size.** 32 × 128 × 128 f32 = 2 MiB per layer, 60 MiB for 30 layers. A verify window of T tokens updates it T times in sequence: keep S in registers or shared memory across the T steps and touch DRAM once (read 2 MiB plus write 2 MiB per layer, ~0.45 ms per window at 273 GB/s over all 30 layers). A rejected draft needs the state from before the window, or per-step snapshots. That is the speculative-decode rollback cost (upstream keeps checkpoints).
- **Prefill** uses the chunked form (`:254`, chunk 64). It equals the recurrent form up to float order.
- **Ready-made L0 harness.** Upstream's `engine/tests/q4lite/q4_attn_ref.py` (pure torch, no transformers) generates random-weight inputs at the real shapes with float64 reference outputs for GDN and QSA (`gen --scenario gdn|attn`), and compares GPU outputs (`cmp`). Our GDN and QSA kernels are tested against its data files: same format, no new reference to write.

## Notes for our implementation

- **All norms are computed in f32.** The HF code casts the norm output back to the input dtype. Our engine keeps the residual in f32 throughout, as upstream does (`hc_norm` on f32 R).
- **Two "RMSNorm" conventions in HF, one in the GGUF.** HF residual-path norms (hc, q/k, PLE, indexer) use `x̂ * (1 + w)`; the GDN output norm uses `w * x̂`. The converter folds the `+1` into the stored weights (`qwen.py:401` for `*norm.weight`; `qwen4exp.py:133-136` explicitly for the PLE and indexer norms), so **every GGUF norm is applied as `x̂ * γ`**. Measured on the Q6 GGUF (`strata-wm tensor-stats`): `hc_attn_norm` means 0.94–1.10, `ple_norm_conv` 0.85, `ssm_norm` 0.95. Adding 1 again is a silent 2x-ish scale error that the synthetic kernel tests cannot catch (they use the same convention on both sides). Only an L1 oracle diff on real weights would show it.
- **The reference engine's numerics differ from HF on purpose.** It uses Q8_1 activations, int8 dot products and FWHT rotations. So our engine is compared against the **reference engine's deterministic dumps** (CORRECTNESS.md), not against HF.
- **HF in f32 on CPU would be a third reference.** It would make an independent check of both engines on short prompts (M3 task), but needs the BF16 weights (not on disk) or dequantised GGUF weights.
