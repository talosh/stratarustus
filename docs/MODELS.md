# MODELS — inventory (M0.4)

- **Source:** `tools/gguf_inventory.py`. Raw per-tensor JSON in `bench/runs/m0-models-20261209/gguf-inventory.json`.
- **Hashes:** Hugging Face LFS sha256 prefixes from the API for `unsloth/Qwen4-35B-A3B-GGUF`, 2026-12-09.

## Architecture constants (GGUF metadata, `general.architecture = qwen4exp`)

| Key | Value |
|---|---|
| layers | 40; `recurrent_layers` marks SSM (gated delta) layers; `full_attention_interval` 4 → 10 full-attention layers |
| hidden | 2048; **hyper-connections** ×4 (residual stream 4×2048 = 8192), low rank 256 |
| attention | 16 heads, 2 KV heads, head dim 256 (k and v); RoPE dim 64, sections [11,11,10,0], base 1e7; `compress_ratios` per layer (some layers 4) |
| sparse attention indexer | 4 heads, key dim 128, top-k 2048 |
| SSM | inner 4096, state 128, 16 groups, 32 time-step heads, conv kernel 4 |
| MoE | 256 routed experts, 8 used, expert FFN 512; 1 shared expert FFN 512 with its own gate |
| PLE | 3-gram, 8 heads per n-gram, 16 hashed heads of ~10M rows, 128-dim rows, used at layer [1]; conv kernel 4 |
| context | 1,048,576 native |

## Files

| File | Size | Contents |
|---|---|---|
| `trunk40-UD-Q6_K_XL.gguf` (Strata trunk view of Unsloth shard 1) | 29.54 GB | routed experts Q6_K (26.42 GB); attention/SSM/hc Q8_0; router F32; ple_key/value and indexer BF16 |
| `trunk40-UD-Q8_K_XL.gguf` | 38.81 GB | routed experts Q8_0 (34.23 GB); **attention/SSM in BF16** (2.73 GB); shared expert BF16 |
| Unsloth `…UD-Q6_K_XL-00002-of-00002.gguf` = `…UD-Q8_K_XL-00002…` | 21.76 GB | PLE `per_layer_token_embd` Q8_0 [128 × 160,003,584]. **Same file for Q6 and Q8** (LFS sha256 `537fac733dd30320…` on both) |
| Strata `Qwen4-35B-A3B-PLE-Q8_0.gguf` | 21.76 GB | PLE Q8_0 [128 × 160,003,086], re-quantised by Strata from BF16 (`strata.ple.source = qwen4_bf16`). 37.6% of sampled rows are byte-identical to Unsloth's, so this is a different Q8_0 rounding of the same table |
| `Qwen4-35B-A3B-Ultra.strata` | 28.08 GB | Strata pack format; inventory waits on the M0.3 format audit |
| `Qwen4-35B-A3B-MTP.strata` | 0.38 GB | MTP head for the `.strata` host |

## Bytes read per decoded token (non-speculative, estimate)

Assumptions:
- each weight needed for one token is read once from VRAM;
- 8 of 256 routed experts are active per layer;
- KV, recurrent state, activations and the token-embedding/PLE gathers are excluded (each is small per token at short context).

| | Q6 | Q8 |
|---|---|---|
| Active routed experts | 0.83 GB (2.58 MB per expert per layer) | 1.07 GB (3.34 MB) |
| Shared expert | 0.13 GB | 0.25 GB |
| Attention / SSM / hyper-connection / router / norms | **1.89 GB** | **3.24 GB** |
| Output head | 0.54 GB | 0.54 GB |
| **Total per token** | **3.39 GB** | **5.10 GB** |
| Non-routed, always resident | 2.56 GB | 4.03 GB |
| Bound at 288 GB/s (one card working at a time, as with layer split) | 85 t/s | 56 t/s |
| Bound at 576 GB/s (both cards reading in parallel) | 170 t/s | 113 t/s |

What this means:
- **Routed experts are only about 25% of the per-token traffic.** The dense, always-used weights dominate, so splitting only the experts between the cards can't double decode speed (ROADMAP H2 revised).
- **MTP verification reads the dense weights once for every token in the batch.** That fits the large measured MTP gain (E004). Q8 B0 decode (61.9 t/s) is already above Q8's non-speculative one-card bound (56). Q6 (65.6) sits at 77% of its one-card bound.
- **Q8 keeps attention and SSM in BF16.** Pascal has no BF16 arithmetic, so M0.3 must check how upstream handles it: convert at load, or per use.
- **The reference engine serves Q8's BF16 dense tensors as Q8_0** (re-quantised at load, `core/native_dense.cpp:204`; E011). Its Q8 dense traffic is therefore about the same as Q6's; the 3.24 GB column above is the file's own precision.
- All bounds use theoretical bandwidth. M0.2 replaces 288 GB/s with the measured figure.

## Variants

`tools/variant_trunk.py` turns shard 1 of a llama.cpp-layout fine-tune into a trunk file for the two-card engine. The PLE shard is the same
file as ours (sha256 `537fac73…`) for both variants; tokenizer, picture projector and MTP drafter (`mtp-rt/`) are the base model's.

| Variant | Source | Conversion |
|---|---|---|
| huihui | `huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF`, UD-Q6_K_XL | trunk view only, every weight byte-exact (edits in layers 3-31) |
| atomicchat | `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` v6, AD-Q6_K + Repair LoRA | routed experts of layers 0-2 and 33-39 Q8_0 -> Q6_K (**lossy**, below); LoRA merged into `output.weight` from the BF16 head; `ple_key` / `ple_value` widened Q8_0 -> F32 (exact: as Q8_0 they silently disable the chunked prefill) |

Checks (VAR1, `bench/runs/variants-20261212`; l2-code1, 202 positions):

| | q6 | huihui | atomicchat |
|---|---|---|---|
| Engine vs its own wm-ref, mean KL / top-1 | 4.4e-3 / 98.5% | 4.5e-3 / 99.0% | 5.7e-3 / 97.5% |
| wm-ref vs the base model, mean KL / top-1 | - | 1.2e-2 / 97.5% | 5.0e-2 / 94.6% |
| 24 reasoning problems: correct, mean tokens | 24, 365 | 24, 362 | 24, 342 |
| MTP acceptance on them | 85.1% | 86.3% | 85.3% |
| Needle, 30K / 33K / 124K, two rounds | 6/6 | 6/6 | 6/6 |

- Requantised vs native Q8_0 experts (wm-ref): mean KL 3.3e-3, top-1 96.5%.
- AtomicChat reports 21% fewer tokens for AD-Q6_K against **its previous release**; our set is too small and easy to confirm or refute it.
- Speeds are unverified: other jobs used the cards (the unchanged q6 ranged 36-118 t/s on one prompt).
- **Native Q8_0 experts** (AQ1, 2026-12-28): the publisher's `Q8_0` build of v6 runs with its experts as they are, on two cards of 24 GB (17.4 GiB of
  weights a card). `variant_trunk.py --keep-q8` plus the LoRA as above; each layer has its own format, so mixed files work too. Not in `llama-ctl` yet.