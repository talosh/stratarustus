# Native Q8 tensor-parallel capacity

E092 models the first short-context TP path at 2,048 tokens with FP32 KV, file-native BF16 and Q8_0 weights, and MTP off. Run this from the repository root using the matching trunk and PLE files from HANDOVER.md.

```sh
python3 tools/q8_tp_budget.py \
  "$MODEL_DIR/trunk40-UD-Q8_K_XL.gguf" \
  "$MODEL_DIR/Qwen4-35B-A3B-PLE-Q8_0.gguf" /tmp/q8-tp.json
```

The JSON covers all 1,022 tensors, including absolute offsets inside each GGUF, payload bytes, proposed runtime type, per-card placement and duplication. The tokenizer embedding and PLE table stay host-backed (22,300,764,016 payload bytes combined). Both cards retain the PLE projections, hyper-connections and router. Short-context execution defers the QSA indexer. CUDA must still implement exact BF16 widening and Q8_0 expert dispatch for this layout. The current TP loader accepts Q6_K routed experts and requires Q8_0 for both GatedResidual projections. [TP loader](../crates/wm-engine/src/tp.rs) · [GatedResidual loader](../crates/wm-engine/src/lib.rs)

| Per-card budget | MiB |
|---|---:|
| P5000 device total reported by the hardware run | 16,266 |
| Dense, shared expert, router, PLE and head weights | 2,221.84 |
| FP32 KV and attention scratch | 40.63 |
| GDN live state and eight window banks | 283.13 |
| PLE state | 0.56 |
| One reusable demand-fetch slot | 1.59 |
| Assumed driver, graphs, other scratch and allocation headroom | 512 |

The two cards each have room for **8,286** resident expert shards under these assumptions, or **80.9%** of the 10,240 paired experts. Each shard is **1,671,168 bytes** across gate, up and down. At least **1,954** expert pairs need another home. Removing the 512 MiB allowance gives a modeled ceiling of **8,607** pairs. An asymmetric 512/1,466 MiB reserve gives **7,687** pairs because every resident expert needs a slot on each card. These are header-derived limits. CUDA peaks and routing hit rates still need measurements. [P5000 device totals](../bench/runs/hw-20261209-1407/gpu_hw.json) · [Existing state allocations](../crates/wm-cuda/src/lib.rs)

Start with packed BF16 and file-native Q8_0 shard parity on one layer. Reserve a reusable per-card slot for synchronous fetches and consume both halves before reusing it. Run all-hit, all-miss and mixed routes against the scalar reference. Then measure free and peak VRAM after weights, state, prefill and graph capture before fixing the production slot count.

## Scalar control (E093)

Using the Westmere release build, run this in two fresh output directories with `WM_REF_QACT` and `WM_REF_QMODE` unset. The fixture uses the first three forced IDs from the existing code oracle.

```sh
target/release/strata-wm ref-forward --tokens 8160,369,264 /tmp/q8-ref-a \
  "$MODEL_DIR/trunk40-UD-Q8_K_XL.gguf" "$MODEL_DIR/Qwen4-35B-A3B-PLE-Q8_0.gguf"
```

Both CPU runs emitted argmax IDs `369,449,4145` and matched bitwise on all three positions. SHA-256 checksums from the first run follow.

```text
582d60f59e6caf639adea63de2532bb70ade7717189ac4735896be9cf751c898  logits.bin
1c4773a75877cf17ce0dae02bdaeec8d2a0cbc8c41fc5d5467cedacb22365488  taps.bin
a34394d16a8ba3c5646d59db306c30ebdaebf2cebdd0d6df09c78c8300f9b070  routing.txt
```
