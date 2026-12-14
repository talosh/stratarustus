# P007: Q4 / Q5 / Q6 experts streamed from RAM, one card (2026-12-14)

**Correctness only. No timing here counts:** an RTX 6000 (not a P40), PCIe 2.0, production running on both cards.

- **Build:** branch `p40`, `WM_CUDA_ARCH=sm_61` only (Pascal code, translated for the local card by the driver).
- **Model:** production's Q6 trunk and PLE shard, with the routed experts of layers 0, 1 (Q4_K / Q4_K / Q5_K),
  16 (Q4_K / Q4_K / Q6_K), 24 and 39 (Q5_K / Q5_K / Q6_K) requantised from BF16 by
  `crates/strata-wm/examples/expert_overlay.rs`: the three type mixes of the real Q4 file.
- **Command:** `strata-wm ref-forward <out> --tokens <the 16 ids of bench/p40/smoke.sh> --gpu 0 <flags> overlay.gguf <trunk> <PLE shard>`

| Run | Flags | Slots | Cold experts read from |
|---|---|---|---|
| a | `--expert-vram 0.1` | 46 cache | file mapping |
| b | `--expert-vram 0.3 --expert-ram 4` | 129 cache | page-locked RAM and mapping |
| c | `--expert-vram 0.3 --expert-ram 2 --expert-profile <from a> --expert-fixed 0.6` | 76 fixed + 54 cache | page-locked RAM and mapping |
| v0 | none (the old path: one expert at a time) | — | mapping |
| af32, v0f32 | a and v0 with `WM_ACT=f32` (no activation rounding) | | |
| ref | CPU reference `wm-ref` | | |

## Result

1. **a, b and c are bit-identical**: logits, 39 layer taps and routing over 16 positions (`md5.txt`).
2. **Against the CPU reference with f32 activations** (`kl.txt`): v0f32 mean KL 2.9e-8; af32 2.5e-4, top-1 16/16. The
   af32 figure comes from **two ties in routing**, not from the kernels: positions 0–3 agree to ~1e-8, then at
   (position 4, layer 35) and (11, 35) the 8th and 9th experts' router logits differ by 1.4e-6 and 4.8e-6, the two
   smallest gaps of all 640 decisions (median 0.033), and the f32 noise between the two paths (~5e-7, up to 4e-6)
   swaps them. Device and host routing agree on all 1,280 logit vectors of both paths.
3. With the default int8 activations both paths are ~0.1 KL from the reference on this token string (a: 0.102, v0:
   0.096). That is the dense layers' int8 rounding on a prompt that is not real text; it is the same for both paths.
4. With fewer cache slots than one token uses (320), LRU gives almost no hits (1.2%): each layer evicts what the next
   token would need. Fixed hot experts do help there (c: 18.7% of uses). Real budgets on the P40 are ~25x larger.
