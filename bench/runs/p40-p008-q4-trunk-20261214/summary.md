# P008: the published UD-Q4_K_XL trunk, experts streamed from RAM (2026-12-14)

**Correctness only. No timing here counts:** an RTX 6000 (not a P40), production loaded on the same card.

- **Build:** branch `p40`, `WM_CUDA_ARCH=sm_61` only, code of 5294715.
- **Model:** Q4 shard 1 (sha256 checked) cut to a 40-layer trunk view with upstream's `qwen4_split_gguf.py`.
  **The PLE table is from the Q6 shard** (the Q4 one, IQ4_NL, was still downloading), in the reference too.
- **Input:** the first 48 ids of `bench/m5/prompts/l4-prose.ids`, token by token.

| Run | Flags | Expert uses served from VRAM |
|---|---|---|
| s1 | `--expert-vram 0.5` (cold experts from the file mapping) | 0.0% |
| s2 | `--expert-vram 1.5 --expert-ram 6` | 55.1% |
| f32 | as s2, `WM_ACT=f32` | 54.6% |
| v0, v0f32 | old path, no flags; default and `WM_ACT=f32` | — |
| ref | CPU reference `wm-ref` | — |

## Result

1. **s1 and s2 are bit-identical**: logits, taps, routing (`md5.txt`).
2. **f32 activations against wm-ref** (`kl.txt`): top-1 48/48, median KL 7.5e-9, mean 2.5e-4, max 1.0e-2. The expert
   sets are equal up to position 41, layer 18, where the 8th and 9th router logits are 9.5e-6 apart (second smallest of
   1,920 decisions, median 0.027) and fall the other way; six later decisions in positions 41–42 then differ. v0f32
   flips the same seven and has the same KL, so this is not from the streamed path.
3. Default int8 activations: mean KL 0.030 streamed, 0.034 v0. The gap to the reference is in both paths.
4. **Cache, 48 tokens from cold:** replaying s2's routing (`expert-plan --trace`) gives 55% hits at 1.5 GiB, 73% at 4,
   76% at 10 and at 19. From 10 GiB on, the misses left are first uses, so 48 tokens say nothing about the steady state
   of a P40-size pool. That needs long real prompts (P003).
