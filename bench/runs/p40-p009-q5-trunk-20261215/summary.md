# P009: the published UD-Q5_K_XL trunk, experts streamed from RAM (2026-12-15)

**Correctness only. No timing here counts:** an RTX 6000 (not a P40), production loaded on the same card.

- **Build:** branch `p40`, `WM_CUDA_ARCH=sm_61` only, engine code of 5294715 (unchanged since).
- **Model:** Q5 shard 1 (sha256 checked) cut to a 40-layer trunk view with upstream's `qwen4_split_gguf.py` at the
  pinned commit: 27.13 GB, 1,021 tensors (as the Q4 view); routed experts Q6_K 12.3 GB + Q5_K 11.8 GB, head Q8_0,
  token table Q6_K. **The PLE table is from the Q6 shard** (the Q5 one, Q5_1, was still downloading), in the reference too.
- **Input:** the 48 tokens of P008 (`tokens.ids`), token by token.

| Run | Flags | Expert uses served from VRAM |
|---|---|---|
| s1 | `--expert-vram 0.5` (cold experts from the file mapping) | 0.0% |
| s2 | `--expert-vram 1.5 --expert-ram 6` | 51.4% |
| f32 | as s2, `WM_ACT=f32` | 51.1% |
| v0, v0f32 | old path, no flags; default and `WM_ACT=f32` | — |
| ref | CPU reference `wm-ref` | — |

## Result

1. **s1 and s2 are bit-identical**: logits, taps, routing (`md5.txt`).
2. **f32 activations against wm-ref** (`kl.txt`): top-1 48/48, top-5 overlap 100%, KL mean 7.7e-9, max 4.6e-8. The
   expert sets equal the reference's in all 1,920 decisions (`routing.txt`): no routing tie fell the other way here.
   The old path at f32 flips 9 (first at position 2, layer 24): KL mean 5.3e-5, max 1.5e-3, top-1 48/48.
3. Default int8 activations: KL mean 0.042 streamed, 0.030 old path; the expert sets differ from the reference in 909 /
   890 of 1,920 decisions, from position 0 on. The gap is int8's, in both paths (P008: 0.030 / 0.034).
4. **Cache, 48 tokens from cold** (`replay.txt`, `expert-plan --trace` of s2's routing): 51.4% hits at 1.5 GiB (the
   live run's figure), 71.5% at 4, 76.5% at 10 and at 19 GiB, where the misses left are first uses. Q5 experts are
   2.20 / 2.46 MiB (Q4: 1.81–2.20), so the same budget holds fewer.
5. Card 0 kept at least 2.9 GB free during the runs; production answered (`/health` 200).
