# STATUS — branch `p40-seamless` — 2026-12-17: `seamless` merged in; next is prompt speed

## State

- **Branch `p40-seamless` = `p40` (1fdfce8) + `seamless` (fae7fbb).** On one card it gives byte-identical logits and ids to
  `p40`, also with `WM_PS=1` (P015, checked on an RTX 6000 with the Pascal kernels). Not yet run on the P40. The numbers
  below are `p40`'s, from 2026-12-15.

- **Owner decisions (2026-12-15):** start with **Q6**; reuse the Pascal work already in the repo; MTP after the basics.
- **The fast engine (`--tp`) now takes one card** with streamed Q6_K experts (P014): packed planar mixers, chunked prompt,
  and the long-context KV / sparse attention code, which has not been run past 2,048 tokens on one card.

| Q6 on one P40, pinned 1366 MHz, 2K context | old one-card engine | fast engine, one card |
|---|---|---|
| Prompt, 701 tokens | 38–40 t/s (17.7–18.4 s) | **279 t/s** (2.51 s) |
| Decode, median | 28.5–28.8 ms (35 t/s) | **23.0 ms (43.5 t/s)** |
| Experts in VRAM / page-locked RAM | 18 / 10.2 GiB | 17.5 / 10.6 GiB |
| Peak VRAM | 21,695 MiB | 20,825 MiB |

  The right column is **one run, not an interleaved A/B: unverified** (AGENTS.md rule 2); the left is P013 (6 runs).
  For scale, the two P5000s: prompt ~1,280 t/s at 32K, decode ~70 t/s plain greedy.
- **Accuracy so far:** KL against the f32 reference, old int8 path → fast engine: JSON 1.09e-2 → 1.13e-2, prose 1.97e-2 →
  1.92e-2, code 4.8e-3 → 3.3e-3, 1,900 tokens 1.78e-2 → 2.00e-2 (top-1 92.6 → 92.2%: slightly worse, one prompt). The
  reference (old engine, f32 activations) matches wm-ref on Q6: top-1 48/48, KL p50 4e-8. All GPU tests pass.
- **The prompt rate does not grow with length:** 1,643 tokens in 5.8 s = 283 t/s (one untuned run). Not yet profiled.

## Not there yet

Past 2,048 tokens: not tried. On one card there are no whole-token graphs, verify windows, MTP or serving. Q4 / Q5 run only
on the old engine (leave `--tp` out). llama-ctl profile `strata-p40-96k` is defined, not installed (state off).

## Next actions

1. Profile a ~1,900-token prompt first (expert copies against compute). Then close P014: KL on more long prompts, interleaved prompt timings at 701 and ~1,900 tokens, then 8K / 32K (`WM_MAX_CTX`).
2. Prompt speed. Ideas, not measured: (a) start the next layer's expert copies during this layer's compute: today each
   layer reads the ids back, then copies, then computes; (b) an eviction rule for prompts: chunks walk the layers in a
   cycle, the worst case for least-recently-used; (c) stage embeddings and PLE rows ahead (today two-card only).
3. Time `WM_PS=1` on the P40 (the PS prompt kernels came with `seamless`; off by default, estimated +10%, never timed on Pascal).
4. Decode: one host sync per layer remains (the routed ids), so no graphs.
5. 96K: VRAM left for experts, host RAM with the 21.8 GB Q6 PLE table; a longer, more varied hot list.
6. Then MTP on one card, serving, the llama-ctl profile.

## Open

- The two-card path was changed by P014 and by the merge (P015) and **cannot be tested on this host**. Before any merge to main, run it on the
  2x P5000 host: ids and logits must equal the previous binary's.
- The ZFS pool holding the models was DEGRADED (one SSD removed, no data errors) when last seen; the owner was told.
