# M0.6 — recommendation to the owner (2026-12-09)

Evidence: HARDWARE.md, BENCHMARKS.md B1, EXPERIMENTS.md E009–E012, docs/UPSTREAM_AUDIT.md, docs/MODELS.md.

## Where the reference engine is

| | Q6 2x | Q8 2x | Ultra |
|---|---|---|---|
| decode, 512 tokens | 58 t/s (up to 97 on JSON) | 56 t/s (up to 79) | ~2 t/s, 1 card only (E008) |
| prefill 32K / 252K | 966 / 794 t/s | 930 / 781 t/s | ~6 t/s |
| fits in VRAM | experts 99.9% cached | 98.6% cached | no (59% of experts on CPU) |

## Why decode is at ~60 t/s (E010)

- **Window cost.** A verify window (3 tokens, ~2.2 accepted) costs 37 ms. Card 0 takes 19 ms, then card 1 takes 21 ms. Pipelining the two windows recovers only 8%, because 60% of speculative windows roll back.
- **Bandwidth floor.** At 273 GB/s the same window needs ≤18.5 ms with one card at a time, and ≤9.3 ms with both cards reading their half of every layer.
- **Where the time goes.** Host overhead is ~1 ms. Routed experts are a third of GPU time; the rest is about 20 small dense ops per layer (hyper-connections, projections, norms), each running well below bandwidth.
- **Q8 vs Q6.** Q8 is about as fast as Q6 because the reference engine re-quantises Q8's BF16 dense weights to Q8_0 (E011). The difference between the two is only the expert precision.

## Ranked opportunities

1. **Split every layer across both cards (H2) with fused small-batch kernels (H4).**
   - Both cards work on every window. The exchange goes through pinned host memory: about 25 µs per 32 KiB, ~2 ms per window (P2P is unusable on this chipset).
   - Kernels that read each weight once for all 2–4 window tokens and fuse the hyper-connection ops.
   - Target: 37 → ~15–20 ms per window, i.e. **~110–150 t/s decode on Q6**. This is the core of the Rust engine (M2, M3, M5, M9).
2. **Speculation quality (M11).** 2.0–2.3 accepted tokens per 3-token window. Every +0.5 accepted token is ~+20%. It also makes pipelining worthwhile again, since fewer windows roll back.
3. **Prefill (M8).**
   - Expert GEMMs are 30% of a 4096-token chunk, QSA attention 13.5%, dense projections and hyper-connection reads ~30%.
   - An SGEMM route alone gives 1.1–1.7x on some dense shapes (E012), worth ~5–10%.
   - Running both cards on different chunks or layers concurrently is the larger lever.
4. **Cheap M1 flag experiments on the reference engine** (hours, not weeks): `--spec 4`, layer-split K sweep, `STRATA_SPLIT_MTP_BATCH`, `--pipeline-windows 0` vs 2, and re-tuning the sm_61 matvec table for 20 SMs. These may give 5–15% now and tell the Rust design what matters.
5. **CPU / NUMA work (H7, H8).** Low value for Q6: everything is in VRAM. The machine has 26 GB/s of CPU bandwidth with no usable socket locality. This only matters for Ultra (and a little for Q8).

## Recommendation: first target = Q6 (UD-Q6_K_XL), two cards

- It fits entirely in VRAM, so all effort goes into the GPU path, where the gains are.
- It is the production model already, with a reference engine to check against byte-for-byte (E009).
- Q8 follows with the same code: it differs only in the expert format (Q8_0) and needs a slightly smaller expert cache. Whether to keep its dense weights in BF16 is a later quality/speed choice.
- Ultra is a separate project: a new `.strata` format loader, S-codec kernels and a CPU spill path. Revisit after Q6/Q8 decode works.

Decision needed: **first target** (Q6 recommended).
