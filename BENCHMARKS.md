# BENCHMARKS

Each row names its run and its config. "Baseline" means the **compatibility-patched upstream baseline** (docs/UPSTREAM.md).

## Baseline B0 — pre-project sweep, 2026-12-09

- **Source:** `$SWEEP/QWEN4-REPORT-20261209.md`; arms in `$SWEEP/arms/q4-*-20261209/` (outside this repo, read-only).
- **Engine:** upstream v0.2.29 (q4_lite engine 0.1.77), built with `ISA_FLOOR=none`, sm_61, CUDA 12.9 (same flags as `tools/upstream.sh build`, but a different build directory).
- **2x config:**
  - layer split over GPU 0+1;
  - `--kv int8 --max-context 262144 --kv-resident 32768 --prefill 4096 --expert-cache auto --vram-reserve-mib 512`;
  - `--pipeline-windows 2`;
  - MTP drafter `--spec 3` with the English draft vocab.
- **Harness:** 7 fixed prompts through the OpenAI API, greedy, one pass per arm. It is not interleaved, so treat differences under ~5% as noise.
- **Cell format:** prompt t/s / output t/s.

| Config | short | code | doc4k | code16k | doc32k | conv1 | conv_n | avg out |
|---|---|---|---|---|---|---|---|---|
| Q6 2x | 94 / 65.2 | 110 / 70.9 | 587 / 71.2 | 858 / 60.0 | 962 / 68.8 | 801 / 60.5 | 116 / 62.5 | **65.6** |
| Q8 2x ¹ | 58 / 55.2 | 97 / 60.5 | 539 / 64.2 | 812 / 62.5 | 927 / 61.5 | 756 / 69.0 | 92 / 60.2 | **61.9** |
| Q5 2x | 91 / 68.2 | 119 / 76.3 | 606 / 83.2 | 879 / 61.1 | 976 / 69.4 | 821 / 68.8 | 124 / 61.8 | **69.8** |
| Q4 2x | 96 / 80.1 | 136 / 82.1 | 616 / 87.0 | 886 / 65.0 | 982 / 73.7 | 831 / 81.3 | 131 / 77.2 | **78.0** |
| Q4 2x, no MTP | 80 / 46.7 | 144 / 48.3 | 646 / 48.3 | 944 / 45.6 | 1050 / 48.7 | 884 / 49.2 | 90 / 47.1 | **47.7** |
| Q4 2x, no pipeline windows | 77 / 73.4 | 143 / 77.8 | 617 / 69.5 | 885 / 61.7 | 977 / 69.6 | 827 / 68.5 | 93 / 66.4 | **69.6** |
| Q4 1x (GPU 1) | 52 / 43.4 | 81 / 47.1 | 522 / 42.8 | 620 / 49.9 | 568 / 50.8 | 587 / 47.3 | 62 / 55.9 | **48.2** |
| Ultra 1x (`.strata` host, GPU 1, `--spec 2`, PLE-Q8_0) | ~6 prompt, ~1.9 output (stopped by hand, partial) | | | | | | | **~1.9** |

¹ Q8 ran with the Q6 shard 2 (`--ple-gguf`). That file is byte-identical to the Q8 shard 2 (same LFS sha256, docs/MODELS.md), so the row is a clean Q8 baseline.

- **Prompt reading (prefill):** about 930–980 t/s at 32K for Q4–Q8 on 2 cards.
- **For scale:** the previous model, Qwen3.8-Flash-Next q6-2x, ran at 9.9 t/s.

## Baseline B1 — reference engine, section-20 suite, 2026-12-09

- **Engine.** Repo build of upstream v0.2.29 (`tools/upstream.sh build`), production arguments (`bench/configs/ref-q6-2x.json`, `ref-q8-2x.json`): `--layer-split auto` (K=21), `--spec 3`, `--pipeline-windows 2`, `--kv int8`, prefill chunk 4096.
- **Method.** `bench/ref/m0-baseline.sh`. 3 repeats per case, in sequence (case order repeated). Default (non-deterministic) settings. One server per arm, warm after the first case. Raw data in `bench/runs/m0-baseline-20261209/`.
- **Q6 256K case.** In the main run it asked for more than the 262,144-token context and got HTTP 400 (3 failures). It was rerun at 252K with the corrected length.
- **Columns.** Median (min–max). "Window gap" is the time between streamed chunks; each chunk is one verify window of 1–4 tokens, so it is not a per-token latency. Prompt lengths differ slightly between arms: the chars-per-token ratio for code prompts was corrected between the Q6 and Q8 runs.
- **Ultra** is not in B1: it runs on the single-GPU `.strata` host (E008, ~2 t/s), so a full suite isn't useful yet.

Summary:
| | Q6 2x | Q8 2x |
|---|---|---|
| decode512 (short prompt) | 58.1 t/s | 56.0 t/s |
| decode512 at 32K context | 71.0 t/s | 66.1 t/s |
| code / reason / json (768 tok) | 75.7 / 86.8 / 96.5 t/s | 62.4 / 72.9 / 79.1 t/s |
| prefill 32K | 966 t/s | 930 t/s |
| prefill 128K | 894 t/s | 902 t/s |
| prefill 252K | 794 t/s, TTFT 318 s (2 reps, `q6-2x-252k`) | 781 t/s, TTFT 323 s |
| TTFT, 70-token prompt | 0.6 s | 0.7 s |
| load (cold) | 50 s | 262 s |
| peak VRAM per card | 15.7 / 15.5 GiB | 15.7 / 15.6 GiB |
| engine peak RSS | 55.3 GiB | 65.3 GiB |

Analysis: EXPERIMENTS.md E010 (decode anatomy) and E011 (Q8 vs Q6).

### q6-2x

load 50.0 s; peak VRAM MiB {'0': 15695, '1': 15535}; engine peak RSS 55.32 GiB; exe `upstream/build/gguf/strata`

| case | n | prompt tok | prefill t/s | decode t/s | TTFT s | window gap p50 ms | p99 ms | gen tok |
|---|---|---|---|---|---|---|---|---|
| prefill512 | 3 | 606 | 403.7 (371.9–404.8) | 64.9 (63.3–70.4) | 1.54 (1.54–1.68) | 37.8 (37.7–44.8) | 40.2 (40.2–56.6) | 32 |
| prefill2k | 3 | 2354 | 542.1 (533.6–546.1) | 62.2 (51.6–64.9) | 4.39 (4.35–4.46) | 39.7 (38.9–41.0) | 41.8 (41.5–57.1) | 32 |
| prefill8k | 3 | 10212 | 793.7 (790.6–793.9) | 68.2 (67.5–69.1) | 12.93 (12.92–12.97) | 39.8 (39.5–40.8) | 42.0 (42.0–56.1) | 32 |
| prefill32k | 3 | 37830 | 965.6 (963.5–968.3) | 59.2 (57.9–60.1) | 39.27 (39.20–39.36) | 41.2 (41.0–41.5) | 56.8 (43.6–57.8) | 32 |
| prefill64k | 3 | 76050 | 961.2 (960.4–961.5) | 63.7 (62.7–67.8) | 79.29 (79.24–79.33) | 42.0 (41.7–42.8) | 58.0 (44.0–58.1) | 32 |
| prefill128k | 3 | 146218 | 893.8 (893.5–893.8) | 60.7 (60.5–64.2) | 163.90 (163.84–163.92) | 42.5 (42.5–43.1) | 59.7 (44.9–60.0) | 32 |
| prefill256k | 0 (3 failed) | – | – | – | – | – | – | – |
| prefill252k (rerun, `q6-2x-252k`) | 2 | 251923 | 793.6 (789.6–797.5) | 56.8 (51.2–62.3) | 317.93 (316.43–319.42) | 46.7 (44.8–48.5) | 56.7 (48.6–64.9) | 32 |
| decode128 | 3 | 70 | 30.5 (21.5–32.8) | 57.8 (56.7–58.3) | 2.34 (2.17–3.30) | 38.5 (38.3–39.7) | 40.6 (40.4–41.9) | 128 |
| decode512 | 3 | 70 | 120.9 (114.8–130.4) | 58.1 (57.6–58.1) | 0.62 (0.57–0.65) | 38.2 (38.2–38.9) | 41.1 (40.6–42.4) | 512 |
| decode2048 | 3 | 71 | 99.1 (98.4–104.8) | 54.6 (54.4–57.6) | 0.63 (0.59–0.64) | 38.6 (38.5–38.8) | 41.5 (41.4–43.4) | 2048 |
| decode512@8k | 3 | 8323 | 734.4 (733.4–737.7) | 72.2 (71.6–73.0) | 11.39 (11.34–11.41) | 38.9 (38.6–39.4) | 43.1 (42.4–43.7) | 512 |
| decode512@32k | 3 | 30169 | 952.7 (952.0–956.8) | 71.0 (67.6–71.7) | 31.76 (31.64–31.78) | 40.1 (40.0–40.3) | 43.5 (43.4–43.6) | 512 |
| code | 3 | 58 | 84.3 (75.1–90.8) | 75.7 (67.2–77.0) | 0.73 (0.68–0.82) | 37.1 (37.0–37.7) | 49.7 (41.3–50.1) | 768 |
| reason | 3 | 88 | 142.5 (115.8–143.6) | 86.8 (86.4–88.0) | 0.66 (0.65–0.80) | 23.9 (23.7–24.0) | 40.7 (40.5–42.8) | 768 |
| json | 3 | 65 | 137.0 (125.7–138.3) | 96.5 (72.6–102.4) | 0.51 (0.51–0.56) | 24.0 (23.6–38.0) | 41.5 (40.9–41.9) | 768 |

### q8-2x

load 262.1 s; peak VRAM MiB {'0': 15721, '1': 15559}; engine peak RSS 65.3 GiB; exe `upstream/build/gguf/strata`

| case | n | prompt tok | prefill t/s | decode t/s | TTFT s | window gap p50 ms | p99 ms | gen tok |
|---|---|---|---|---|---|---|---|---|
| prefill512 | 3 | 517 | 300.4 (195.9–300.5) | 43.7 (20.5–43.9) | 1.77 (1.77–2.73) | 53.7 (50.1–98.2) | 73.4 (71.7–154.6) | 32 |
| prefill2k | 3 | 2014 | 500.8 (451.9–502.6) | 56.5 (38.3–59.5) | 4.07 (4.05–4.52) | 37.5 (35.3–55.1) | 52.9 (48.3–73.8) | 32 |
| prefill8k | 3 | 8806 | 705.0 (701.3–710.3) | 59.0 (58.6–69.6) | 12.54 (12.46–12.62) | 28.3 (25.9–35.5) | 60.5 (44.3–72.9) | 32 |
| prefill32k | 3 | 33472 | 929.9 (927.2–930.6) | 48.9 (47.8–53.2) | 36.10 (36.06–36.19) | 41.0 (40.8–42.8) | 66.2 (65.6–78.7) | 32 |
| prefill64k | 3 | 65232 | 953.2 (950.2–957.2) | 60.5 (57.5–64.4) | 68.58 (68.28–68.78) | 39.2 (29.6–41.9) | 49.7 (46.0–54.6) | 32 |
| prefill128k | 3 | 126698 | 902.2 (900.7–903.6) | 68.4 (68.4–68.6) | 140.72 (140.42–140.88) | 28.6 (27.8–29.0) | 45.9 (45.7–46.8) | 32 |
| prefill252k | 3 | 251918 | 780.7 (780.3–781.1) | 61.8 (56.6–64.5) | 323.08 (322.90–323.27) | 39.8 (33.8–40.4) | 48.0 (47.8–51.8) | 32 |
| decode128 | 3 | 70 | 19.0 (18.3–19.0) | 48.6 (48.3–50.7) | 3.74 (3.73–3.87) | 42.1 (38.6–45.0) | 55.8 (52.3–67.9) | 128 |
| decode512 | 3 | 70 | 106.1 (89.9–108.5) | 56.0 (54.5–56.4) | 0.71 (0.69–0.82) | 37.0 (37.0–37.2) | 52.1 (51.7–54.6) | 512 |
| decode2048 | 3 | 71 | 83.0 (70.5–83.7) | 58.7 (56.9–59.7) | 0.72 (0.71–0.88) | 34.8 (34.7–36.6) | 49.6 (48.4–51.7) | 2048 |
| decode512@8k | 3 | 8323 | 701.9 (701.2–705.4) | 67.8 (65.1–71.5) | 11.92 (11.86–11.94) | 29.9 (29.7–32.6) | 56.0 (54.9–63.5) | 512 |
| decode512@32k | 3 | 30169 | 921.0 (918.5–921.1) | 66.1 (63.4–67.6) | 32.85 (32.85–32.96) | 30.7 (28.3–32.0) | 47.3 (46.9–55.0) | 512 |
| code | 3 | 58 | 54.3 (51.0–58.4) | 62.4 (61.5–69.1) | 1.12 (1.05–1.19) | 33.7 (30.8–33.7) | 59.6 (52.7–68.1) | 768 |
| reason | 3 | 88 | 91.9 (81.8–102.7) | 72.9 (69.2–76.5) | 1.03 (0.92–1.15) | 27.7 (27.0–31.1) | 87.9 (77.1–99.2) | 768 |
| json | 3 | 65 | 56.4 (56.2–61.2) | 79.1 (64.6–87.8) | 1.20 (1.11–1.21) | 29.2 (26.2–33.5) | 71.8 (64.9–72.3) | 768 |

## Baseline B2: best upstream configuration (M1), 2026-12-09

`bench/configs/b2-q6-2x.json` = B1 plus `--spec 4 --spec-min-p 0.5` (E013) and `STRATA_SPLIT_MTP_BATCH=1` (E017). Kept: `--pipeline-windows 2` (E018), layer split auto/K=21 (E019), CPU prefill share default (E016). Same suite as B1, 3 reps, `bench/runs/m1-b2-20261209/q6-2x`.

**Result: B2 ≈ B1.** Geomean of case medians against B1: decode **+1.0%**, prefill **−0.9%**. Per case the range is −7% to +6% (json +5.9%, reason +5.9%, decode512 +4.0%; decode512@32k −6.1%, prefill512 −7.3%). That is inside the drift between sessions: prefill8k was 794 t/s in B1 and 748–768 on every arm measured today. The interleaved A/B gains (+3.4% decode, +2.3% prefill) are real but small, and they don't survive a cross-session comparison. **Conclusion: upstream's flag space is worth at most a few percent on this host.** Further gains have to come from our own kernels and scheduling (M3+). B2 stays the comparison target for the Rust engine because it is the best measured config, by a little.

### q6-2x (B2)

load 38.0 s; peak VRAM MiB {'0': 15719, '1': 15555}; engine peak RSS 58.08 GiB; exe `$REPO/upstream/build/gguf/strata`

| case | n | prompt tok | prefill t/s | decode t/s | TTFT s | window gap p50 ms | p99 ms | gen tok |
|---|---|---|---|---|---|---|---|---|
| prefill512 | 3 | 517 | 374.4 (299.1–375.3) | 60.7 (51.9–64.0) | 1.42 (1.42–1.78) | 32.0 (27.9–38.3) | 47.0 (46.6–67.6) | 32 |
| prefill2k | 3 | 2014 | 542.3 (529.8–543.5) | 72.7 (63.6–80.5) | 3.75 (3.75–3.85) | 44.8 (28.2–44.8) | 48.2 (48.2–51.4) | 32 |
| prefill8k | 3 | 8806 | 767.8 (767.2–769.1) | 70.4 (66.2–73.4) | 11.52 (11.50–11.53) | 45.8 (39.9–46.4) | 50.5 (49.6–63.4) | 32 |
| prefill32k | 3 | 33472 | 967.2 (967.2–967.4) | 57.8 (52.5–67.4) | 34.69 (34.69–34.69) | 48.5 (48.4–50.1) | 51.1 (50.6–64.3) | 32 |
| prefill64k | 3 | 65232 | 977.7 (977.6–980.5) | 66.7 (61.1–66.7) | 66.84 (66.68–66.86) | 48.6 (48.4–49.1) | 51.1 (51.0–66.2) | 32 |
| prefill128k | 3 | 126698 | 919.1 (918.3–919.5) | 66.6 (66.5–71.0) | 138.08 (138.06–138.17) | 36.5 (36.1–37.4) | 53.0 (53.0–68.2) | 32 |
| prefill252k | 3 | 251918 | 793.1 (793.0–793.1) | 63.5 (61.9–67.9) | 318.04 (318.03–318.07) | 51.1 (36.6–51.8) | 55.6 (55.3–55.6) | 32 |
| decode128 | 3 | 70 | 21.0 (16.9–21.3) | 57.4 (57.3–57.8) | 3.38 (3.32–4.18) | 41.9 (38.8–42.5) | 47.1 (46.6–50.9) | 128 |
| decode512 | 3 | 70 | 123.1 (118.6–131.9) | 60.4 (53.1–61.1) | 0.61 (0.57–0.63) | 34.1 (33.9–39.9) | 48.6 (47.0–48.8) | 512 |
| decode2048 | 3 | 71 | 104.7 (104.1–107.9) | 56.7 (56.2–60.2) | 0.60 (0.58–0.61) | 39.1 (38.5–42.9) | 48.9 (48.7–50.9) | 2048 |
| decode512@8k | 3 | 8323 | 749.2 (749.1–750.4) | 72.0 (71.1–73.8) | 11.16 (11.15–11.16) | 41.1 (38.5–41.5) | 50.0 (50.0–51.7) | 512 |
| decode512@32k | 3 | 30169 | 958.3 (957.9–966.2) | 66.7 (65.5–70.0) | 31.57 (31.33–31.58) | 36.2 (35.1–42.4) | 52.4 (51.5–52.4) | 512 |
| code | 3 | 58 | 90.1 (64.0–98.2) | 72.6 (69.3–78.5) | 0.68 (0.63–0.94) | 33.7 (32.2–34.0) | 49.1 (48.5–64.1) | 768 |
| reason | 3 | 88 | 147.2 (143.5–147.6) | 91.9 (84.8–92.8) | 0.64 (0.64–0.65) | 28.2 (28.2–32.6) | 47.6 (47.5–48.2) | 768 |
| json | 3 | 65 | 143.4 (142.6–144.9) | 102.2 (99.0–105.6) | 0.49 (0.49–0.49) | 28.5 (28.3–28.9) | 48.6 (47.9–48.8) | 768 |

## Rust Q6 greedy decode on two P5000s

E035 used a 12-token prompt, 128 generated tokens, T=1, split at layer 21 and four interleaved pairs. Wall time includes host argmax. Load and prompt processing are measured separately. Run `m5-e035-20261209` contains the resolved command, per-run measurements, output hashes and kernel event timings.

| Dense Q8_0 layout | Wall tokens/s, median (range) | Median forward, ms | Load, s |
|---|---:|---:|---:|
| GGUF | 45.84 (45.43–45.87) | 21.49 | 10.10 |
| Separate quant and scale planes | 48.87 (48.83–48.90) | 20.13 | 10.85 |

The repack improved wall throughput by 6.6% on this short-context greedy case. All eight output ID streams match. A separate 202-position code sequence matched byte for byte for taps and logits.

## API (A2): upstream server.py on `strata-wm --serve`, Q6, two P5000s, 2026-12-10

- Run `a2-api-warm-20261210` (`bench/serve/api_bench.py`, commit in its config.json).
- Setup:
  - thinking on (effort high); 3 reps, order rotated per rep;
  - greedy = `temperature 0, seed 1`; sampled = `0.6 / top_p 0.95 / top_k 20, seed 1`;
  - context 2048, MTP on, `WM_Q8_PLANES=1 WM_GRAPH=1`.
- What is reported:
  - TTFT = client time to the first streamed delta;
  - decode = the server's `predicted_per_second` (non-stream), with the client-side stream figure after it;
  - medians, ranges in brackets.
- `short` and `code` are production's bench.py prompts and max_tokens (256 / 384). `doc1k` is 4.2K characters of `docs/MVP_PLAN.md`, max_tokens 192.
- Run `a2-api-20261210` (2 short warm-ups) had its whole first rep at 65–72 t/s. The warm-up is now one full request per case and mode.

| Case / mode | Prompt tok | TTFT ms | Prompt t/s | Decode t/s server | Decode t/s client | MTP accept |
|---|---:|---:|---:|---:|---:|---:|
| short / greedy | 50 | 461 | 105 | 106.4 (100.3–108.6) | 102.6 (102.5–105.5) | 0.67 |
| short / sampled | 49 | 456 | 106 | 92.7 (88.6–93.9) | 87.2 (84.4–97.1) | 0.67 |
| code / greedy | 65 | 526 | 120 | 111.4 (110.9–113.7) | 111.3 (110.2–111.9) | 0.70 |
| code / sampled | 64 | 540 | 119 | 95.8 (92.1–97.0) | 95.5 (95.5–102.5) | 0.67 |
| doc1k / greedy | 1247 | 6279 | 199 | 105.5 (104.9–111.9) | 108.8 (106.3–109.6) | 0.74 |
| doc1k / sampled | 1246 | 6276 | 199 | 92.3 (86.4–95.8) | 90.2 (90.1–99.2) | 0.70 |

**Production, from its log only (unverified comparison).** Source: `strata-sweep` arm `q4-q6-2x-20261209`, results.jsonl. Same prompts, max_tokens, greedy settings and thinking level, but:
- context 262144, not 2048;
- a different salt (60 / 75 prompt tokens);
- 2 reps, not interleaved with ours.

| Case | Prompt ms | Decode t/s |
|---|---:|---:|
| short | 552 / 754 | 66.7 / 63.8 |
| code | 767 / 610 | 70.0 / 71.8 |

Short prompts read at ~100–120 t/s, and a 1.25K prompt at 199 t/s (6.3 s TTFT). Prompt reading is A4's.

## Q6 MVP prefill (A4-4)

[A4-4 run config](bench/runs/a4-q6-ctx2016-20261210/config.json) records four interleaved
pairs with identical Q6 weights, 2,016 input IDs, 32 greedy outputs, 2,048 context,
planar dense weights, CUDA graphs, and MTP depth 3 at a 0.5 gate. TTFT starts after
model load. Peak MiB are device-wide samples at 100 ms intervals.

| Prefill path | Median TTFT | Prompt tokens/s | Sampled peak MiB, GPU 0 / 1 |
|---|---:|---:|---:|
| Windows | 9.98 s | 201.9 | 16,217 / 15,231 |
| 256-row chunks | 5.14 s | 392.3 | 16,221 / 15,235 |

TTFT fell 48.5% by median, with all four pairs faster and all eight ID streams
identical. Paired TTFT changes and sample timing ranges are in the
[summary](bench/runs/a4-q6-ctx2016-20261210/summary.json).

## Rust Q6 prefill after the A4 campaign, 2026-12-11

Two P5000s, H2 tensor parallel, `strata-wm generate` with warm pages. The values are prompt t/s as the engine reports it, the mean of two runs. Settings: `WM_Q8_PLANES=1 WM_GRAPH=1`; MTP on where marked. Fixtures are `bench/ctx/mix-*.tokens`, which are local and not committed (their source text is not cleared for this public repo); the 2K prompt is the A4-4 prompt. Detail, history and profile: [docs/PREFILL_OPTIMISATION.md](docs/PREFILL_OPTIMISATION.md); each step is in EXPERIMENTS.md (A4-7 … A4-34).

| Prompt | Default (f32 KV) | `WM_KV=f16` (opt-in, lossy) | Upstream B2 (nearest length) |
|---:|---:|---:|---:|
| 512, MTP | 780 | 781 | 374 |
| 2,000, MTP | 956 | 959 | 542 |
| 8,192, MTP | 945 | 976 | 768 |
| 16,384 | 956 | 1,012 (975 with MTP) | — |
| 32,768 | 918 | 992 | 967 |
| 65,536 | OOM | 950 | 978 |
| 128K | OOM | OOM | 919 |

On the A4-6 baseline (2026-12-10): 2K with MTP 387 → 956 t/s; 8K 451 → 945 t/s.

## Q6 final-campaign baseline (Q6F-0, commit 364f0bc), 2026-12-11

Two P5000s, H2 tensor parallel, `strata-wm generate` via `bench/ctx/sweep.sh`. Run `bench/runs/q6f-base-364f0bc`; per-run config, binary hash and clocks are in that directory.
- **Settings:** `WM_Q8_PLANES=1 WM_GRAPH=1`, capacity = prompt + 512, 400 new tokens.
- **Arms:** MTP (defaults then: depth 3, cut 0.5) and plain greedy (`WM_SPEC=off`).
- **Fixtures:** source-code needle prompts (`bench/ctx/make_fixture.py`, kept outside Git). The needle was found in every run.
- **Reps:** 2, interleaved. Values are means. The two reps agree within 0.3% (one MTP outlier at 2K: 99.3 / 104.6), and their id streams are identical at every size.

| Context | Prefill t/s | Greedy decode t/s | MTP emitted t/s | KV during decode |
|---|---|---|---|---|
| 512 | 782 | 75.0 | 94.0 | resident |
| 2K | 960 | 69.5 | 102.0 | resident |
| 8K | 1,021 | 69.7 | 112.9 | resident |
| 16K | 1,032 | 69.4 | 88.2 | resident |
| 32K | 1,033 | 69.1 | 83.9 | resident |
| 48K | 1,027 | 68.8 | 96.5 | resident |
| 64K | 1,001 | 68.3 | 94.0 | promoted (C8) |
| 80K | 992 | 67.9 | 111.1 | promoted |
| 96K | 981 | 67.3 | 77.1 | promoted |
| 112K | 968 | 66.8 | 85.2 | promoted |
| 128K | 957 | 66.3 | 68.7 | promoted |
| 192K | 914 | 59.5 | 78.1 | paged |
| 252K | 869 | 59.8 | 72.5 | paged |

Prefill is the MTP arm's (greedy prefill is within 1% above 8K). MTP emitted t/s depends on how predictable the generated text is, not on the context length. Q6F results against this baseline: [docs/Q6_FINAL_OPTIMISATION.md](docs/Q6_FINAL_OPTIMISATION.md).

## Q6 final, after the Pascal research (Q6R, main 7fd1479), 2026-12-12

Same method as Q6F-0 above:
- `bench/ctx/sweep.sh`, `WM_Q8_PLANES=1 WM_GRAPH=1`, capacity = prompt + 512, 400 new tokens, source-code needle fixtures, 2 reps interleaved; values are means.
- Run directory `bench/runs/q6r-final-7fd1479`; binary sha256 8d19c4f8…
- MTP defaults now: depth 3, cut 0.8 (Q6F-D2).
- The needle was found in every run. The reps agree within 1%. The id streams are identical across reps **and** across the MTP and greedy arms at every size.

| Context | Prefill t/s | vs Q6F-0 | Greedy decode t/s | MTP emitted t/s | KV during decode |
|---|---|---|---|---|---|
| 512 | 912 | +16.5% | 74.9 | 92.4 | resident |
| 2K | 1,113 | +16.0% | 69.5 | 104.2 | resident |
| 8K | 1,173 | +14.9% | 69.7 | 114.7 | resident |
| 16K | 1,187 | +15.0% | 69.3 | 87.5 | resident |
| 32K | 1,186 | +14.8% | 69.2 | 83.1 | resident |
| 48K | 1,178 | +14.7% | 68.8 | 96.2 | resident |
| 64K | 1,142 | +14.1% | 68.2 | 95.1 | promoted |
| 80K | 1,126 | +13.6% | 67.8 | 112.8 | promoted |
| 96K | 1,110 | +13.2% | 67.2 | 77.8 | promoted |
| 112K | 1,095 | +13.1% | 66.8 | 87.3 | promoted |
| 128K | 1,079 | +12.8% | 66.2 | 71.3 | promoted |
| 192K | 1,019 | +11.5% | 59.5 | 77.7 | paged |
| 252K | 967 | +11.3% | 60.0 | 75.0 | paged |

- Prefill is the MTP arm's; greedy prefill is within 0.5% above 8K.
- The prefill gain is the Q6R kernels (bitwise; docs/Q6R_PASCAL_RESEARCH.md). It shrinks with context because the context-dependent share grows: attention, and the paged KV above 128K.
- Against the upstream reference (B1: v0.2.29, production arguments, Q6 on two cards):
  - prefill at 32K is 1,186 vs 966 t/s;
  - at 128K, 1,079 vs 894;
  - at 252K, 967 vs 794: engine prefill 267 s vs upstream API TTFT 318 s.

At the 256K ceiling (capacity 262,144, `bench/runs/q6r-final-7fd1479-cap256k`, 2 reps):

| Context | Prefill t/s | Greedy decode t/s | MTP emitted t/s | KV during decode |
|---|---|---|---|---|
| 64K | 1,134 | 68.2 | 95.2 | promoted |
| 96K | 1,105 | 67.2 | 77.7 | promoted |
| 128K | 1,072 | 66.2 | 72.0 | promoted |

- Prefill is within 0.6% of the capacity = prompt + 512 runs. Decode is the same, because the KV is sized to occupancy (C10).
- The ids are identical to the prompt + 512 runs.

## Q6 RC2 in production (q6-rc2, profile rc2-96k), 2026-12-13

Through the production API (upstream front end, key auth), 94,019-token prompt (`src-94k`, the C7 fixture builder), `reasoning_effort` off, 71–77 completion tokens. Embeddings served by the same engine. Details: docs/Q6_DEPLOYMENT.md.

| Setting | TTFT | Decode t/s | Lowest free VRAM, card 0 / 1 |
|---|---|---|---|
| 96K ceiling, KV auto (paged, then promoted) | 85.2 s | 93.0 | 514 / 506 MiB |
| 96K ceiling, KV resident | 83.1 s | 91.1 | 182 / 198 MiB (prefill peak) |
| same, with embedding requests every 0.5 s | 82.8 s | 90.7 | 182 / 166 MiB |
| same prompt again, sampled (checkpoint restore) | 0.3 s | 95.8 | 518 / 508 MiB |

- Decode differences are within noise at 71–77 tokens.
- Embeddings during the prompt: 196 / 196, p50 10.7 ms, max 37 ms; idle 2.2–2.9 ms.

## Q6 RC2 final candidate (rc2-gen d7a9eb0: G1-G4, G7, G11-G14 default on), 2026-12-12

`bench/ctx/sweep.sh`, 400 new tokens, capacity n + 512; RC2 1 rep (time budget), RC1 reference `bench/runs/q6r-final-7fd1479` (2 reps). Run: `bench/runs/rc2-final-d7a9eb0`. Proposal: docs/Q6_RC2_PROPOSAL.md.

| Context | Prefill t/s RC1 → RC2 | Greedy t/s RC1 → RC2 | MTP t/s RC1 → RC2 | free MiB during decode (card 0 / card 1) | KV | Needle | ids == RC1 |
|---|---|---|---|---|---|---|---|
| 8K | 1172.8 → 1157.1 (-1.3%) | 69.7 → 70.8 (+1.6%) | 114.7 → 134.5 (+17.3%) | 1416/1408 (RC1 1408/1438) | resident | ok | 2/2 full; accepted 282→282 |
| 32K | 1186.0 → 1186.6 (+0.1%) | 69.2 → 70.1 (+1.3%) | 83.1 → 93.1 (+12.0%) | 1140/1134 (RC1 1132/1164) | resident | ok | 2/2 full; accepted 184→184 |
| 128K | 1079.0 → 1076.2 (-0.3%) | 66.2 → 67.3 (+1.7%) | 71.3 → 82.2 (+15.2%) | 114/106 (RC1 104/134) | promoted | ok | 2/2 full; accepted 183→183 |

- MTP decode +12 to +17% over RC1 (+4 to +6% over the 9597090 candidate below); greedy +1.3 to +1.7%.
- Output ids identical to RC1 in full (`raw/*.ids`), MTP acceptance identical.
- Prefill unchanged. The 8K MTP row (1,157) was noise: four alternating 8K MTP runs with G13 / G14 off and on gave 1,170-1,173 t/s, equal to RC1's 1,173. Greedy 8K prefill 1,198 vs 1,199.
- At the release ceiling (capacity 262,144), 128K MTP: 81.8 t/s vs RC1 72.0, needle ok, ids identical, KV promoted; card 1 free during decode 64 MiB (RC1 92). Run: `bench/runs/rc2-final-d7a9eb0-cap256k`.
- Card 1 free memory at the 128K + MTP edge 106 MiB (RC1 134): G13's 37 MiB draft-head copy. KV still promoted.

## Q6 RC2 candidate (rc2-gen 9597090: G1 + G2 + G3 + G3b + G4 default on), 2026-12-12

Same sweep as the Q6R final (`bench/ctx/sweep.sh`, 400 new tokens, 2 reps, capacity n + 512, ids identical across reps); the RC1 reference is `bench/runs/q6r-final-7fd1479` (q6-rc1's engine source). Run: `bench/runs/rc2-cand-9597090`. All changes exact: greedy ids and MTP acceptance counts are unchanged; only speed differs.

| Context | Prefill t/s | vs RC1 | Greedy decode t/s | MTP emitted t/s | KV during decode | Needle |
|---|---|---|---|---|---|---|
| 512 | 867 | -4.9% | 75.0 | 97.8 | resident | ok |
| 2K | 1,106 | -0.6% | 70.4 | 114.2 | resident | ok |
| 8K | 1,173 | +0.0% | 70.6 | 126.8 | resident | ok |
| 16K | 1,187 | +0.0% | 70.2 | 94.7 | resident | ok |
| 32K | 1,186 | -0.0% | 70.0 | 89.3 | resident | ok |
| 48K | 1,179 | +0.1% | 69.7 | 104.8 | resident | ok |
| 64K | 1,142 | -0.0% | 69.0 | 104.1 | promoted | ok |
| 80K | 1,126 | -0.0% | 68.4 | 125.2 | promoted | ok |
| 96K | 1,112 | +0.2% | 68.1 | 84.0 | promoted | ok |
| 112K | 1,096 | +0.1% | 67.6 | 95.3 | promoted | ok |
| 128K | 1,080 | +0.1% | 67.1 | 77.8 | promoted | ok |
| 192K | 1,023 | +0.4% | 60.2 | 83.9 | paged | ok |
| 252K | 967 | +0.0% | 60.5 | 80.3 | paged | ok |

- MTP decode +6 to +11% at every context (8K 114.8 → 126.8, 64K 94.9 → 104.1, 96K 77.8 → 84.0, 128K 70.7 → 77.8); greedy +0.3 to +1.5% (G4).
- Prefill unchanged from 2K to 252K. At 512 the first rep ran cold (832 t/s MTP); the second rep is within 1% of RC1 (902 vs 911).
- Sampled serving (G2, not in this table): seeded ids identical; sampled MTP +11 to +15%, sampled plain +6 to +9%.

## Embeddings: strata-embed, bge-small-en-v1.5 Q8_0 (RTX 6000 host, GPU 1), 2026-12-11

Same model, GGUF and normalisation in every arm; inputs fixed by a seeded generator (config in each run directory).
Interleaved rounds; medians. Not yet measured on the P5000s.

| Run | act / weights | rows per pass | process VRAM | query ~20 tok | 8 × ~430 tok |
|---|---|---|---|---|---|
| embed-e003-20261211 | **x2 / q8 (default)** | 1024 | 124 MiB | 1.56 ms | 28.2 ms |
| embed-e003-20261211 | int8 / q8 | 1024 | 122 MiB | 1.21 ms | 23.5 ms |
| embed-e003-20261211 | f32 / q8 | 1024 | 126 MiB | 3.32 ms | 52.7 ms |
| embed-e003-20261211 | x2 / q4 | 1024 | 114 MiB | 1.67 ms | 28.3 ms |
| embed-e002-20261211 | x2 / q8 | 2048 | 132 MiB | 1.56 ms | 24.6 ms |
| embed-e001-20261211 | x2 / q8, stack limit 1 KiB | 2048 | 204 MiB | 1.56 ms | 24.6 ms |

Idle: 0 MiB of arena or context after `idle_release_secs` (3 MiB driver bookkeeping); cold request 232 ms over HTTP.
Unverified comparison: llama.cpp CPU service on the production host, query 36 ms, 8 × 500 tokens 8.45 s (4 threads,
`$EXT/embed-bench/results-contention.jsonl`).

## Planned (after M0.5)

- Section-20 suite on Q6, Q8 and Ultra:
  - cold prefill at 512 / 2K / 8K / 32K / 64K / 128K / 256K;
  - decode of 128 / 512 / 2048 tokens at several context lengths;
  - TTFT, p50/p99 inter-token latency;
  - peak RAM/VRAM; GPU clocks, temperature and power.
- Each measured 3 or more times, interleaved, with raw data in `bench/runs/<run-id>/`.

## 2x Quadro RTX 6000, branch `rtx6000-s2`: RC2 vs T005–T023, 2026-12-13

Q6, `WM_Q8_PLANES=1 WM_GRAPH=1`, 400 new tokens, source-code fixtures; run `t6k-s2-20261213`. Ids identical. Not measured on P5000.

| Context | Prompt t/s | Greedy t/s | MTP t/s | Peak VRAM per card |
|---|---|---|---|---|
| 8K | 2211 → **3465** (+56.7%) | 126.5 → **136.2** (+7.7%) | 235.6 → **250.8** (+6.4%) | 14.9 → 14.9 GiB |
| 32K | 2285 → **3722** (+62.9%) | 124.8 → **134.3** (+7.7%) | 161.7 → **172.5** (+6.7%) | 15.1 → 15.1 GiB |
| 96K | 2023 → **3593** (+77.6%) | 119.8 → **129.8** (+8.3%) | 166.6 → **176.6** (+6.0%) | 15.5 → 15.8 GiB |
| 128K | 1939 → **3500** (+80.5%) | 118.5 → **127.5** (+7.6%) | 143.9 → **152.1** (+5.7%) | 15.8 → 16.1 GiB |

## 2x Quadro RTX 6000, branch `rtx-t030-reads`: prompt launches that fill the card (T092, T095–T100), 2026-12-23

Q6, H2 split, context 147456; run `t6k-fill`. Output identical in every run. Not measured on P5000.

| Prompt | Production (f83a3dd) → this branch, t/s | Prompt | Switches off → on, t/s |
|---|---|---|---|
| 8K | 3544 → **3704** (+4.5%) | 256 | 1570 → **1901** (+23%) |
| 32K | 4050 → **4184** (+3.3%) | 512 | 2346 → **2709** (+16%) |
| 64K | 3948 → **4081** (+3.4%) | 1024 | 3168 → **3430** (+9%) |

Decode within 1% (it does not use these kernels).

## 2x Quadro RTX 6000 with NVLink, branch `qwen4-q8`: short turns, copied drafts, compactions beside a reply (AQ1 to AQ12), 2026-12-28

UD-Q6_K_XL, `WM_Q8_PLANES=1 WM_GRAPH=1`, settings in turns (a b b a). Logs and scripts: `bench/runs/aq3-12`, `bench/aq`. "Before" is commit AQ1 (the engine of `seamless` 146e885 for Qwen4).

| Time to the first token, new text on a 20K conversation (ms, medians of 4) | 20 tokens | 64 | 100 | 200 | 400 | 900 |
|---|---|---|---|---|---|---|
| before | 58.5 | 131.6 | 140.7 | 142.9 | 207.6 | 331.3 |
| now | **51.4** | **60.2** | **67.3** | **93.6** | **146.1** | **274.7** |

| Workload | before | now | |
|---|---|---|---|
| 4,000 new tokens on a 4K conversation, first token (AQ12) | 1,092 ms | 1,009 ms | same replies |
| replies, seven texts, greedy (AQ3) | 289 t/s | 342 t/s | same tokens |
| replies, seven texts, sampled (AQ3) | 303 t/s | 359 t/s | same distribution |
| reply / compaction writing beside it (AQ4) | 153 / 163 t/s | 162 / 196 t/s | same tokens |
| longest gap in a reply while a compaction reads (AQ8) | 207 ms | 80 to 105 ms | |
| 24,000 tokens read beside a reply (AQ8) | 10.8 s | 7.5 s | |
| first prompt after a start, n-gram table not in memory (AQ7) | 27.2 s | 14.0 s | |

