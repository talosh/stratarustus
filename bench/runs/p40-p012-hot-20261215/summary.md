# P012: Q4 / Q5 / Q6 decode with hot experts fixed, cold ones page-locked (2026-12-15)

P40 pinned 3615/1366 MHz, no throttling in any run; branch `p40`, AVX2 host build, CUDA 12.9. `generate`, l4-json (701 ids),
256 new tokens, own PLE shards, `--expert-vram 18`, `--expert-ram` 6 / 8.5 / 10.5, hot list from the other three prompts.
Interleaved Q4, Q5, Q6, three rounds. The quants generate different text, so the token streams differ between them.

| ms per decoded token (median of the run) | r1 | r2 | r3 | median |
|---|---|---|---|---|
| Q4 | 27.78 | 27.51 | 27.52 | **27.52** |
| Q5 | 27.78 | 27.71 | 27.21 | **27.71** |
| Q6 | 29.79 | 29.34 | 29.39 | **29.39** |

Raw output `q<quant>-r<round>.txt`, telemetry `.gpu.csv`. Profile of a separate Q6 run (nsys, 64 decoded tokens): `nsys-q6.txt`.
