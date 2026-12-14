# P001: single-P40 bring-up smoke (2026-12-14) — timings UNVERIFIED

- **Why unverified:** the run ran at the default application clock 1303 MHz, not the 1366 MHz test pin (a driver reinstall had reset it; `gpu.csv`). One run, no A/B. It shows that the path works, not how fast it is.
- **Binary:** branch `p40` at main 4eb5d29, `target/p40/release/strata-wm`, built `WM_CUDA_ARCH=sm_61`, CUDA 12.9.86, rustc 1.99.0; `tools/check_isa.sh` logic: 0 VEX/EVEX instructions.
- **Host:** i7-4770K, 31 GiB RAM, Tesla P40 24 GiB (PCIe 3.0 x16), driver 580.178.04 (docs/p40/HARDWARE.md).
- **Model:** `trunk40-UD-Q6_K_XL.gguf` + `Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf` (same files as production on the P5000 host).
- **Command:** the one in `bench/p40/smoke.sh` (`ref-forward --gpu 0 --no-taps`, 16 fixed token ids), page cache cold for the trunk.

## Result

- Placement `split [(0,0)], resident_experts: false`: 2.40 GiB resident on the P40, experts streamed from host; load 7.2 s.
- Per position 4.02 s (pos 0) falling to 0.66–1.1 s as the page cache warmed (`tokens.txt`). Wall 33.8 s for 16 positions.
- Peak VRAM 3,243 MiB; peak host RAM used 9.7 GiB; GPU at most 31 °C; no thermal or power throttle reasons (`gpu.csv`: 0x0 in 67 of 68 samples, 0x4 = SW power cap at idle).
- Argmax ids are in `tokens.txt`; not yet checked against the P5000 TP engine or wm-ref (P002).
