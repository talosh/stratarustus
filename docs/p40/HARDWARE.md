# HARDWARE — P40 host (branch `p40`)

Measured or read on 2026-12-14. Host-specific paths and access are in `local/HOST_PATHS.md` (not in Git).

| Item | Value | Source |
|---|---|---|
| CPU | Intel i7-4770K (Haswell, 4C/8T, 3.5–3.9 GHz). AVX2, FMA, F16C, BMI2: the build detects and uses them (AGENTS.md rule 9) | `lscpu`, `strata-wm doctor` |
| RAM | 31.3 GiB (32,091 MiB); ZFS ARC capped at 512 MiB, min 256 MiB (owner, 2026-12-17; was 6 GiB). Do not set `primarycache=metadata`: the model files are mmap'd | `free -m`, `/sys/module/zfs/parameters/zfs_arc_max` |
| GPU used | Tesla P40, GP102, sm_61, 24,576 MiB, PCIe 3.0 x16; max SM 1531 MHz, default app clock 1303 MHz, no auto-boost; power limit 250 W | `nvidia-smi -q` |
| Test pin | application clocks MEM 3615 / SM 1366 MHz (owner: avoids thermal throttle, keeps runs comparable). `-lgc` is not supported on the P40. Production runs unpinned | `bench/p40/pin_check.sh` |
| Other GPU | Quadro M6000 (Maxwell, 12 GB): not used by this work | `nvidia-smi` |
| Driver / CUDA | 580.178.04; nvcc 12.9.86 at `/usr/local/cuda-12.9` (same as the P5000 host) | `nvidia-smi`, `nvcc --version` |
| Toolchain | rustc/cargo 1.99.0 (same as the P5000 host); gcc 8.5.0 | `--version` |
| OS | Rocky Linux 8.5, kernel 4.18.0-348.20.1 | `uname -r` |
