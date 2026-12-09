# HARDWARE

The measured machine. Every fact gives its source. *Unmeasured* rows wait for M0.2 (`bench/hw/`).
Snapshot taken 2026-12-09 with the commands shown; this is not yet a `bench/runs/` run.

## Inventory

| Item | Value | Source |
|---|---|---|
| OS / kernel | Ubuntu 24.04.5 LTS, 6.8.0-151-generic | `lsb_release`, `uname -r` |
| CPU | 2x Xeon X5680 @ 3.33 GHz (max 3.458 GHz turbo), 6 cores / 12 threads per socket, 24 logical | `lscpu` |
| ISA | SSE2, SSSE3, SSE4.1/4.2, POPCNT, AES-NI, PCLMULQDQ. **No AVX/AVX2/FMA/F16C** | `/proc/cpuinfo` |
| Caches | L1d 32 KiB/core, L2 256 KiB/core, L3 12 MiB/socket | `lscpu` |
| RAM | 125 GiB total (`free -g`); 128800 MB node 0 | `free`, `numactl --hardware` |
| NUMA | **one node seen: "No NUMA configuration found"** (no SRAT table from Apple firmware). All 24 CPUs and all memory report as node 0 | `dmesg`, `numactl --hardware` |
| GPUs | 2x Quadro P5000, 16384 MiB each, max SM 1733 MHz, mem 4513 MHz, power limit 180 W, VBIOS 86.04.69.00.01 / .3F | `nvidia-smi` |
| GPU PCI | GPU0 05:00.0, GPU1 06:00.0; `topo -m`: GPU0–GPU1 **PHB** (same host bridge); NUMA affinity none (`numa_node` = -1) | `nvidia-smi topo -m`, sysfs |
| PCIe link | max Gen2 x16; at idle **Gen1** x16 (power saving). Under load: *unmeasured* | `nvidia-smi --query-gpu=pcie.*` |
| Driver / CUDA | 580.178.04; nvcc 12.9.86 at `/usr/local/cuda-12.9` | `nvidia-smi`, `nvcc --version` |
| Toolchain | rustc/cargo 1.99.0, cmake 3.28.3; `perf`, `nsys` present; **`ncu` absent** | `--version` |
| Storage | `/` 457 GB (137 GB free); `/mnt/ssd_cache` 477 GB (54 GB free); `/mnt/StorageMedia` 11 TB (network/array, `storage`) | `df -h` |

## Implications already known

- **NUMA is invisible**, so `numactl --membind` and libnuma can't place memory per socket. M0.2 must find out whether memory is local per socket (latency/bandwidth from a pinned core across physical ranges) or interleaved by firmware. Brief section 10 depends on the answer.
- **No P2P path is expected** between the cards. Card-to-card copies go through host memory over PCIe Gen2. M0.2 measures the latency and bandwidth, and H2 in ROADMAP.md depends on them.
- **No AVX**, so prebuilt upstream engines exit at start (EXPERIMENTS.md E001). Everything is built with an SSE4.2 floor.

## To measure (M0.2)

- CPU:
  - memory bandwidth and latency per core and per socket pair, single and combined;
  - SSE int8/fp32 throughput;
  - SMT on vs off.
- PCIe:
  - host-to-device and device-to-host, pageable vs pinned, 4 KB to 256 MB;
  - bidirectional; both cards at once;
  - card to card through the host;
  - small-transfer latency.
- GPU:
  - DRAM bandwidth;
  - FP32 and DP4A throughput;
  - kernel launch and CUDA graph launch overhead;
  - sustained clocks, temperature and power over 10 minutes.
