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
- **P2P is reported as supported but is unusably slow** (50 ms per 32 KiB with peer access enabled). Exchanges between the cards go through pinned host memory (~25 µs per 32 KiB).
- **No AVX**, so prebuilt upstream engines exit at start (EXPERIMENTS.md E001). Everything is built with an SSE4.2 floor.

## Measured: GPUs and PCIe (run `hw-20261209-1407`, `bench/hw/gpu_hw.cu`)

Both cards gave the same numbers within 2%.

| Quantity | Value | Notes |
|---|---|---|
| DRAM read / copy | **273 / 257 GB/s** | 95% of the 288 GB/s spec; 2 GiB float4 kernels |
| Sustained 10 min, memory-bound, both cards | 272 GB/s each; SM 1733 MHz throughout; 58 / 64 °C; ~86 / 88 W; no throttle reasons | fans pinned by the host's `mp51-pcie-fan-max` service |
| FP32 / DP4A | 6.3–6.4 TFLOPS / 30.2–30.4 TOPS | simple register kernels; spec is ~8.9 TF at 1733 MHz, so FP32 is a lower bound |
| H2D / D2H pinned, ≥1 MiB | 5.7–6.0 / 6.3–6.7 GB/s | Gen2 x16 |
| H2D / D2H pageable | ~3.6 GB/s | pinned staging is worth ~1.7x |
| 64 KiB copy | 3.4 / 4.0 GB/s | |
| Both directions at once, one card | 11.4 GB/s total | full duplex |
| Both cards H2D / D2H at once | 11.9 / 13.3 GB/s total | **no shared upstream bottleneck** |
| Copy + sync round trip | 4 B: 5.9 / 6.3 µs; 32 KiB: 12.3 / 11.2 µs; 64 KiB: 17.8 / 16.1 µs | H2D / D2H |
| Kernel launch | 2.7 µs queued; 6.9 µs launch + sync | |
| CUDA graph | 0.55 µs per node; 100-node graph + sync 61 µs | |
| **P2P capability** | **supported both ways** (`cudaDeviceCanAccessPeer` = 1) | PHB topology; earlier "no P2P" assumption was wrong |
| GPU0 → GPU1, 32 KiB, peer access **not** enabled | `cudaMemcpyPeer` 27.7 µs; host-staged D2H + H2D 24.5 µs; zero-copy mapped flag 60 µs | the driver stages through the host |
| GPU0 → GPU1 with `cudaDeviceEnablePeerAccess` | **32 KiB copy 49.6 ms; 1 MiB at 0.018 GB/s, 64 MiB at 0.81 GB/s; kernel P2P write + flag 99 ms** (run `hw-20261209-1419`) | **P2P is pathological on this chipset (5520-class IOH): never enable peer access.** The card-to-card path is host-staged (~25 µs per 32 KiB) |

Per-SM issue rates (Q6F-A2, `bench/kern/hwpeak.cu`, one P5000, 20 SMs; warp instructions per clock per SM unless noted):

| Instruction | Rate | Notes |
|---|---|---|
| IDP4A | 122.8 lanes/clk | = FFMA; the int8 dot product is not faster than f32 FMA per instruction, only 4x denser |
| FFMA | 122.8 lanes/clk | |
| I2F | 31.7 lanes/clk | quarter rate; not on the expert kernel's critical path (removing it changes nothing) |
| LDS.32 | ~0.89 | |
| LDS.128 | ~0.19 | 16 B/lane; no broadcast benefit when lanes read the same address |

So a kernel that feeds one DP4A per 4-byte shared load per lane is bound by LDS issue, not DP4A. Measured expert GEMM
reaches ~18% of DP4A peak (docs/Q6_FINAL_OPTIMISATION.md).

What this means for H2 (splitting each layer across both cards):
- At about 25 µs per exchange, 2 exchanges × 40 layers cost about 2 ms per verify window.
- Q6 2x windows take about 45 ms (B0 / E009), so that's about 4% overhead against potentially halving the weight-read time per window.
- Enabling P2P makes the exchange about 2000x *slower* (run 2), so H2 must use host-staged exchanges.

## Measured: CPU and memory (run `hw-20261209-1419`, `bench/hw/cpu_hw.c`, `bench/hw/numa_probe.c`)

| Quantity | Value |
|---|---|
| CPU numbering | even CPUs = socket 0, odd = socket 1; SMT siblings at +12 (`core_of` in cpu_hw.json) |
| DIMMs | 8 x 16 GB DDR3-1333 (DIMM 1-8, 4 per CPU tray), mixed part numbers (`dmidecode -t memory`) |
| Read bandwidth (SSE loads) | 1 core 8.7-8.9 GB/s; 6 cores of one socket 15.3 (s0) / 15.6 (s1); **12 cores, both sockets: 26.0 GB/s**; 24 threads with SMT: 24.5 (SMT adds nothing) |
| Cross-socket bandwidth | buffer first-touched on one socket, read from the other: 14.8-15.8 GB/s, **the same as local** |
| Latency, 1 GiB random chase (includes TLB misses) | from s0: 110-112 ns; from s1: 133-141 ns, **whichever socket touched the buffer** |
| Cold DRAM latency per 2 MiB chunk vs physical address (3000 chunks, 0-127 GiB) | from s0 ~74 ns, from s1 ~123 ns across 0-101 GiB; 101-128 GiB mixed (some chunks ~105 ns from both) |
| SSE per core | PMADDUBSW+PMADDWD int8 dot ~50 GOPS (dependency-bound loop); MULPS+ADDPS 24 GFLOPS (peak 26.6) |

Interpretation (to confirm with a per-cache-line test after M0.5):
- No physical range is local to socket 1, and first touch has no effect, while bandwidth is symmetric. That is consistent with the **firmware interleaving memory across the sockets**, with socket 1 paying more per access (snoop/home path).
- If confirmed, per-socket memory placement (brief section 10) has nothing to exploit. Latency-sensitive host work (the GPU submit thread, CPU expert spill) should prefer **socket 0** cores.
- The whole machine has 26 GB/s of CPU memory bandwidth, about 10x less than one P5000. CPU expert compute (Q8 spill, Ultra) is bandwidth-bound at about 26 GB/s.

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

## RTX 6000 host, CUDA context cost

| Fact | Value | Source |
|---|---|---|
| CUDA 12.9 context on a Quadro RTX 6000 (72 SMs), heap and printf limits 0 | stack limit 0 / 16 / 256 / 512 / 1024 B → 98 / 100 / 116 / 134 / 170 MiB (default 1 KiB = 168 MiB) | EM2 probe (`cudaMemGetInfo` after one kernel) |
| Context create / destroy | first in a process 0.36 s, then 0.20 s; `cudaDeviceReset` 0.08 s | EM5 probe |

