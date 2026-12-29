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
| P5000 clocks | since 2026-12-28 persistence mode and application clocks 4513 / 1733 MHz (default 1607), set at boot by `gpu-clocks-max.service` for P5000s only; locked clocks are not supported. A card drops to 139 / 405 MHz about 15 s after its last work, also with a CUDA context open; waking it costs 4 ms once. No higher memory clock: the driver's allowed offsets are 0 to 0 | `nvidia-smi -ac`, `-lgc`; UR5K-55 bench; NVML `GetMemClkMinMaxVfOffset` (575) |
| P5000 counters | nvprof metrics and PC samples need driver 575.64.05 with CUDA 12.9 (580: error 4212:27); loaded into memory only, `/dev/nvidia*` users stopped first (UR5K-62). nsys timelines work with both, but launching a graph of 595 kernels takes 1.8 ms under them, 0.06 without | UR5K-62, 69 |
| GPU PCI | GPU0 05:00.0, GPU1 06:00.0; `topo -m`: GPU0–GPU1 **PHB** (same host bridge); NUMA affinity none (`numa_node` = -1) | `nvidia-smi topo -m`, sysfs |
| PCIe link | max Gen2 x16; at idle **Gen1** x16 (power saving). Under load: *unmeasured* | `nvidia-smi --query-gpu=pcie.*` |
| Driver / CUDA | 580.178.04; nvcc 12.9.86 at `/usr/local/cuda-12.9` | `nvidia-smi`, `nvcc --version` |
| Toolchain | rustc/cargo 1.99.0, cmake 3.28.3; `perf`, `nsys` present; **`ncu` absent** | `--version` |
| Storage | system SSD 457 GB (137 GB free); cache SSD 477 GB (54 GB free); network array 11 TB | `df -h` |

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

## Measured: P5000 operand delivery (Q6R-1, `bench/kern/hwpeak2.cu`)

Clocks and power were not changed. The SM clock was measured at 1733 MHz under load. Rates are warp instructions per
SM per clock (×32 for lanes), at 8 blocks × 256 threads per SM with 8 independent loads per iteration.

**Shared loads.** The bank conflict cost is per 128-byte wavefront. LDS.128 needs at least 4 wavefronts unless every lane
reads the same address.

| Pattern | LDS.32 | LDS.64 | LDS.128 |
|---|---|---|---|
| Consecutive (conflict-free) | 0.90 | 0.47 | 0.207 (4.8 clk) |
| Broadcast (1 address) | 0.90 | 0.745 | 0.42 |
| 4 or 8 distinct consecutive vectors | | 0.47 | 0.207 |
| 16 distinct consecutive vectors | | | 0.232 |
| Stride 2 / 4 / 8 / 32 words | 0.495 / 0.249 / 0.125 / 0.031 | stride 4: 0.248 | stride 8: 0.084 |
| Expert kernel, production `{0, 4, 32, 36}` words | | | **0.091 (11 clk, 2-way conflict)** |
| Expert kernel, transposed `{0, 4, 8, 12}` | | | 0.208 |
| Dense mmq activation rows (20-word pitch) | | | 0.232 |

**Other pipes.** SHFL 0.93. LDG.32 L1 hit 0.44. LDG.128 0.084, from L1 or L2.

**Dependent latency (SM cycles):**
- LDS.32 31.9, LDS.128 34.6, SHFL 30.6;
- IDP4A 6.9, FFMA 6.7, I2F + F2I + IADD 29.2;
- `__ldg` L1 hit 119, plain L2 hit 236, L2 with tex miss 421, DRAM 423.

**DP4A issue.** Lanes per clock per SM; the peak is 128.

| Warps/SM | 1 chain | 2 | 4 | 8 |
|---|---|---|---|---|
| 4 | 17 | 35 | 70 | 101 |
| 16 | 68 | 101 | 118 | 120 |
| 64 | 100 | 118 | 123 | 124 |

**Mixed streams.** Each row is one load feeding N DP4A, at 64 warps/SM; values are % of DP4A peak.

| Load | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| LDS.128 | 22.5 | 44.5 | 78.6 | 87.9 |
| LDS.32 | 47 | 64 | 80 | 88 |
| SHFL | 32 | 51 | 67 | 80 |
| LDG.128 (L1) | 12 | 24.5 | 49 | 81 |

LDS.128 ×1 : 16 DP4A falls to 53% at 8 warps/SM, 68% at 16, and 75% at 32.

**Consequences:**
- A conflict-free LDS.128 that feeds 8 DP4A caps a kernel at about 44% of DP4A peak. This is the dense mmq inner loop, and the expert kernel per plane.
- A 2-way conflict halves that.
- SHFL delivers no more operand bytes per clock than LDS.32, so warp register caches do not beat shared memory here.
- Broadcast LDS.128 is twice as fast as distinct LDS.128.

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

## NVLink between the two Quadro RTX 6000 (2026-12-21; `bench/kern/nvlink_bench.cu`, T048)

| What | Measured |
|---|---|
| Links | 2 of 2 up at 25.781 GB/s each, `nvidia-smi topo -m`: NV2; replay / recovery / CRC errors 0 after the tests |
| Peer access, both directions | `cudaDeviceCanAccessPeer` 1, native atomics 1 |
| Integrity | 10 GiB of random words written to the peer (kernel stores and DMA copies): 0 wrong |
| DMA copy peer to peer / device to host / host to device | 47.1 / 6.7 / 6.0 GB/s (the cards sit on PCIe 2.0 x16) |
| Kernel write to / read from the peer | 45.8 / 45.8 GB/s |
| Exchange in a CUDA graph, mapped host → peer | 2,048 floats 9.1 → 5.7 µs; 8,192: 16.3 → 5.9; 524,288: 675 → 54 µs |

The P5000 finding above (never enable peer access) stands for the P5000s: the engine enables it only after Pascal, and only
where native atomics are reported.

## RTX 6000 host, memory layout (2026-12-25; NM3, `bench/hw/line_home.c`, `bench/hw/home_bw.cpp`)

| Fact | Value |
|---|---|
| DIMMs | 6 x 16 GB DDR3-1333: slots 1, 2 (CPU A), 5, 6, 7, 8 (CPU B); 3 and 4 empty (`dmidecode -t memory`) |
| Socket interleave | per 64-byte line: owner = list[address bits {8,7,6} xor {18,17,16}]; list 01010101 in ~10 % of the 2 MiB pages sampled, 01110111 in the others |
| Read, 12 threads, contiguous slices | 16 GB/s in the even pages, 25-26 GB/s in the 3-of-4 pages |
| Read, one socket, only its own lines | socket 0 11 GB/s, socket 1 15-17 GB/s |
| CPU reads + copies to both cards | 22-24 GB/s in total (NM2) |
- **By physical region** (2026-12-26, `bench/nemochonk/{rule,bygb,split}.cpp`): between 4 and 68 GB socket 0 serves one line in four and socket 1 three (17.5 GB/s for lines from random 4 KB pages); in 0-2 GB and 68-98 GB half and half, but only 13.6 GB/s, because socket 1 then answers from a single module (7.5 GB/s; socket 0 about 9). 38 % of the experts' file lay in the slower region. All threads sweeping one range together read 23.0 GB/s, each its own stretch 18.7.
- So the same CPU kernel differs by up to 30 % between two processes, by where their memory landed: compare variants inside one process, or many interleaved runs.
- **The clock tells the regions apart** (2026-12-27, `bench/nemochonk/unit.cpp`, 12 threads together reading a unit of memory): 128 KB in 6.8-7.4 us between 4 and 68 GB, 8.2-8.8 elsewhere, 0.1 % taken for the other kind; 2 MB 88-94 against 116-130 us. At 64 KB 6 % are wrong.
- **What moves pages out of the fast region:** swap (they come back anywhere) and compaction: a program that asks for huge pages (`madvise`) makes the kernel move others to the upper end of memory. Page-locked pages stay.
