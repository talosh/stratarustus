# Rust compilers for our RTX cards (T101, 2026-12-23)

Question: which Rust compilers can build GPU kernels for the Quadro RTX 6000 and RTX 5000, and are they as good as nvcc?
Both cards are compute capability 7.5 (`sm_75`, NVIDIA's list), like the RTX 4000 used as the second test card. Pascal was left out on purpose.

**Answer.** Three compilers build our kernels for `sm_75` with output bitwise equal to nvcc's: rustc nightly, NVIDIA's cuda-oxide and Rust-CUDA. On launches
that fill the card they are as fast as nvcc (within 2.5%). None is a way to more speed: `ptxas` makes the final machine code for all of them.
**Keep the existing kernels in CUDA C++.** For a new kernel that only has to run on RTX cards, use rustc nightly.

| Compiler | On `sm_75` | Needs | Verdict |
|---|---|---|---|
| **rustc nightly**, target `nvptx64-nvidia-cuda` (1.103.0, 2026-12-22) | our 2 kernels bitwise | a nightly toolchain, `ptxas` 12.9. Oldest card `sm_70` | **First choice** |
| **cuda-oxide** (NVIDIA/cuda-rust 42786cc, 0.5.0) | our 2 kernels bitwise, 5 of its examples pass | CUDA 13 toolkit, driver 580. NVIDIA documents Ampere and newer; the code accepts `sm_75` | Nicest to write (`#[unroll]`, typed shared memory), experimental |
| **Rust-CUDA** (3a82c35, 2026-08) | our 2 kernels bitwise | nightly of 2026-04-02, LLVM 7.1 | Slower on small launches. The only one of the three with P5000 targets (not tried) |
| **CubeCL** (7f27ca4, 0.12-pre) | its `gelu` example runs | nothing special | Its own kernel language, turned into CUDA C++: no gain for us |
| **rustc `core::offload`** (same nightly) | the guide's example runs, in 3 build passes | component `offload` | Its guide: "not ready for usage" |
| **cutile-rs** (NVIDIA) | no | `sm_80` or newer | Out |
| **VectorWare's compiler** | - | no public release found | Out |

## Speed against nvcc

nvcc's time / the compiler's time (above 1 = faster than C++), RTX 6000 / RTX 4000. Both kernels are the engine's: `fgemm_k<float, 32, 32>` and the INT8
tensor-core GEMM `mmq_tc_k<false>`, K = 2048. Standard errors up to 0.011; nvcc against itself 0.996–1.004. Raw: `bench/runs/t6k-rust/`.

| Kernel, rows x tokens | blocks | rustc | rustc, reordered | cuda-oxide | Rust-CUDA |
|---|---|---|---|---|---|
| float, 128 x 256 | 32 | 1.001 / 1.011 | - | 1.009 / 1.011 | 0.884 / 0.913 |
| float, 256 x 512 | 128 | 1.016 / 1.013 | - | 1.003 / 1.003 | 0.976 / 0.989 |
| float, 256 x 2048 | 512 | 1.024 / 1.007 | - | 1.006 / 1.000 | 0.999 / 0.999 |
| INT8, 256 x 256 | 8 | 0.952 / 0.952 | 0.975 / 0.978 | 0.937 / 0.927 | 0.838 / 0.838 |
| INT8, 256 x 2048 | 64 | 0.978 / 1.000 | 0.994 / 1.008 | 0.951 / 1.003 | 0.895 / 0.989 |
| INT8, 2048 x 2048 | 512 | 0.997 / 0.999 | 1.004 / 1.004 | 1.004 / 0.991 | 0.984 / 0.984 |

The losses are in launches with no more than about one block per SM, where the time is one block's own latency. Starting 4 token tiles together
("reordered") wins half of it back in Rust and does nothing in C++ (as T021 found). The cause is not settled: `ptxas` leaves 9 instructions between dependent
MMAs in nvcc's version and 3–6 in the others, but the reordered kernel gains without a change there (`order-screen.txt`).

## Writing kernels with rustc

- Fused multiply-adds must be written out (`mul_add`), in the order nvcc contracts them, or the output differs from the C++ kernel.
- There is no unroll attribute: loops over shared memory are unrolled by a macro, otherwise the accumulators land in local memory.
- Shared memory is one block, sized at launch (`gpu_launch_sized_workgroup_mem`). `mma.sync` and vector `__ldg` are `asm!`.
- `-C strip=debuginfo`, or `ptxas -O3` refuses the file. `-Cunsafe-allow-abi-mismatch=target-cpu`, or the prebuilt `core` does not link.

## Why not port the engine

No speed to win, and every ported kernel would need a second source for the P5000: rustc starts at `sm_70`, the CUDA 13 toolkit at `sm_75`.

## Reproduce

`bench/rust-gpu/run.sh` (its header lists the variables). Toolchain: `rustup toolchain install nightly --profile minimal -c rust-src -c llvm-tools -c
llvm-bitcode-linker -t nvptx64-nvidia-cuda`. cuda-oxide: build `cargo-oxide` in a checkout of the pinned commit, `CUDA13` = a CUDA 13 toolkit (it can sit in
a private folder). Rust-CUDA: `LLVM_CONFIG` = an LLVM 7.1 with the NVPTX target.

Sources: [compute capability list](https://developer.nvidia.com/cuda/gpus), [rustc's NVPTX baseline](https://blog.rust-lang.org/2026/05/01/nvptx-baseline-update/),
[rustc target page](https://doc.rust-lang.org/nightly/rustc/platform-support/nvptx64-nvidia-cuda.html), [cuda-rust](https://github.com/NVIDIA/cuda-rust),
[cuda-oxide installation](https://nvidia.github.io/cuda-rust/cuda-oxide/getting-started/installation.html), [Rust-CUDA](https://github.com/Rust-GPU/Rust-CUDA),
[CubeCL](https://github.com/tracel-ai/cubecl), [offload guide](https://rustc-dev-guide.rust-lang.org/offload/usage.html).
