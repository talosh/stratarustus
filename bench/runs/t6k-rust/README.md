# t6k-rust: two engine kernels built by nvcc and by three Rust compilers (T101), 2026-12-23

`bench/rust-gpu/run.sh fgemm|mmq <card>`, 16 rounds of about 15 ms per variant, each variant between two runs of nvcc's kernel; xN = nvcc's time / its time, ± one
standard error. Random inputs, K = 2048; every output value compared bit for bit. `fgemm`: `fgemm_k<float, 32, 32>`, `mmq`: `mmq_tc_k<false>`, both from
`crates/wm-cuda/kernels` at fc70fd9.

- Cards: Quadro RTX 6000 (72 SMs, 260 W; one kernel per card, both at once) and Quadro RTX 4000 (36 SMs, 125 W), otherwise idle. Driver 580.178.04, default clocks.
- nvcc and `ptxas` 12.9.86, `-O3 -arch=sm_75`, for every variant. rustc 1.103.0-nightly (7e1da703d 2026-12-22); cuda-rust 42786cc with rustc 1.99.1 and the
  CUDA 13.0 toolkit; Rust-CUDA 3a82c35 with nightly-2026-04-02, LLVM 7.1.0 and libNVVM of CUDA 12.9. Flags in `run.sh`.
- `order-screen.txt`: distance between dependent tensor-core steps, and the reordered source in C++ (a scratch variant, not kept) and Rust, RTX 4000.
