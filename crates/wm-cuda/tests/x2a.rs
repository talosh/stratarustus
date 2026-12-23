//! PP-7 L0: `WM_ACT=x2` (adaptive plane-2 scale, E091) against f64 references, the same checks as x2f.rs, which here
//! cover the fused one-pass chunk GEMM / SwiGLU (mmq_x2f_k MODE 2) and the adaptive chunk GatedResidual.
//! Needs WM_GPU_TESTS=1; its own test binary (the mode is read once per process).
mod common;

#[test]
fn x2a_kernels_match_reference() {
    common::x2::run("x2");
}
