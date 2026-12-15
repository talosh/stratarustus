//! PP-3 L0: `WM_ACT=x2f` (two int8 activation planes, plane 2 at the fixed scale d1 / 256) against f64 references.
//! Needs WM_GPU_TESTS=1. The mode is read once per process, so this file is its own test binary with one test.
//! Checks: plane 1 is bit-identical to the int8 quantiser; every x2f kernel (T = 1 matvec, T-row matvec, T-row SwiGLU,
//! chunk GEMM, chunk SwiGLU, chunk and window GatedResidual) is within the two-plane bound of the f64 product of the
//! dequantised weights and the unrounded activations, and at least 30x closer than the int8 path; adversarial blocks
//! (zeros, a lone outlier, constant blocks, half-step residuals, extreme magnitudes) stay finite and accurate.
mod common;

#[test]
fn x2f_kernels_match_reference() {
    common::x2::run("x2f");
}
