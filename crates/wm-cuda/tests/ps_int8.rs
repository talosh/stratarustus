//! PS-1..5 L0 in the int8 default: opt-in prompt kernels = the kernels they replace, bit for bit.
//! Needs WM_GPU_TESTS=1 (WM_GPU selects the card). The mode is read once per process: one test binary per mode.
mod common;

#[test]
fn ps_kernels_bitwise_int8() {
    common::ps::run(None, false);
}
