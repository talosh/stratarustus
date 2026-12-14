//! CPU kernels. Every SIMD kernel has a scalar reference here; the scalar versions are also the L0 oracle for GPU kernels.
pub mod dequant;
pub mod hc;
pub mod q45_k;
pub mod q6_k;
pub mod q8_0;
