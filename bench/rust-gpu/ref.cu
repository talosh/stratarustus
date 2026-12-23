// The engine's two kernels as nvcc builds them, in a named namespace so that they can be instantiated: the reference of T101.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include "../../crates/wm-cuda/kernels/cc.cuh"
namespace ref {
__device__ __forceinline__ float silu(float v) { return v / (1.f + __expf(-v)); }
__device__ __forceinline__ float i2f(int v) { return __int_as_float(0x4B400000 + v) - 12582912.f; }
constexpr int QKK = 256, GB8 = 1680, Q6R_S = 128;  // prefill.cu's, for the rest of tc.cuh
__device__ __forceinline__ const uint8_t* q6s_blk(const uint8_t* base, size_t gi) { return base + (gi >> 3) * GB8 + (gi & 7) * 208; }
#include "../../crates/wm-cuda/kernels/fgemm.cuh"
#include "../../crates/wm-cuda/kernels/tc.cuh"
template __global__ void fgemm_k<float, 32, 32, false, false>(const float* __restrict__, const float* __restrict__, int, float* __restrict__, int, int, int, int);
template __global__ void mmq_tc_k<false>(const uint8_t* __restrict__, const uint8_t* __restrict__, const int8_t* __restrict__, const float* __restrict__, float* __restrict__, int, int, int);
}
