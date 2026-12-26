// What the products with 8-bit matrices multiply (`mul8_k` in nemo_chunk.cu; NM50, NM66): 32 columns at a time as f16 under one exponent, in the order the tensor cores take them.
// The kernel that makes a product's inputs writes them so itself. For t rows of k values, at p (16-byte aligned):
//   words:   [panel of 8 rows][group of 32 columns][row of the panel][q][j]: columns 8 j + 2 q and 8 j + 2 q + 1 of the group
//   floats behind them, for t rounded up to 8 rows: [panel][group][4][4]: of rows 2 i and 2 i + 1 1 / scale, then what their sums start at: codes carry 1152 more than the weight
// Places of rows that do not exist hold anything.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>
__device__ __forceinline__ float pow2(int e) { return e < -126 ? 0.f : __uint_as_float((uint32_t) (min(e, 127) + 127) << 23); }
__host__ __device__ __forceinline__ float* in8_sums(uint32_t* p, int k, int t) { return (float*) (p + (size_t) ((t + 7) / 8 * 8) * (k / 2)); }
// Row r's group g from 32 / N neighbouring lanes (all of the warp must be here), each with N columns in a row
template <int N>
__device__ __forceinline__ void in8_put(uint32_t* p, float* sums, int k, int r, int g, const float* v) {
    constexpr int PER = 32 / N;
    const int c0 = (threadIdx.x & (PER - 1)) * N;
    const size_t at = (size_t) (r / 8) * (k / 32) + g;
    uint32_t m = 0;
#pragma unroll
    for (int i = 0; i < N; ++i) m = max(m, __float_as_uint(v[i]) & 0x7fffffffu);
#pragma unroll
    for (int o = PER / 2; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
    const uint32_t up = min(268u - (m >> 23), 254u);   // the largest to 2^14 .. 2^15
    const float d = __uint_as_float(up << 23);
    uint16_t* to = (uint16_t*) (p + (at * 8 + r % 8) * 16);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int c = c0 + i;
        const __half h = __float2half_rn(v[i] * d);
        to[(c % 8 / 2 * 4 + c / 8) * 2 + c % 2] = __half_as_ushort(h);
        s += __half2float(h);
    }
#pragma unroll
    for (int o = PER / 2; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (c0 == 0) {
        float* f = sums + (at * 4 + r % 8 / 2) * 4 + r % 2;
        f[0] = pow2(127 - (int) up), f[2] = -1152.f * s;
    }
}
