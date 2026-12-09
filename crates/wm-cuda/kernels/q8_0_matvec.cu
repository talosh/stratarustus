// Q8_0 matvec for a verify window of T = 1..4 tokens (ROADMAP H4): each weight block is read once and used for
// every token. One warp per output row; lane l takes blocks l, l+32, ...; f32 activations, f32 accumulation.
// This is the baseline the DP4A (int8 activation) variant is measured against.
#include <cuda_fp16.h>
#include <cstdint>

namespace {
constexpr int QK = 32, BB = 34, WARPS = 4;

template <int T>
__global__ void q8_0_matvec_f32_k(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                                  int rows, int k) {
    const int row = blockIdx.x * WARPS + threadIdx.y;
    if (row >= rows) return;
    const int lane = threadIdx.x, nb = k / QK;
    const uint8_t* wr = w + (size_t) row * nb * BB;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = wr + (size_t) b * BB;
        const float d = __half2float(__ushort_as_half(*(const uint16_t*) blk));   // 2-byte aligned
        int q[QK];
#pragma unroll
        for (int i = 0; i < QK / 2; ++i) {   // 16 x u16 loads (blocks are only 2-byte aligned)
            const uint16_t v = *(const uint16_t*) (blk + 2 + 2 * i);
            q[2 * i] = (int8_t) (v & 0xff);
            q[2 * i + 1] = (int8_t) (v >> 8);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* xv = (const float4*) (x + (size_t) t * k + (size_t) b * QK);
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < QK / 4; ++i) {
                const float4 a = __ldg(xv + i);
                s += q[4 * i] * a.x + q[4 * i + 1] * a.y + q[4 * i + 2] * a.z + q[4 * i + 3] * a.w;
            }
            acc[t] += d * s;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) y[(size_t) t * rows + row] = v;
    }
}
}  // namespace

extern "C" int wm_q8_0_matvec_f32(const void* w, const float* x, float* y, int rows, int k, int t, void* stream) {
    if (k % QK != 0 || t < 1 || t > 4) return 1;
    const dim3 blk(32, WARPS), grid((rows + WARPS - 1) / WARPS);
    cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* wb = (const uint8_t*) w;
    switch (t) {
        case 1: q8_0_matvec_f32_k<1><<<grid, blk, 0, s>>>(wb, x, y, rows, k); break;
        case 2: q8_0_matvec_f32_k<2><<<grid, blk, 0, s>>>(wb, x, y, rows, k); break;
        case 3: q8_0_matvec_f32_k<3><<<grid, blk, 0, s>>>(wb, x, y, rows, k); break;
        case 4: q8_0_matvec_f32_k<4><<<grid, blk, 0, s>>>(wb, x, y, rows, k); break;
    }
    return (int) cudaGetLastError();
}
