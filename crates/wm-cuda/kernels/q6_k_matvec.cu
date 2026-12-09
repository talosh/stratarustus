// Q6_K matvec, f32 activations, T = 1..4 tokens: the M3 v0 kernel for routed experts (correct first; M5 makes it
// fast). One warp per output row; per 256-weight block, lane l decodes weights l, l+32, ..., l+224 straight from
// ggml's layout (wm-cpu::dequant is the reference):
//   i = 128 n + 32 quad + l:  low/high nibble of ql[64 n + l + 32 (quad & 1)] (high for quad >= 2),
//   2 bits (qh[32 n + l] >> 2 quad) & 3 on top, minus 32; scale sc[8 n + l / 16 + 2 quad] (i8); times d (f16).
#include <cuda_fp16.h>
#include <cstdint>

namespace {
constexpr int QK = 256, BB = 210, WARPS = 4;

template <int T>
__global__ void q6_k_matvec_f32_k(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                                  int rows, int k) {
    const int row = blockIdx.x * WARPS + threadIdx.y;
    if (row >= rows) return;
    const int lane = threadIdx.x, nb = k / QK;
    const uint8_t* wr = w + (size_t) row * nb * BB;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (size_t) b * BB;
        const uint8_t *ql = blk, *qh = blk + 128;
        const int8_t* sc = (const int8_t*) (blk + 192);
        const float d = __half2float(__ushort_as_half(*(const uint16_t*) (blk + 208)));
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int i = lane + 32 * m, n = i >> 7, quad = (i >> 5) & 3, l = i & 31;
            const uint8_t qlb = __ldg(ql + 64 * n + l + 32 * (quad & 1));
            const int lo = quad >= 2 ? (qlb >> 4) : (qlb & 0xf);
            const int hi = (__ldg(qh + 32 * n + l) >> (2 * quad)) & 3;
            const float wv = d * (float) __ldg(sc + 8 * n + l / 16 + 2 * quad) * (float) ((lo | (hi << 4)) - 32);
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] += wv * __ldg(x + (size_t) t * k + (size_t) b * QK + i);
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

// y [t][rows] = W [rows][k] (Q6_K, k % 256 == 0) . x [t][k]; device pointers.
extern "C" int wm_q6_k_matvec_f32(const void* w, const float* x, float* y, int rows, int k, int t, void* stream) {
    const dim3 block(32, WARPS), grid((rows + WARPS - 1) / WARPS);
    cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* wb = (const uint8_t*) w;
    switch (t) {
        case 1: q6_k_matvec_f32_k<1><<<grid, block, 0, s>>>(wb, x, y, rows, k); break;
        case 2: q6_k_matvec_f32_k<2><<<grid, block, 0, s>>>(wb, x, y, rows, k); break;
        case 3: q6_k_matvec_f32_k<3><<<grid, block, 0, s>>>(wb, x, y, rows, k); break;
        case 4: q6_k_matvec_f32_k<4><<<grid, block, 0, s>>>(wb, x, y, rows, k); break;
        default: return 1;
    }
    return (int) cudaGetLastError();
}
