// Block dots of the K-quants for the mixed-type expert kernels (moe_qk.cu): one warp per row, f32 activations, GGUF
// bytes as they are. A format F has F::BB (bytes per block of 256 weights), F::ALIGN (the base address) and
// F::dot(blk, x, lane): this lane's part of blk . x; the sum over the warp is the block's dot.
// References: wm-cpu dequant.rs (Q6_K) and q45_k.rs (Q4_K / Q5_K, with the layout).
// silu, warp_sum and q6k_block_dot are copies of moe_q6k.cu's, held to them bit for bit by tests/moe_qk.rs. They are not
// shared: moving them here changed the sm_61 code of moe_gate_up_route_p_k, a production kernel on the P5000s (P005).
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

namespace {
constexpr int QK = 256;

__device__ __forceinline__ float silu(float v) { return v / (1.f + __expf(-v)); }

// partial dot of one Q6_K block with x[0..256) for this lane (sum over the warp gives the block's dot)
__device__ __forceinline__ float q6k_block_dot(const uint8_t* __restrict__ blk, const float* x, int lane) {
    const int n = lane >> 4, p = 2 * (lane & 15);
    const uint16_t qlA = __ldg((const uint16_t*) (blk + 64 * n + p));        // quads 0 (low) and 2 (high)
    const uint16_t qlB = __ldg((const uint16_t*) (blk + 64 * n + 32 + p));   // quads 1 (low) and 3 (high)
    const uint16_t qh = __ldg((const uint16_t*) (blk + 128 + 32 * n + p));
    const int8_t* sc = (const int8_t*) (blk + 192 + 8 * n + (p >> 4));
    const float d = __half2float(__ushort_as_half(__ldg((const uint16_t*) (blk + 208))));
    float s = 0.f;
#pragma unroll
    for (int quad = 0; quad < 4; ++quad) {
        const uint16_t ql = (quad & 1) ? qlB : qlA;
        float part = 0.f;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int lb = (ql >> (8 * b)) & 0xff, hb = (qh >> (8 * b)) & 0xff;
            const int lo = quad >= 2 ? (lb >> 4) : (lb & 0xf);
            const int hi = (hb >> (2 * quad)) & 3;
            part += (float) ((lo | (hi << 4)) - 32) * x[128 * n + 32 * quad + p + b];
        }
        s += (float) __ldg(sc + 2 * quad) * part;
    }
    return d * s;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// four codes 0..255, one per byte of q, times x (exact int -> float through 2^23 + code, as E072)
__device__ __forceinline__ float dot4_u8(uint32_t q, const float4 x) {
    const float b = 8388608.f;
    float s = (__int_as_float((int) __byte_perm(q, 0x4B000000u, 0x7640)) - b) * x.x;
    s += (__int_as_float((int) __byte_perm(q, 0x4B000000u, 0x7641)) - b) * x.y;
    s += (__int_as_float((int) __byte_perm(q, 0x4B000000u, 0x7642)) - b) * x.z;
    s += (__int_as_float((int) __byte_perm(q, 0x4B000000u, 0x7643)) - b) * x.w;
    return s;
}

// Q4_K / Q5_K: lane l owns one 32-bit word of qs: pair j = l / 8 of sub-blocks (2 j, 2 j + 1), weights p .. p + 3 of both
// (p = 4 (l % 8)): low nibbles for 2 j, high nibbles for 2 j + 1. Blocks are multiples of 16 bytes and the header (d,
// dmin, scales) is the first 16, read in one load. x must be 16-byte aligned.
template <bool FIVE>
__device__ __forceinline__ float q45k_block_dot(const uint8_t* __restrict__ blk, const float* x, int lane) {
    const int j = lane >> 3, p = 4 * (lane & 7);
    const uint4 h = __ldg((const uint4*) blk);   // x: d | dmin << 16, y z w: the 12 scale bytes
    const uint32_t qs = __ldg((const uint32_t*) (blk + (FIVE ? 48 : 16) + 32 * j + p));
    uint32_t lo = qs & 0x0F0F0F0Fu, hi = (qs >> 4) & 0x0F0F0F0Fu;
    if (FIVE) {
        const uint32_t qh = __ldg((const uint32_t*) (blk + 16 + p)) >> (2 * j);
        lo |= (qh & 0x01010101u) << 4;
        hi |= ((qh >> 1) & 0x01010101u) << 4;
    }
    // 6-bit scales and mins of sub-blocks 0..3 (j < 2) or 4..7, one per byte
    const uint32_t sw = j < 2 ? h.y & 0x3F3F3F3Fu : (h.w & 0x0F0F0F0Fu) | ((h.y >> 2) & 0x30303030u);
    const uint32_t mw = j < 2 ? h.z & 0x3F3F3F3Fu : ((h.w >> 4) & 0x0F0F0F0Fu) | ((h.z >> 2) & 0x30303030u);
    const int sh = 16 * (j & 1);
    const float4 xl = *(const float4*) (x + 64 * j + p), xh = *(const float4*) (x + 64 * j + 32 + p);
    const float sq = (float) ((sw >> sh) & 0xFFu) * dot4_u8(lo, xl) + (float) ((sw >> (sh + 8)) & 0xFFu) * dot4_u8(hi, xh);
    const float sm = (float) ((mw >> sh) & 0xFFu) * (xl.x + xl.y + xl.z + xl.w) + (float) ((mw >> (sh + 8)) & 0xFFu) * (xh.x + xh.y + xh.z + xh.w);
    return __half2float(__ushort_as_half((uint16_t) (h.x & 0xFFFFu))) * sq - __half2float(__ushort_as_half((uint16_t) (h.x >> 16))) * sm;
}

// ggml type ids
struct Q4K {
    static constexpr int ID = 12, BB = 144, ALIGN = 16;
    __device__ __forceinline__ static float dot(const uint8_t* b, const float* x, int lane) { return q45k_block_dot<false>(b, x, lane); }
};
struct Q5K {
    static constexpr int ID = 13, BB = 176, ALIGN = 16;
    __device__ __forceinline__ static float dot(const uint8_t* b, const float* x, int lane) { return q45k_block_dot<true>(b, x, lane); }
};
struct Q6K {
    static constexpr int ID = 14, BB = 210, ALIGN = 2;
    __device__ __forceinline__ static float dot(const uint8_t* b, const float* x, int lane) { return q6k_block_dot(b, x, lane); }
};
}  // namespace
