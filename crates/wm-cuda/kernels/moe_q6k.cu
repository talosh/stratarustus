// Routed MoE for one token, all on the device (no host sync): route -> gate/up (+SwiGLU) -> down (+weighted sum).
// Experts are the GGUF's Q6_K tensors, resident: gate/up [n_exp][ff][D], down [n_exp][D][ff]. f32 activations.
//   moe_route   : softmax(logits) -> top-k (ties to the lower index) -> renormalised weights   (wm-ref::route)
//   moe_gate_up : a[j][r] = silu(gate_e[r] . x) * (up_e[r] . x), e = ids[j]                 (warp per (j, r))
//   moe_down    : y[d] = sum_j w[j] * (down_e[d] . a[j])                                     (warp per d)
// Q6_K dot: per 256-block, lane l takes half n = l / 16 and the pair p = 2 (l % 16) of every quad: weights
// 128 n + 32 quad + p + {0, 1}, read with 16-bit loads (blocks are 210 bytes, 2-byte aligned).
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>

#include "cc.cuh"

namespace {
constexpr int QK = 256, BB = 210;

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

// one CTA of 256 threads, n_exp <= 256
__global__ void moe_route_k(const float* __restrict__ logits, int n_exp, int k, int* __restrict__ ids, float* __restrict__ w) {
    __shared__ float p[256], rv[8];
    __shared__ int ri[8];
    __shared__ float tot;
    const int t = threadIdx.x, lane = t & 31, wp = t >> 5;
    float v = t < n_exp ? logits[t] : -INFINITY;
    // max
    float m = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) rv[wp] = m;
    __syncthreads();
    m = rv[0];
    for (int i = 1; i < 8; ++i) m = fmaxf(m, rv[i]);
    __syncthreads();
    p[t] = t < n_exp ? __expf(v - m) : 0.f;   // softmax numerators; the common denominator cancels in the renorm
    __syncthreads();
    float sel = 0.f;
    for (int j = 0; j < k; ++j) {
        // argmax of p over the block, ties to the lower index
        float bv = p[t];
        int bi = t;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if (lane == 0) rv[wp] = bv, ri[wp] = bi;
        __syncthreads();
        if (t == 0) {
            float b = rv[0];
            int i0 = ri[0];
            for (int i = 1; i < 8; ++i)
                if (rv[i] > b || (rv[i] == b && ri[i] < i0)) b = rv[i], i0 = ri[i];
            ids[j] = i0;
            w[j] = b;
            p[i0] = -1.f;
            sel += b;
        }
        __syncthreads();
    }
    if (t == 0) tot = sel;
    __syncthreads();
    if (t < k) w[t] /= tot;
}

// grid (ff / 8, k), 256 threads: warp = row r of slot j. NB = dim / 256 blocks, unrolled so all loads issue up front.
template <int NB>
__global__ void __launch_bounds__(256) moe_gate_up_k(const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up, const int* __restrict__ ids,
                              const float* __restrict__ x, float* __restrict__ a, int ff) {
    __shared__ float xs[NB * QK];
    for (int i = threadIdx.x; i < NB * QK; i += 256) xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5), j = blockIdx.y;
    if (r >= ff) return;
    const size_t rowb = (size_t) NB * BB, e = (size_t) ids[j];
    const uint8_t* g = gate + (e * ff + r) * rowb;
    const uint8_t* u = up + (e * ff + r) * rowb;
    float sg = 0.f, su = 0.f;
#pragma unroll 2
    for (int b = 0; b < NB; ++b) {
        sg += q6k_block_dot(g + b * BB, xs + b * QK, lane);
        su += q6k_block_dot(u + b * BB, xs + b * QK, lane);
    }
    sg = warp_sum(sg);
    su = warp_sum(su);
    if (lane == 0) a[(size_t) j * ff + r] = silu(sg) * su;
}

// grid (dim / 8), 256 threads: warp = output row d, over all K slots (unrolled: K * NB independent block dots)
template <int NB, int K>
__global__ void __launch_bounds__(256) moe_down_k(const uint8_t* __restrict__ down, const int* __restrict__ ids, const float* __restrict__ w,
                           const float* __restrict__ a, float* __restrict__ y, int dim) {
    constexpr int ff = NB * QK;
    __shared__ float as[K * ff];
    for (int i = threadIdx.x; i < K * ff; i += 256) as[i] = a[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, d = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (d >= dim) return;
    const size_t rowb = (size_t) NB * BB;
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < K; ++j) {
        const uint8_t* row = down + ((size_t) __ldg(ids + j) * dim + d) * rowb;
        float s = 0.f;
#pragma unroll
        for (int b = 0; b < NB; ++b) s += q6k_block_dot(row + b * BB, as + j * ff + b * QK, lane);
        acc += __ldg(w + j) * s;   // lanes hold partial sums: the weighted sum distributes over the warp sum
    }
    acc = warp_sum(acc);
    if (lane == 0) y[d] = acc;
}

// ---- padded variant (E041): blocks repacked to 212 bytes (210 + 2 pad) so every block is 4-byte aligned.
// A half-warp owns a block: lane m = lane & 15 takes half n = m >> 3 and positions p = 4 (m & 7) .. p + 3 of every
// quad (16 weights), with 32-bit loads of ql / qh and a float4 of x from shared memory.
// V7: split Q6_K layout, groups of 8 blocks: 8 x 208-byte bodies (ql, qh, scales), then the 8 fp16 d (1680 bytes per
// group = 210 per block, no padding; bodies 16-byte aligned). gi = the block's index in the whole tensor.
constexpr int GB8 = 1680;
__device__ __forceinline__ const uint8_t* q6s_blk(const uint8_t* base, size_t gi) { return base + (gi >> 3) * GB8 + (gi & 7) * 208; }
__device__ __forceinline__ float q6s_d(const uint8_t* base, size_t gi) {
    return __half2float(__ushort_as_half(__ldg((const uint16_t*) (base + (gi >> 3) * GB8 + 1664) + (gi & 7))));
}

__device__ __forceinline__ float q6k_block_dot16(const uint8_t* __restrict__ blk, const float d, const float* xs, int m) {
    const int n = m >> 3, p = 4 * (m & 7);
    const uint32_t qlA = __ldg((const uint32_t*) (blk + 64 * n + p));
    const uint32_t qlB = __ldg((const uint32_t*) (blk + 64 * n + 32 + p));
    const uint32_t qh = __ldg((const uint32_t*) (blk + 128 + 32 * n + p));
    const uint32_t sc0 = __ldg((const uint32_t*) (blk + 192 + 8 * n)), sc1 = __ldg((const uint32_t*) (blk + 196 + 8 * n));
    const int hi16 = p >> 4;
    float s = 0.f;
#pragma unroll
    for (int quad = 0; quad < 4; ++quad) {
        const uint32_t ql = (quad & 1) ? qlB : qlA;
        const float4 xv = *(const float4*) (xs + 128 * n + 32 * quad + p);
        const float xa[4] = {xv.x, xv.y, xv.z, xv.w};
        // E072: the four 6-bit codes of this quad packed one per byte (5 integer ops for all four), then each byte becomes
        // the exact float (code - 32) via 0x4B0000cc = 2^23 + code and one FADD (no I2F). Same values, same fma order
        // as the scalar version: bit-identical. WM_Q6_SCALAR (build-time) keeps the scalar unpack.
#ifndef WM_Q6_SCALAR
        const uint32_t lo4 = (quad >= 2 ? (ql >> 4) : ql) & 0x0F0F0F0Fu;
        const uint32_t q6 = lo4 | (((qh >> (2 * quad)) & 0x03030303u) << 4);
        float part = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float qf = __int_as_float((int) __byte_perm(q6, 0x4B000000u, 0x7640 + i)) - 8388640.f;   // 2^23 + 32
            part += qf * xa[i];
        }
#else
        float part = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int lb = (ql >> (8 * i)) & 0xff, hb = (qh >> (8 * i)) & 0xff;
            const int lo = quad >= 2 ? (lb >> 4) : (lb & 0xf);
            const int hi = (hb >> (2 * quad)) & 3;
            part += (float) ((lo | (hi << 4)) - 32) * xa[i];
        }
#endif
        const int si = 2 * quad + hi16;   // scale index within the half: bytes 0..7 of sc0 | sc1
        const int8_t scv = (int8_t) (((si < 4 ? sc0 : sc1) >> (8 * (si & 3))) & 0xff);
        s += (float) scv * part;
    }
    return d * s;
}

// grid (ff / 8, k), 256 threads: warp = row r of slot j; half-warp h takes blocks h, h + 2, ...
template <int NB>
__global__ void __launch_bounds__(256) moe_gate_up_p_k(const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up, const int* __restrict__ ids,
                                                       const float* __restrict__ x, float* __restrict__ a, int ff) {
    __shared__ __align__(16) float xs[NB * QK];
    for (int i = threadIdx.x; i < NB * QK; i += 256) xs[i] = x[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5), j = blockIdx.y;
    if (r >= ff) return;
    const int h = lane >> 4, m = lane & 15;
    const size_t e = (size_t) ids[j], g0 = (e * ff + r) * NB;
    float sg = 0.f, su = 0.f;
#pragma unroll
    for (int b = h; b < NB; b += 2) {
        sg += q6k_block_dot16(q6s_blk(gate, g0 + b), q6s_d(gate, g0 + b), xs + b * QK, m);
        su += q6k_block_dot16(q6s_blk(up, g0 + b), q6s_d(up, g0 + b), xs + b * QK, m);
    }
    sg = warp_sum(sg);
    su = warp_sum(su);
    if (lane == 0) a[(size_t) j * ff + r] = silu(sg) * su;
}

// grid (dim / 8), 256 threads: warp = output row d; half-warp h takes the (slot, block) pairs h, h + 2, ...
template <int NB, int K>
__global__ void __launch_bounds__(256) moe_down_p_k(const uint8_t* __restrict__ down, const int* __restrict__ ids, const float* __restrict__ w,
                                                    const float* __restrict__ a, float* __restrict__ y, int dim) {
    constexpr int ff = NB * QK;
    __shared__ __align__(16) float as[K * ff];
    for (int i = threadIdx.x; i < K * ff; i += 256) as[i] = a[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, d = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (d >= dim) return;
    const int h = lane >> 4, m = lane & 15;
    float acc = 0.f;
#pragma unroll
    for (int jb = h; jb < K * NB; jb += 2) {
        const int j = jb / NB, b = jb % NB;
        const size_t gi = ((size_t) __ldg(ids + j) * dim + d) * NB + b;
        acc += __ldg(w + j) * q6k_block_dot16(q6s_blk(down, gi), q6s_d(down, gi), as + j * ff + b * QK, m);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[d] = acc;
}

// ---- routing inside the gate/up kernel (E044): warp 0 of every CTA computes the same top-k as moe_route_k, bit for
// bit (same exp arguments, lowest-index ties, sequential renormalisation), so no separate routing launch is needed.
// n_exp == 256: lane l holds logits l + 32 i.
// FRESH: the logits were written in this launch
template <bool FRESH = false>
__device__ __forceinline__ void route_warp(const float* __restrict__ logits, int k, int* sid, float* sw) {
    const int lane = threadIdx.x & 31;
    float p[8], m = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = FRESH ? *(const volatile float*) (logits + lane + 32 * i) : __ldg(logits + lane + 32 * i);
        m = fmaxf(m, p[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = __expf(p[i] - m);
    float sel = 0.f;
    for (int j = 0; j < k; ++j) {
        float bv = -2.f;
        int bi = 1 << 30;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (p[i] > bv) bv = p[i], bi = lane + 32 * i;   // ascending index within the lane: first max wins
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (lane + 32 * i == bi) p[i] = -1.f;
        if (lane == 0) {
            sid[j] = bi;
            sw[j] = bv;
            sel += bv;
        }
    }
    if (lane == 0)
        for (int j = 0; j < k; ++j) sw[j] /= sel;
}

// one warp: the same routing as moe_route_k (E044)
__global__ void __launch_bounds__(32) moe_route_warp_k(const float* __restrict__ logits, int k, int* __restrict__ ids, float* __restrict__ w) {
    __shared__ int sid[8];
    __shared__ float sw[8];
    route_warp(logits, k, sid, sw);
    __syncwarp();
    if (threadIdx.x < k) {
        ids[threadIdx.x] = sid[threadIdx.x];
        w[threadIdx.x] = sw[threadIdx.x];
    }
}

// A4: routing for T rows in one launch (row = blockIdx.x; bitwise moe_route_warp_k per row)
__global__ void __launch_bounds__(32) moe_route_rows_k(const float* __restrict__ logits, int rr, int k, int* __restrict__ ids, float* __restrict__ w) {
    __shared__ int sid[8];
    __shared__ float sw[8];
    const int t = blockIdx.x;
    route_warp(logits + (size_t) t * rr, k, sid, sw);
    __syncwarp();
    if (threadIdx.x < k) {
        ids[t * 8 + threadIdx.x] = sid[threadIdx.x];
        w[t * 8 + threadIdx.x] = sw[threadIdx.x];
    }
}

// moe_gate_up_p_k with routing from the router logits; CTA (0, 0) also writes ids / w for moe_down and the taps.
template <int NB>
__global__ void __launch_bounds__(256) moe_gate_up_route_p_k(const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up,
                                                             const float* __restrict__ logits, int k, int* __restrict__ ids_out,
                                                             float* __restrict__ w_out, const float* __restrict__ x, float* __restrict__ a, int ff) {
    __shared__ __align__(16) float xs[NB * QK];
    __shared__ int sid[8];
    __shared__ float sw[8];
    if (threadIdx.x < 32) route_warp(logits, k, sid, sw);
    for (int i = threadIdx.x; i < NB * QK; i += 256) xs[i] = x[i];
    __syncthreads();
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x < k) {
        ids_out[threadIdx.x] = sid[threadIdx.x];
        w_out[threadIdx.x] = sw[threadIdx.x];
    }
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5), j = blockIdx.y;
    if (r >= ff) return;
    const int h = lane >> 4, m = lane & 15;
    const size_t e = (size_t) sid[j], g0 = (e * ff + r) * NB;
    float sg = 0.f, su = 0.f;
#pragma unroll
    for (int b = h; b < NB; b += 2) {
        sg += q6k_block_dot16(q6s_blk(gate, g0 + b), q6s_d(gate, g0 + b), xs + b * QK, m);
        su += q6k_block_dot16(q6s_blk(up, g0 + b), q6s_d(up, g0 + b), xs + b * QK, m);
    }
    sg = warp_sum(sg);
    su = warp_sum(su);
    if (lane == 0) a[(size_t) j * ff + r] = silu(sg) * su;
}

// ---- E059: verify windows. T <= 4 token rows, ids / w [T][8] (row-major), x [T][2048], a [T][8][ff], y [T][dim].
// The single-row kernels' bodies and per-CTA footprint, with the (token row, slot) index as the fastest grid
// dimension: CTAs that read the same expert rows run next to each other, so L2 serves the repeats (no staging of
// several rows in shared memory, which cut occupancy in a first version). Bit-identical per (row, slot) by construction.
template <int NB>
__global__ void __launch_bounds__(256) moe_gate_up_pt_k(const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up,
                                                        const int* __restrict__ ids, const float* __restrict__ x, float* __restrict__ a, int ff, int k) {
    __shared__ __align__(16) float xs[NB * QK];
    const int j = blockIdx.x, t = j / k;   // slot j of token row t
    const float* xr = x + (size_t) t * NB * QK;
    for (int i = threadIdx.x; i < NB * QK; i += 256) xs[i] = xr[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, r = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (r >= ff) return;
    const int h = lane >> 4, m = lane & 15;
    const size_t e = (size_t) ids[j], g0 = (e * ff + r) * NB;
    float sg = 0.f, su = 0.f;
#pragma unroll
    for (int b = h; b < NB; b += 2) {
        sg += q6k_block_dot16(q6s_blk(gate, g0 + b), q6s_d(gate, g0 + b), xs + b * QK, m);
        su += q6k_block_dot16(q6s_blk(up, g0 + b), q6s_d(up, g0 + b), xs + b * QK, m);
    }
    sg = warp_sum(sg);
    su = warp_sum(su);
    if (lane == 0) a[(size_t) j * ff + r] = silu(sg) * su;
}
template <int NB, int K>
__global__ void __launch_bounds__(256) moe_down_pt_k(const uint8_t* __restrict__ down, const int* __restrict__ ids, const float* __restrict__ w,
                                                     const float* __restrict__ a, float* __restrict__ y, int dim) {
    constexpr int ff = NB * QK;
    __shared__ __align__(16) float as[K * ff];
    const int t = blockIdx.x;   // token row
    ids += t * K;
    w += t * K;
    a += (size_t) t * K * ff;
    y += (size_t) t * dim;
    for (int i = threadIdx.x; i < K * ff; i += 256) as[i] = a[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, d = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (d >= dim) return;
    const int h = lane >> 4, m = lane & 15;
    float acc = 0.f;
#pragma unroll
    for (int jb = h; jb < K * NB; jb += 2) {
        const int j = jb / NB, b = jb % NB;
        const size_t gi = ((size_t) __ldg(ids + j) * dim + d) * NB + b;
        acc += __ldg(w + j) * q6k_block_dot16(q6s_blk(down, gi), q6s_d(down, gi), as + j * ff + b * QK, m);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[d] = acc;
}
// T113 (sm_70+): moe_down_pt_k with gated_add_rows_k behind it: y = experts + sigmoid(lg [t][ne]) * o, the 8 outputs of a CTA stored by one warp,
// in y and in the other card's exchange slot (`put`, or null). Same expressions: bitwise.
template <int NB, int K>
__global__ void __launch_bounds__(256) moe_down_add_k(const uint8_t* __restrict__ down, const int* __restrict__ ids, const float* __restrict__ w,
                                                      const float* __restrict__ a, float* __restrict__ y, int dim, const float* __restrict__ o,
                                                      const float* __restrict__ lg, int rr, int ne, float* __restrict__ put) {
    constexpr int ff = NB * QK;
    __shared__ __align__(16) float as[K * ff];
    __shared__ __align__(16) float ys[8];
    const int t = blockIdx.x, lane = threadIdx.x & 31, wp = threadIdx.x >> 5, d0 = blockIdx.y * 8, d = d0 + wp;
    const float gl = __ldg(lg + (size_t) t * rr + ne), ov = __ldg(o + (size_t) t * dim + d);
    ids += t * K;
    w += t * K;
    a += (size_t) t * K * ff;
    for (int i = threadIdx.x; i < K * ff; i += 256) as[i] = a[i];
    __syncthreads();
    const int h = lane >> 4, m = lane & 15;
    float acc = 0.f;
#pragma unroll
    for (int jb = h; jb < K * NB; jb += 2) {
        const int j = jb / NB, b = jb % NB;
        const size_t gi = ((size_t) __ldg(ids + j) * dim + d) * NB + b;
        acc += __ldg(w + j) * q6k_block_dot16(q6s_blk(down, gi), q6s_d(down, gi), as + j * ff + b * QK, m);
    }
    acc = warp_sum(acc);
    if (lane == 0) ys[wp] = acc + 1.f / (1.f + __expf(-gl)) * ov;
    __syncthreads();
    if (threadIdx.x < 2) {
        const float4 v = ((const float4*) ys)[threadIdx.x];
        const size_t at = (size_t) t * dim + d0 + 4 * threadIdx.x;
        *(float4*) (y + at) = v;
        if (put) *(float4*) (put + at) = v;
    }
}
// ---- T122: the routed experts of a decode window with x in registers. What the arithmetic of the kernels above waits for is shared memory, not its
// instructions: every 6-bit weight reads its 4-byte x again. A lane always multiplies the same 64 values of x (or of the activations), so a warp here
// belongs to one token row, keeps them in registers from start to end and walks through weight rows: no shared memory, no barriers, one block per SM.
// The words of 4 blocks are always on their way: a block is computed, then its registers are loaded for the row after. Two things break that, both seen
// in the SASS: anything that touches a loaded value early (hence d stays a raw fp16 until it is used) and copies of loaded registers (hence no `next`).
// Same float operations in the same order per output (fmaf spelled out: contraction must not depend on basic blocks): bitwise.
struct Q6Raw { uint32_t a, b, h; uint2 sc; uint32_t d; };   // a lane's words of one block: ql (two), qh, the scales of its half; the block's d (fp16 bits)
struct Q6At { uint32_t l, h, s, d; };                        // where they are, bytes from the tensor's start
struct Q6Lane { uint32_t l, h, s, se; };                     // the lane's part of that; the byte selector of its first scale
__device__ __forceinline__ Q6Lane q6_lane(int m) {
    const int n = m >> 3, p = 4 * (m & 7);
    return Q6Lane{(uint32_t) (64 * n + p), (uint32_t) (128 + 32 * n + p), (uint32_t) (192 + 8 * n), (uint32_t) (0x7640 + ((m & 7) >> 2))};
}
// body: byte of the block's body, d: byte of its fp16 d
__device__ __forceinline__ Q6At q6_at(const Q6Lane& o, uint32_t body, uint32_t d) { return Q6At{body + o.l, body + o.h, body + o.s, d}; }
__device__ __forceinline__ void q6_load(Q6Raw& r, const uint8_t* __restrict__ w, const Q6At& p, int body = 0, int d = 0) {   // body, d: constant offsets
    r.a = __ldg((const uint32_t*) (w + body + p.l)); r.b = __ldg((const uint32_t*) (w + body + 32 + p.l)); r.h = __ldg((const uint32_t*) (w + body + p.h));
    r.sc = __ldg((const uint2*) (w + body + p.s)); r.d = __ldg((const uint16_t*) (w + d + p.d));
}
// the lane's 64 values of a vector of 8 blocks: blocks h, h + 2, .., 16 each
struct Q6X { float4 v[4][4]; };
__device__ __forceinline__ void q6_x(Q6X& X, const float* __restrict__ x, int lane) {
    const int m = lane & 15; const float4* p = (const float4*) (x + (lane >> 4) * QK + 128 * (m >> 3) + 4 * (m & 7));
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int q = 0; q < 4; ++q) X.v[i][q] = __ldg(p + 2 * QK / 4 * i + 8 * q);
}
__device__ __forceinline__ float q6_d(const Q6Raw& r) { return __half2float(__ushort_as_half((unsigned short) r.d)); }
// scales . codes . x of a lane for one block (without d); codes and scales become exact floats without I2F
__device__ __forceinline__ float q6_part(const Q6Raw& r, uint32_t se, const float4* xv) {
    const uint32_t lo[4] = {r.a, r.b, r.a >> 4, r.b >> 4}, hi[4] = {r.h << 4, r.h << 2, r.h, r.h >> 2}, sv[2] = {r.sc.x ^ 0x80808080u, r.sc.y ^ 0x80808080u};
    float s = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t c = (lo[q] & 0x0F0F0F0Fu) | (hi[q] & 0x30303030u); const float xa[4] = {xv[q].x, xv[q].y, xv[q].z, xv[q].w}; float part = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) part = fmaf(__int_as_float((int) __byte_perm(c, 0x4B000000u, 0x7640 + i)) - 8388640.f, xa[i], part);   // code - 32
        s = fmaf(__int_as_float((int) __byte_perm(sv[q >> 1], 0x4B000000u, se + 2 * (q & 1))) - 8388736.f, part, s);                        // int8 scale
    }
    return s;
}
// This warp's token row, one of 8 columns (a slot; or an output row's place in its group), and the rows it takes there: r0, r0 + step, .. Token rows with
// the same expert read its rows at the same time. A fixed column: the next address is one addition (a shuffle in the loop would wait for all loads).
struct Share { int row, col, r0, step; };
__device__ __forceinline__ Share share(int t, int blocks) {
    const int per = blockDim.x / 32, w = blockIdx.x * per + (threadIdx.x >> 5), k = w / t, step = blocks * per / t / 8;
    return Share{w % t, k & 7, k < step * 8 ? k >> 3 : 1 << 30, step};
}

// Q8 planes: four activations as int8 codes (quantize_x_k's rounding), the dot of 8 codes (exact, out of the mantissa of 1.5 * 2^23 instead of I2F)
__device__ __forceinline__ int q8_codes(float4 v, float id) {
    auto q = [&](float f) { return (uint32_t) __float_as_int(__fadd_rn(__fmul_rn(f, id), 12582912.f)) & 255u; };
    return (int) (q(v.x) | q(v.y) << 8 | q(v.z) << 16 | q(v.w) << 24);
}
__device__ __forceinline__ int2 q8_codes2(float4 a, float4 b, float id) { return make_int2(q8_codes(a, id), q8_codes(b, id)); }
__device__ __forceinline__ float q8_dot2(int2 w, int2 x) { return __int_as_float(__dp4a(w.y, x.y, __dp4a(w.x, x.x, 0x4B400000))) - 12582912.f; }
// Rows a warp can take: its sums wait in shared memory until its loop is over, then its 32 lanes finish them together (a division or a store inside the
// loop costs registers that x needs).
constexpr int RMAX = 64;

// T124: o [t][2048] = sd . sa, the shared expert's down rows (int8 planes [2048][256], sa f32 [t][256]) as q8p_tq_k computes them; for one CTA of `blocks`
template <int WPS>
__device__ __forceinline__ void shared_down(const uint8_t* __restrict__ sd, const float* __restrict__ sa, float* __restrict__ o, int blk, int blocks, int t, int* xq, float* xd) {
    constexpr int D = 2048, K = 256, NR = 8;   // rows at a time
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, sub = lane & 3, b0 = lane >> 2;
    if (wp < t) {   // a token row's 256 activations: 8 per lane
        const float4* p = (const float4*) (sa + wp * K + b0 * 32 + sub * 8); const float4 f0 = __ldg(p), f1 = __ldg(p + 1);
        float m = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))), fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
        for (int v = 2; v > 0; v >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, v));
        const float d = m / 127.f; ((int2*) xq)[wp * 32 + lane] = q8_codes2(f0, f1, d != 0.f ? 1.f / d : 0.f);
        if (sub == 0) xd[wp * 8 + b0] = d;
    }
    __syncthreads();
    const int step = blocks * WPS, rows = (D + step - 1) / step, r0 = blk * WPS + wp;
#pragma unroll 1
    for (int n0 = 0; n0 < rows; n0 += NR) {
        int2 w[NR]; uint32_t h[NR];
#pragma unroll
        for (int i = 0; i < NR; ++i) {
            const int r = min(r0 + (n0 + i) * step, D - 1);   // past the end: not used
            w[i] = __ldg((const int2*) (sd + r * K) + lane); h[i] = __ldg((const unsigned short*) (sd + D * K) + r * 8 + b0);
        }
#pragma unroll
        for (int i = 0; i < NR; ++i) {
            const int r = r0 + (n0 + i) * step; const float dw = __half2float(__ushort_as_half((unsigned short) h[i]));
#pragma unroll 1
            for (int k = 0; k < t; ++k) {
                const float v = warp_sum(fmaf(dw * xd[k * 8 + b0], q8_dot2(w[i], ((const int2*) xq)[k * 32 + lane]), 0.f));
                if (lane == 0 && r < D) o[k * D + r] = v;
            }
        }
    }
}

// a [t][8][ff] = silu(gate . x) * (up . x). T124: CTAs from `nb` on compute the shared expert's down rows (shared_down).
template <int WPS, bool SH>
__global__ void __launch_bounds__(WPS * 32, 1) moe_gate_up_reg_k(const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up, const int* __restrict__ ids,
                                                                 const float* __restrict__ x, float* __restrict__ a, int ff, int t, int nb,
                                                                 const uint8_t* __restrict__ sd, const float* __restrict__ sa, float* __restrict__ o) {
    __shared__ float2 sums[WPS][RMAX];
    if constexpr (SH) {
        if ((int) blockIdx.x >= nb) return shared_down<WPS>(sd, sa, o, blockIdx.x - nb, gridDim.x - nb, t, (int*) sums, (float*) (sums + 8));
    }
    const Share sh = share(t, nb); const int lane = threadIdx.x & 31, h = lane >> 4;
    if (sh.r0 >= ff) return;
    float2* const out = sums[threadIdx.x >> 5];
    {
        Q6X X; q6_x(X, x + (size_t) sh.row * 8 * QK, lane);
        const Q6Lane o = q6_lane(lane & 15);
        const uint32_t g = (uint32_t) (__ldg(ids + sh.row * 8 + sh.col) * ff + sh.r0) * GB8, inc = (uint32_t) sh.step * GB8;
        Q6At p = q6_at(o, g + 208 * h, g + 1664 + 2 * h); Q6Raw c[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) q6_load(c[i], gate, p, 416 * i, 4 * i);
        for (int r = sh.r0, n = 0;; ++n) {
            r += sh.step; float sg = 0.f, su = 0.f; const uint32_t add = r < ff ? inc : 0;   // 0: the last row again, not used
#pragma unroll
            for (int i = 0; i < 4; ++i) { sg = fmaf(q6_d(c[i]), q6_part(c[i], o.se, X.v[i]), sg); q6_load(c[i], up, p, 416 * i, 4 * i); }
            p.l += add; p.h += add; p.s += add; p.d += add;
#pragma unroll
            for (int i = 0; i < 4; ++i) { su = fmaf(q6_d(c[i]), q6_part(c[i], o.se, X.v[i]), su); q6_load(c[i], gate, p, 416 * i, 4 * i); }
            sg = warp_sum(sg); su = warp_sum(su);
            if (lane == 0) out[n] = make_float2(sg, su);
            if (r >= ff) break;
        }
    }
    __syncwarp();
    float* const as = a + (size_t) (sh.row * 8 + sh.col) * ff;
    for (int n = lane; sh.r0 + n * sh.step < ff; n += 32) as[sh.r0 + n * sh.step] = silu(out[n].x) * out[n].y;
}

// y [t][dim] = sum over the 8 experts of w * (down . a), ff = 256 (8 output rows are one group of every expert).
// ADD: plus the gated shared expert, also in `put` (moe_down_add_k).
template <int WPS, bool ADD>
__global__ void __launch_bounds__(WPS * 32, 1) moe_down_reg_k(const uint8_t* __restrict__ down, const int* __restrict__ ids, const float* __restrict__ w,
                                                              const float* __restrict__ a, float* __restrict__ y, int dim, int t, const float* __restrict__ o,
                                                              const float* __restrict__ lg, int rr, int ne, float* __restrict__ put) {
    __shared__ float sums[WPS][RMAX];
    const Share sh = share(t, gridDim.x); const int lane = threadIdx.x & 31, h = lane >> 4, groups = dim / 8;
    if (sh.r0 >= groups) return;
    float* const out = sums[threadIdx.x >> 5];
    {
        uint32_t e[4]; float wt[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { e[i] = (uint32_t) (__ldg(ids + sh.row * 8 + h + 2 * i) * groups) * GB8; wt[i] = __ldg(w + sh.row * 8 + h + 2 * i); }
        Q6X X; q6_x(X, a + (size_t) sh.row * 8 * QK, lane);
        const Q6Lane ol = q6_lane(lane & 15);
        const uint32_t inc = (uint32_t) sh.step * GB8;
        Q6At p = q6_at(ol, sh.r0 * GB8 + 208 * sh.col, sh.r0 * GB8 + 1664 + 2 * sh.col);   // within an expert
        auto load = [&](Q6Raw& r, int i) { q6_load(r, down, Q6At{e[i] + p.l, e[i] + p.h, e[i] + p.s, e[i] + p.d}); };
        Q6Raw c[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) load(c[i], i);
        for (int r = sh.r0, n = 0;; ++n) {
            r += sh.step; float acc = 0.f; const uint32_t add = r < groups ? inc : 0;
            p.l += add; p.h += add; p.s += add; p.d += add;
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc = fmaf(wt[i], q6_d(c[i]) * q6_part(c[i], ol.se, X.v[i]), acc); load(c[i], i); }
            acc = warp_sum(acc);
            if (lane == 0) out[n] = acc;
            if (r >= groups) break;
        }
    }
    __syncwarp();
    float gl = 0.f;
    if (ADD) gl = 1.f / (1.f + __expf(-__ldg(lg + (size_t) sh.row * rr + ne)));
    for (int n = lane; sh.r0 + n * sh.step < groups; n += 32) {
        const int d = sh.row * dim + (sh.r0 + n * sh.step) * 8 + sh.col; const float v = ADD ? fmaf(gl, __ldg(o + d), out[n]) : out[n];
        y[d] = v; if (ADD && put) put[d] = v;
    }
}
// ---- AQ5: the same for Q8_0 experts (moe_q8.cu has the layout: codes first, then scales). What costs is the number of loads, so a lane takes 4 runs of 16
// codes (a warp's load: 512 bytes in a row) and the scales of its 4 blocks lie together: 5 loads a row of 64 codes.
struct Q8X { float4 v[4][4]; };
// run k of a lane: p[at + stride * k ..]
__device__ __forceinline__ void q8_x(Q8X& X, const float* __restrict__ x, int at, int stride) {
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int q = 0; q < 4; ++q) X.v[k][q] = __ldg((const float4*) (x + at + stride * k) + q);
}
__device__ __forceinline__ float q8_part(const uint4& c, const float4* xv) {
    const uint32_t w[4] = {c.x, c.y, c.z, c.w}; float s = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float xa[4] = {xv[q].x, xv[q].y, xv[q].z, xv[q].w}; const uint32_t u = w[q] ^ 0x80808080u;
#pragma unroll
        for (int i = 0; i < 4; ++i) s = fmaf(__int_as_float((int) __byte_perm(u, 0x4B000000u, 0x7640 + i)) - 8388736.f, xa[i], s);
    }
    return s;
}
__device__ __forceinline__ float q8_half(const uint2& d, int k) { return __half2float(__ushort_as_half((unsigned short) ((k < 2 ? d.x : d.y) >> (16 * (k & 1))))); }
// a row's part of a lane, its registers loaded again right after their last use: codes from q, scales from d
__device__ __forceinline__ float q8_row(uint4* c, uint2& sc, const Q8X& X, const uint8_t* __restrict__ q, const uint8_t* __restrict__ d, int stride) {
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) { s = fmaf(q8_half(sc, k), q8_part(c[k], X.v[k]), s); c[k] = __ldg((const uint4*) (q + stride * k)); }
    sc = __ldg((const uint2*) d);
    return s;
}
template <int WPS, bool SH>
__global__ void __launch_bounds__(WPS * 32, 1) moe_gate_up_q8_reg_k(const uint8_t* __restrict__ ex, size_t blob, const int* __restrict__ ids, const float* __restrict__ x,
                                                                    float* __restrict__ a, int ff, int t, int nb, const uint8_t* __restrict__ sd,
                                                                    const float* __restrict__ sa, float* __restrict__ o) {
    __shared__ float2 sums[WPS][RMAX];
    if constexpr (SH) {
        if ((int) blockIdx.x >= nb) return shared_down<WPS>(sd, sa, o, blockIdx.x - nb, gridDim.x - nb, t, (int*) sums, (float*) (sums + 8));
    }
    constexpr int D = 2048, RUN = D / 4;
    const Share sh = share(t, nb); const int lane = threadIdx.x & 31;
    if (sh.r0 >= ff) return;
    float2* const out = sums[threadIdx.x >> 5];
    {
        Q8X X; q8_x(X, x + (size_t) sh.row * D, 16 * lane, RUN);
        const uint8_t* const e = ex + (size_t) __ldg(ids + sh.row * 8 + sh.col) * blob;
        const uint8_t* q = e + (size_t) sh.r0 * D + 16 * lane; const uint8_t* d = e + blob / 34 * 32 + (size_t) sh.r0 * (D / 16) + 8 * (lane >> 1);
        const int uq = ff * D, ud = ff * (D / 16); uint4 c[4]; uint2 sc = __ldg((const uint2*) d);
#pragma unroll
        for (int k = 0; k < 4; ++k) c[k] = __ldg((const uint4*) (q + RUN * k));
        for (int r = sh.r0, n = 0;; ++n) {
            r += sh.step; const int add = r < ff ? sh.step : 0;   // 0: the last row again, not used
            float sg = q8_row(c, sc, X, q + uq, d + ud, RUN);
            q += add * D; d += add * (D / 16);
            float su = q8_row(c, sc, X, q, d, RUN);
            sg = warp_sum(sg); su = warp_sum(su);
            if (lane == 0) out[n] = make_float2(sg, su);
            if (r >= ff) break;
        }
    }
    __syncwarp();
    float* const as = a + (size_t) (sh.row * 8 + sh.col) * ff;
    for (int n = lane; sh.r0 + n * sh.step < ff; n += 32) as[sh.r0 + n * sh.step] = silu(out[n].x) * out[n].y;
}
// ff = 256: four lanes per expert, each with 4 runs of 16 of its 256 codes
template <int WPS, bool ADD>
__global__ void __launch_bounds__(WPS * 32, 1) moe_down_q8_reg_k(const uint8_t* __restrict__ ex, size_t blob, const int* __restrict__ ids, const float* __restrict__ w,
                                                                 const float* __restrict__ a, float* __restrict__ y, int dim, int t, const float* __restrict__ o,
                                                                 const float* __restrict__ lg, int rr, int ne, float* __restrict__ put) {
    __shared__ float sums[WPS][RMAX];
    constexpr int F = 256, RUN = F / 4;
    const Share sh = share(t, gridDim.x); const int lane = threadIdx.x & 31, groups = dim / 8;
    if (sh.r0 >= groups) return;
    float* const out = sums[threadIdx.x >> 5];
    {
        const int j = sh.row * 8 + (lane >> 2), sub = lane & 3; const float wt = __ldg(w + j);
        const uint8_t* const e = ex + (size_t) __ldg(ids + j) * blob;
        Q8X X; q8_x(X, a + (size_t) j * F, 16 * sub, RUN);
        const size_t row = (size_t) (2 * dim + sh.r0 * 8 + sh.col) * F;
        const uint8_t *q = e + row + 16 * sub, *d = e + blob / 34 * 32 + row / 16 + 8 * (sub >> 1);
        uint4 c[4]; uint2 sc = __ldg((const uint2*) d);
#pragma unroll
        for (int k = 0; k < 4; ++k) c[k] = __ldg((const uint4*) (q + RUN * k));
        for (int r = sh.r0, n = 0;; ++n) {
            r += sh.step; const int add = r < groups ? sh.step * 8 : 0;
            q += add * F; d += add * (F / 16);
            const float acc = warp_sum(wt * q8_row(c, sc, X, q, d, RUN));
            if (lane == 0) out[n] = acc;
            if (r >= groups) break;
        }
    }
    __syncwarp();
    float gl = 0.f;
    if (ADD) gl = 1.f / (1.f + __expf(-__ldg(lg + (size_t) sh.row * rr + ne)));
    for (int n = lane; sh.r0 + n * sh.step < groups; n += 32) {
        const int i = sh.row * dim + (sh.r0 + n * sh.step) * 8 + sh.col; const float v = ADD ? fmaf(gl, __ldg(o + i), out[n]) : out[n];
        y[i] = v; if (ADD && put) put[i] = v;
    }
}
// ---- T124: the expert block of a window in three launches instead of six on two graph branches. This is the first: the router's logits [t][257], the shared
// expert's activations [t][256] = silu(gate . x) * (up . x) and, by the last CTA to finish, the routing of every row. Warps 0 .. 3 of a CTA take router rows,
// 4 .. 7 rows of the shared expert; all weights are requested first, then x is staged, as it is and as int8 codes, HT token rows per pass. Per output the
// operations of f32_matvec_t_k, q8p_tq_k and moe_route_rows_k: bitwise. `cnt`: a counter that is 0 between launches.
// No shuffle stands under a condition that differs between warps: it would become a call that waits for every load (rows past t are the last row again).
template <int HT, int PASSES>
__global__ void __launch_bounds__(256, 1) moe_head_win_k(const float* __restrict__ wr, const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, const float* __restrict__ x,
                                                         float* __restrict__ lg, float* __restrict__ sa, int* __restrict__ ids, float* __restrict__ w, int* __restrict__ cnt, int t) {
    constexpr int D = 2048, RR = 257, SF = 256, NB = D / 32;
    __shared__ __align__(16) float xs[HT][D];
    __shared__ __align__(16) int xq[HT][D / 4];
    __shared__ float xd[HT][NB];
    __shared__ int sid[8][8];
    __shared__ float sw[8][8];
    __shared__ int last;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, row = blockIdx.x * 4 + (wp & 3), sub = lane & 3, b0 = lane >> 2;
    const bool router = wp < 4, on = row < (router ? RR : SF);
    float v[64]; int2 g[8], u[8]; uint32_t gs[8], us[8];
    if (router) {
        const float* p = wr + min(row, RR - 1) * D + lane;
#pragma unroll
        for (int i = 0; i < 64; ++i) v[i] = __ldg(p + 32 * i);
    } else {
        const uint32_t r = min(row, SF - 1), at = r * D + b0 * 32 + sub * 8, as = SF * D + (r * NB + b0) * 2;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            g[i] = __ldg((const int2*) (wg + 256 * i + at)); gs[i] = __ldg((const unsigned short*) (wg + 16 * i + as));
            u[i] = __ldg((const int2*) (wu + 256 * i + at)); us[i] = __ldg((const unsigned short*) (wu + 16 * i + as));
        }
    }
#pragma unroll 1
    for (int p = 0; p < PASSES; ++p) {
        float4 f[2 * HT];
#pragma unroll
        for (int i = 0; i < 2 * HT; ++i) {   // half of a token row each
            const int k = PASSES > 1 ? min(p * HT + i / 2, t - 1) : i / 2;
            f[i] = __ldg((const float4*) (x + k * D) + tid + 256 * (i & 1));
        }
#pragma unroll
        for (int i = 0; i < 2 * HT; ++i) {
            const int at = tid + 256 * i;
            ((float4*) xs)[at] = f[i];
            float a = fmaxf(fmaxf(fabsf(f[i].x), fabsf(f[i].y)), fmaxf(fabsf(f[i].z), fabsf(f[i].w)));
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            const float d = a / 127.f;
            ((int*) xq)[at] = q8_codes(f[i], d != 0.f ? 1.f / d : 0.f);
            if ((lane & 7) == 0) ((float*) xd)[at >> 3] = d;
        }
        __syncthreads();
        float s[HT], r[HT];
#pragma unroll
        for (int k = 0; k < HT; ++k) s[k] = r[k] = 0.f;
        if (router) {
#pragma unroll
            for (int i = 0; i < 64; ++i)
#pragma unroll
                for (int k = 0; k < HT; ++k) s[k] = fmaf(v[i], xs[k][32 * i + lane], s[k]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float dg = __half2float(__ushort_as_half((unsigned short) gs[i])), du = __half2float(__ushort_as_half((unsigned short) us[i]));
#pragma unroll
                for (int k = 0; k < HT; ++k) {
                    const int2 xv = *(const int2*) &xq[k][(b0 + 8 * i) * 8 + 2 * sub]; const float dx = xd[k][b0 + 8 * i];
                    s[k] = fmaf(du * dx, q8_dot2(u[i], xv), s[k]);
                    r[k] = fmaf(dg * dx, q8_dot2(g[i], xv), r[k]);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < HT; ++k) {
            const float a = warp_sum(s[k]), b = warp_sum(r[k]); const int tk = p * HT + k;
            if (lane == 0 && on && tk < t) {
                if (router) lg[tk * RR + row] = a;
                else sa[tk * SF + row] = b * (1.f / (1.f + __expf(-b))) * a;
            }
        }
        __syncthreads();
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(cnt, 1) == (int) gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    route_warp<true>(lg + min(wp, t - 1) * RR, 8, sid[wp], sw[wp]);
    __syncwarp();
    if (wp < t && lane < 8) ids[wp * 8 + lane] = sid[wp][lane], w[wp * 8 + lane] = sw[wp][lane];
    if (tid == 0) *cnt = 0;
}

// PP-12: a forced expert list (route replay). route_warp's arithmetic with the selection replaced by `forced` in its
// order: the same max over all 256 logits, the same __expf(logit - max) per expert, the same sequential sum and
// division. With forced == the native ordered ids the outputs are bit-identical to moe_route_warp_k.
__global__ void __launch_bounds__(32) moe_route_forced_k(const float* __restrict__ logits, int k, const int* __restrict__ forced, int* __restrict__ ids,
                                                          float* __restrict__ w) {
    const int lane = threadIdx.x & 31;
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, __ldg(logits + lane + 32 * i));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) {
        float p[8], sel = 0.f;
        for (int j = 0; j < k; ++j) {
            p[j] = __expf(__ldg(logits + forced[j]) - m);
            sel += p[j];
        }
        for (int j = 0; j < k; ++j) {
            ids[j] = forced[j];
            w[j] = p[j] / sel;
        }
    }
}

// ---- T046: routing, gate/up and down of a verify window in one persistent launch. Items in the order of the three
// grids (gate/up: (row, slot) fastest, then the 8-row block; down: row fastest, then the 8-output block); each CTA
// walks its items in rising order, so it finishes all its gate/up items before it waits for a row in the down phase,
// and the grid is at most what the cards hold at once: no deadlock. A row's down items wait on its counter (all of
// its gate/up items done); ids / w / a written in this launch are read through L2 (__ldcg), never the read-only
// cache. Same expressions per output as moe_route_rows_k + moe_gate_up_pt_k + moe_down_pt_k: bit-identical. The last
// CTA to leave zeroes the counters for the next launch (stream order).
template <int NBG, int NBD>
__global__ void __launch_bounds__(256) moe_fused_pt_k(const uint8_t* __restrict__ gate, const uint8_t* __restrict__ up,
                                                      const uint8_t* __restrict__ down, const float* __restrict__ logits, int rr,
                                                      int* __restrict__ ids, float* __restrict__ w, const float* __restrict__ x, float* a,
                                                      float* __restrict__ y, int t, unsigned* ctr) {
    constexpr int K = 8, ff = NBD * QK, dim = NBG * QK;
    constexpr int SMF = NBG * QK > K * ff ? NBG * QK : K * ff;
    __shared__ __align__(16) float sm[SMF];
    __shared__ int sid[8][8];
    __shared__ float sw[8][8];
    __shared__ bool last;
    const int per_row = K * (ff / 8), n1 = t * per_row, n2 = t * (dim / 8);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, h = lane >> 4, m = lane & 15;
    // every CTA routes all rows once (warp w: row w), as moe_route_rows_k does
    if (warp < t) route_warp(logits + (size_t) warp * rr, K, sid[warp], sw[warp]);
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x < t * K) {
        ids[threadIdx.x] = sid[threadIdx.x / K][threadIdx.x % K];
        w[threadIdx.x] = sw[threadIdx.x / K][threadIdx.x % K];
    }
    for (int it = blockIdx.x; it < n1 + n2; it += gridDim.x) {
        if (it < n1) {
            // the gate/up grid's order: (row, slot) fastest, so CTAs reading the same expert rows run side by side (L2)
            const int jx = it % (t * K), rb = it / (t * K), row = jx / K, slot = jx % K;
            const float* xr = x + (size_t) row * dim;
            for (int i = threadIdx.x; i < dim; i += 256) sm[i] = xr[i];
            __syncthreads();
            const int r = rb * 8 + warp;
            const size_t e = (size_t) sid[row][slot], g0 = (e * ff + r) * NBG;
            float sg = 0.f, su = 0.f;
#pragma unroll
            for (int b = h; b < NBG; b += 2) {
                sg += q6k_block_dot16(q6s_blk(gate, g0 + b), q6s_d(gate, g0 + b), sm + b * QK, m);
                su += q6k_block_dot16(q6s_blk(up, g0 + b), q6s_d(up, g0 + b), sm + b * QK, m);
            }
            sg = warp_sum(sg);
            su = warp_sum(su);
            if (lane == 0) a[((size_t) row * K + slot) * ff + r] = silu(sg) * su;
            __syncthreads();
            if (threadIdx.x == 0) {
                __threadfence();
                atomicAdd(ctr + row, 1u);
            }
        } else {
            const int i2 = it - n1, row = i2 % t, db = i2 / t;   // the down grid's order: row fastest
            if (threadIdx.x == 0) {
                while (*(volatile unsigned*) (ctr + row) < (unsigned) per_row) {
                }
                __threadfence();
            }
            __syncthreads();
            const float* ar = a + (size_t) row * K * ff;
            for (int i = threadIdx.x; i < K * ff; i += 256) sm[i] = __ldcg(ar + i);
            __syncthreads();
            const int d = db * 8 + warp;
            float acc = 0.f;
#pragma unroll
            for (int jb = h; jb < K * NBD; jb += 2) {
                const int j = jb / NBD, b = jb % NBD;
                const size_t gi = ((size_t) sid[row][j] * dim + d) * NBD + b;
                acc += sw[row][j] * q6k_block_dot16(q6s_blk(down, gi), q6s_d(down, gi), sm + j * ff + b * QK, m);
            }
            acc = warp_sum(acc);
            if (lane == 0) y[(size_t) row * dim + d] = acc;
            __syncthreads();
        }
    }
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(ctr + 8, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (last && threadIdx.x <= 8) ctr[threadIdx.x] = 0;
}
}  // namespace

// T122: `WM_MOE_REG` forces them off (0) or on; unset: on from sm_75 (not measured on a P5000). wm_moe_reg: for benches; -1: read the setting again.
static int g_moe_reg = -1;
extern "C" void wm_moe_reg(int on) { g_moe_reg = on; }
static int moe_reg() {
    if (g_moe_reg < 0) { const char* e = getenv("WM_MOE_REG"); g_moe_reg = e ? atoi(e) : wm_cc() >= 75; }
    return g_moe_reg;
}
constexpr int WPS = 16;   // warps per SM: 128 registers each
// The fewest blocks whose busiest warp has no more of a column's `rows` rows than with one block on every SM: whole rows leave some SMs free.
static int reg_blocks(int rows, int t) {
    const int step = wm_sms() * WPS / t / 8, most = (rows + step - 1) / step, need = (rows + most - 1) / most;
    return (need * 8 * t + WPS - 1) / WPS;
}
static int gate_up_reg(const void* gate, const void* up, const int* ids, const float* x, float* a, int ff, int t, void* s) {
    moe_gate_up_reg_k<WPS, false><<<wm_sms(), WPS * 32, 0, (cudaStream_t) s>>>((const uint8_t*) gate, (const uint8_t*) up, ids, x, a, ff, t, wm_sms(), nullptr, nullptr, nullptr);
    return (int) cudaGetLastError();
}
template <bool ADD> static int down_reg(const void* down, const int* ids, const float* w, const float* a, float* y, int dim, int t, const float* o, const float* lg, int rr, int ne, float* put, void* s) {
    moe_down_reg_k<WPS, ADD><<<wm_sms(), WPS * 32, 0, (cudaStream_t) s>>>((const uint8_t*) down, ids, w, a, y, dim, t, o, lg, rr, ne, put);
    return (int) cudaGetLastError();
}
// can `rows` rows in each of 8 columns be done for t token rows: some warps for every token row, at most RMAX rows each?
static bool reg_fits(int rows, int t) { const int step = wm_sms() * WPS / t / 8; return moe_reg() && step > 0 && rows <= RMAX * step; }

extern "C" {
int wm_moe_route(const float* logits, int n_exp, int k, int* ids, float* w, void* s) {
    if (n_exp > 256 || k > 8) return 1;
    if (n_exp == 256 && std::getenv("WM_ROUTE_BLOCK") == nullptr)
        moe_route_warp_k<<<1, 32, 0, (cudaStream_t) s>>>(logits, k, ids, w);   // E044: one warp, same bits
    else
        moe_route_k<<<1, 256, 0, (cudaStream_t) s>>>(logits, n_exp, k, ids, w);
    return (int) cudaGetLastError();
}
int wm_moe_route_forced(const float* logits, int n_exp, int k, const int* forced, int* ids, float* w, void* s) {
    if (n_exp != 256 || k > 8) return 1;
    moe_route_forced_k<<<1, 32, 0, (cudaStream_t) s>>>(logits, k, forced, ids, w);
    return (int) cudaGetLastError();
}
// a [k][ff]
int wm_moe_gate_up_q6k(const void* gate, const void* up, const int* ids, const float* x, float* a, int ff, int dim, int k, void* s) {
    if (dim != 2048) return 1;   // Qwen4: D = 2048 (add instantiations for other shapes)
    moe_gate_up_k<8><<<dim3((ff + 7) / 8, k), 256, 0, (cudaStream_t) s>>>((const uint8_t*) gate, (const uint8_t*) up, ids, x, a, ff);
    return (int) cudaGetLastError();
}
// y [dim] = sum_j w[j] down_{ids[j]} a[j]
int wm_moe_down_q6k(const void* down, const int* ids, const float* w, const float* a, float* y, int ff, int dim, int k, void* s) {
    if (k != 8) return 1;   // Qwen4: top-8; ff 512, or 256 on one card of the H2 split
    if (ff == 512)
        moe_down_k<2, 8><<<(dim + 7) / 8, 256, 0, (cudaStream_t) s>>>((const uint8_t*) down, ids, w, a, y, dim);
    else if (ff == 256)
        moe_down_k<1, 8><<<(dim + 7) / 8, 256, 0, (cudaStream_t) s>>>((const uint8_t*) down, ids, w, a, y, dim);
    else
        return 1;
    return (int) cudaGetLastError();
}
}

// padded (212-byte block) variants, E041
extern "C" int wm_moe_gate_up_q6k_p(const void* gate, const void* up, const int* ids, const float* x, float* a, int ff, int dim, int k, void* s) {
    if (dim != 2048) return 1;
    moe_gate_up_p_k<8><<<dim3((ff + 7) / 8, k), 256, 0, (cudaStream_t) s>>>((const uint8_t*) gate, (const uint8_t*) up, ids, x, a, ff);
    return (int) cudaGetLastError();
}
extern "C" int wm_moe_down_q6k_p(const void* down, const int* ids, const float* w, const float* a, float* y, int ff, int dim, int k, void* s) {
    if (k != 8) return 1;
    if (ff == 512)
        moe_down_p_k<2, 8><<<(dim + 7) / 8, 256, 0, (cudaStream_t) s>>>((const uint8_t*) down, ids, w, a, y, dim);
    else if (ff == 256)
        moe_down_p_k<1, 8><<<(dim + 7) / 8, 256, 0, (cudaStream_t) s>>>((const uint8_t*) down, ids, w, a, y, dim);
    else
        return 1;
    return (int) cudaGetLastError();
}

// PP-14 (weight mixture, opt-in WM_DOWN_DONOR): moe_down_p_k with a donor bank. map[e] >= 0: expert e's down rows
// come from bank slot map[e] in the donor type (DT 8 = Q8_0: 34-byte blocks of 32; DT 30 = BF16), [slot][dim][ff];
// map[e] < 0: the Q6_K tensor as usual. Donor dot: half-warp lane m takes weights 16 m .. 16 m + 15 of super-block b,
// dequantised exactly (f16 d x int8, or bf16 widening) and multiplied by the f32 activations in shared memory.
template <int DT>
__device__ __forceinline__ float donor_dot16(const uint8_t* __restrict__ row, int b, const float* xs, int m) {
    const int w0 = b * QK + 16 * m;
    float s = 0.f;
    if (DT == 8) {
        const uint8_t* blk = row + (w0 >> 5) * 34;
        const float d = __half2float(__ushort_as_half((uint16_t) (blk[0] | (blk[1] << 8))));
        const int8_t* q = (const int8_t*) (blk + 2 + (w0 & 31));
#pragma unroll
        for (int i = 0; i < 16; ++i) s += (float) q[i] * xs[16 * m + i];
        return d * s;
    } else {
        const uint16_t* h = (const uint16_t*) row + w0;
#pragma unroll
        for (int i = 0; i < 16; ++i) s += __uint_as_float(((uint32_t) __ldg(h + i)) << 16) * xs[16 * m + i];
        return s;
    }
}
template <int NB, int K, int DT>
__global__ void __launch_bounds__(256) moe_down_mix_p_k(const uint8_t* __restrict__ down, const uint8_t* __restrict__ bank, const int* __restrict__ map,
                                                        const int* __restrict__ ids, const float* __restrict__ w, const float* __restrict__ a,
                                                        float* __restrict__ y, int dim) {
    constexpr int ff = NB * QK;
    constexpr int RB = DT == 8 ? ff / 32 * 34 : ff * 2;   // donor row bytes
    __shared__ __align__(16) float as[K * ff];
    for (int i = threadIdx.x; i < K * ff; i += 256) as[i] = a[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, d = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (d >= dim) return;
    const int h = lane >> 4, m = lane & 15;
    float acc = 0.f;
    for (int jb = h; jb < K * NB; jb += 2) {
        const int j = jb / NB, b = jb % NB;
        const int e = __ldg(ids + j), sl = __ldg(map + e);
        if (sl >= 0) {
            acc += __ldg(w + j) * donor_dot16<DT>(bank + ((size_t) sl * dim + d) * RB, b, as + j * ff + b * QK, m);
        } else {
            const size_t gi = ((size_t) e * dim + d) * NB + b;
            acc += __ldg(w + j) * q6k_block_dot16(q6s_blk(down, gi), q6s_d(down, gi), as + j * ff + b * QK, m);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) y[d] = acc;
}
extern "C" int wm_moe_down_mix_p(const void* down, const void* bank, const int* map, int dt, const int* ids, const float* w, const float* a, float* y, int ff,
                                 int dim, int k, void* s) {
    if (k != 8 || ff != 256 || (dt != 8 && dt != 30)) return 1;
    const uint8_t *dn = (const uint8_t*) down, *bk = (const uint8_t*) bank;
    if (dt == 8)
        moe_down_mix_p_k<1, 8, 8><<<(dim + 7) / 8, 256, 0, (cudaStream_t) s>>>(dn, bk, map, ids, w, a, y, dim);
    else
        moe_down_mix_p_k<1, 8, 30><<<(dim + 7) / 8, 256, 0, (cudaStream_t) s>>>(dn, bk, map, ids, w, a, y, dim);
    return (int) cudaGetLastError();
}

// E044: routing fused into the padded gate/up (n_exp 256, k <= 8)
extern "C" int wm_moe_gate_up_route_q6k_p(const void* gate, const void* up, const float* logits, int n_exp, int k, int* ids, float* w,
                                          const float* x, float* a, int ff, int dim, void* s) {
    if (dim != 2048 || n_exp != 256 || k > 8) return 1;
    moe_gate_up_route_p_k<8><<<dim3((ff + 7) / 8, k), 256, 0, (cudaStream_t) s>>>((const uint8_t*) gate, (const uint8_t*) up, logits, k, ids, w, x,
                                                                                   a, ff);
    return (int) cudaGetLastError();
}

// E059: T-row (verify window) variants; ids / w with row stride 8 = k.
extern "C" int wm_moe_gate_up_q6k_pt(const void* gate, const void* up, const int* ids, const float* x, float* a, int ff, int dim, int k, int t, void* s) {
    if (dim != 2048 || k != 8 || t < 1 || t > 8) return 1;
    if (k == 8 && dim == 8 * QK && reg_fits(ff, t)) return gate_up_reg(gate, up, ids, x, a, ff, t, s);
    moe_gate_up_pt_k<8><<<dim3(t * k, (ff + 7) / 8), 256, 0, (cudaStream_t) s>>>((const uint8_t*) gate, (const uint8_t*) up, ids, x, a, ff, k);
    return (int) cudaGetLastError();
}
extern "C" int wm_moe_down_q6k_pt(const void* down, const int* ids, const float* w, const float* a, float* y, int ff, int dim, int k, int t, void* s) {
    if (k != 8 || t < 1 || t > 8) return 1;
    if (k == 8 && ff == 256 && dim % 8 == 0 && reg_fits(dim / 8, t)) return down_reg<false>(down, ids, w, a, y, dim, t, nullptr, nullptr, 0, 0, nullptr, s);
    if (ff == 256)
        moe_down_pt_k<1, 8><<<dim3(t, (dim + 7) / 8), 256, 0, (cudaStream_t) s>>>((const uint8_t*) down, ids, w, a, y, dim);
    else if (ff == 512)
        moe_down_pt_k<2, 8><<<dim3(t, (dim + 7) / 8), 256, 0, (cudaStream_t) s>>>((const uint8_t*) down, ids, w, a, y, dim);
    else
        return 1;
    return (int) cudaGetLastError();
}
// T113: o [t][dim] the shared expert, lg [t][rr] the router's rows (the shared expert's gate at ne)
extern "C" int wm_moe_down_add_q6k_pt(const void* down, const int* ids, const float* w, const float* a, float* y, int ff, int dim, int k, int t, const float* o, const float* lg, int rr, int ne,
                                      float* put, void* s) {
    if (k != 8 || t < 1 || t > 8 || dim % 8 || (ff != 256 && ff != 512)) return 1;
    const dim3 g(t, dim / 8);
    if (k == 8 && ff == 256 && dim % 8 == 0 && reg_fits(dim / 8, t)) return down_reg<true>(down, ids, w, a, y, dim, t, o, lg, rr, ne, put, s);
    if (ff == 256) moe_down_add_k<1, 8><<<g, 256, 0, (cudaStream_t) s>>>((const uint8_t*) down, ids, w, a, y, dim, o, lg, rr, ne, put);
    else moe_down_add_k<2, 8><<<g, 256, 0, (cudaStream_t) s>>>((const uint8_t*) down, ids, w, a, y, dim, o, lg, rr, ne, put);
    return (int) cudaGetLastError();
}
// T124: the expert block of a window as a chain of launches without a graph branch; `WM_MOE_CHAIN=0` keeps the branch. Both return 100 when they do not apply.
static bool moe_chain(int dim, int t) {
    static const bool on = [] { const char* e = getenv("WM_MOE_CHAIN"); return e ? e[0] != '0' : wm_cc() >= 75; }();
    return on && dim == 2048 && t >= 1 && t <= 8;
}
// wr: router rows and the shared gate row, f32 [257][dim]; wg / wu: the shared expert's gate and up, int8 planes [256][dim]
extern "C" int wm_moe_head_win(const float* wr, const void* wg, const void* wu, const float* x, float* lg, float* sa, int* ids, float* w, int* cnt, int dim, int t, void* s) {
    if (!moe_chain(dim, t)) return 100;
#define HEAD(H, P) moe_head_win_k<H, P><<<65, 256, 0, (cudaStream_t) s>>>(wr, (const uint8_t*) wg, (const uint8_t*) wu, x, lg, sa, ids, w, cnt, t)
    if (t == 1) HEAD(1, 1); else if (t == 2) HEAD(2, 1); else if (t == 3) HEAD(3, 1); else if (t == 4) HEAD(4, 1); else if (t <= 6) HEAD(3, 2); else HEAD(4, 2);
#undef HEAD
    return (int) cudaGetLastError();
}
// moe_gate_up_q6k_pt with the shared expert's down (o [t][dim] = sd . sa) on the SMs its whole rows leave free; needs 4 of them
extern "C" int wm_moe_gate_up_sh_q6k_pt(const void* gate, const void* up, const int* ids, const float* x, float* a, int ff, int dim, int t, const void* sd, const float* sa, float* o, void* s) {
    if (!moe_chain(dim, t) || ff != 256 || !reg_fits(ff, t)) return 100;
    const int nb = reg_blocks(ff, t);
    if (wm_sms() - nb < 4) return 100;
    moe_gate_up_reg_k<WPS, true><<<wm_sms(), WPS * 32, 0, (cudaStream_t) s>>>((const uint8_t*) gate, (const uint8_t*) up, ids, x, a, ff, t, nb, (const uint8_t*) sd, sa, o);
    return (int) cudaGetLastError();
}
// AQ5: Q8_0 experts with x in registers, for moe_q8.cu; 100: does not apply (its plain kernels then). `sd`: with the shared expert's down rows; `o` of the second: added
int wm_moe_q8_reg_gate_up(const void* ex, size_t blob, const int* ids, const float* x, float* a, int ff, int dim, int t, const void* sd, const float* sa, float* o, void* s) {
    if (dim != 2048 || !reg_fits(ff, t)) return 100;
    if (!sd) {
        moe_gate_up_q8_reg_k<WPS, false><<<wm_sms(), WPS * 32, 0, (cudaStream_t) s>>>((const uint8_t*) ex, blob, ids, x, a, ff, t, wm_sms(), nullptr, nullptr, nullptr);
        return (int) cudaGetLastError();
    }
    const int nb = reg_blocks(ff, t);
    if (!moe_chain(dim, t) || ff != 256 || wm_sms() - nb < 4) return 100;
    moe_gate_up_q8_reg_k<WPS, true><<<wm_sms(), WPS * 32, 0, (cudaStream_t) s>>>((const uint8_t*) ex, blob, ids, x, a, ff, t, nb, (const uint8_t*) sd, sa, o);
    return (int) cudaGetLastError();
}
int wm_moe_q8_reg_down(const void* ex, size_t blob, const int* ids, const float* w, const float* a, float* y, int ff, int dim, int t, const float* o, const float* lg, int rr, int ne, float* put, void* s) {
    if (ff != 256 || dim % 8 || !reg_fits(dim / 8, t)) return 100;
    if (o) moe_down_q8_reg_k<WPS, true><<<wm_sms(), WPS * 32, 0, (cudaStream_t) s>>>((const uint8_t*) ex, blob, ids, w, a, y, dim, t, o, lg, rr, ne, put);
    else moe_down_q8_reg_k<WPS, false><<<wm_sms(), WPS * 32, 0, (cudaStream_t) s>>>((const uint8_t*) ex, blob, ids, w, a, y, dim, t, nullptr, nullptr, 0, 0, nullptr);
    return (int) cudaGetLastError();
}
// A4: ids / w [t][8] from router logits rows [t][rr] (n_exp = 256)
extern "C" int wm_moe_route_rows(const float* logits, int rr, int n_exp, int k, int* ids, float* w, int t, void* s) {
    if (n_exp != 256 || k > 8) return 1;
    moe_route_rows_k<<<t, 32, 0, (cudaStream_t) s>>>(logits, rr, k, ids, w);
    return (int) cudaGetLastError();
}

// T046: per-device counters of the fused window expert block (9 words, zero between launches); allocated outside graph
// capture by wm_moe_fused_init (window scratch creation).
static unsigned* g_moe_ctr[16] = {};
extern "C" int wm_moe_fused_init() {
    int d = 0;
    cudaGetDevice(&d);
    if (d < 0 || d >= 16) return 1;
    if (!g_moe_ctr[d]) {
        if (cudaMalloc(&g_moe_ctr[d], 16 * sizeof(unsigned))) return 2;
        if (cudaMemset(g_moe_ctr[d], 0, 16 * sizeof(unsigned))) return 3;
        if (cudaDeviceSynchronize()) return 4;
    }
    return 0;
}
template <int NBD>
static int moe_fused_launch(const void* gate, const void* up, const void* down, const float* logits, int rr, int* ids, float* w, const float* x,
                            float* a, float* y, int t, int grid_cap, void* s) {
    int d = 0;
    cudaGetDevice(&d);
    if (d < 0 || d >= 16 || !g_moe_ctr[d]) return 5;
    static int cap[16][3] = {};
    int& c = cap[d][NBD];
    if (!c) {
        int per = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, moe_fused_pt_k<8, NBD>, 256, 0);
        c = wm_sms() * (per > 0 ? per : 1);
    }
    const int items = t * 8 * (NBD * QK / 8) + t * (2048 / 8);
    int g = items < c ? items : c;
    if (grid_cap > 0 && g > grid_cap) g = grid_cap;
    moe_fused_pt_k<8, NBD><<<g, 256, 0, (cudaStream_t) s>>>((const uint8_t*) gate, (const uint8_t*) up, (const uint8_t*) down, logits, rr, ids, w, x, a, y,
                                                             t, g_moe_ctr[d]);
    return (int) cudaGetLastError();
}
// T046: moe_route_rows + moe_gate_up_q6k_pt + moe_down_q6k_pt in one launch (n_exp 256, k 8, dim 2048, ff 256 / 512).
// grid_cap > 0 limits the persistent grid (tests and tuning; 0 = all CTAs the card holds at once).
extern "C" int wm_moe_fused_q6k_pt(const void* gate, const void* up, const void* down, const float* logits, int rr, int n_exp, int k, int* ids, float* w,
                                   const float* x, float* a, float* y, int ff, int dim, int t, int grid_cap, void* s) {
    if (n_exp != 256 || k != 8 || dim != 2048 || t < 1 || t > 8) return 1;
    if (ff == 256) return moe_fused_launch<1>(gate, up, down, logits, rr, ids, w, x, a, y, t, grid_cap, s);
    if (ff == 512) return moe_fused_launch<2>(gate, up, down, logits, rr, ids, w, x, a, y, t, grid_cap, s);
    return 1;
}
