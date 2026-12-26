// NemoChonk (docs/NEMOCHONK.md): products for prompt chunks. A matrix is unpacked once a chunk to f16 in the order the tensor cores take it, then multiplied by many rows.
// f16 holds a BF16 value (8 bits of mantissa) exactly over 28 binades below 2^15: matrices are scaled as a whole, activations by row; products and sums are f32.
#include <cuda_fp16.h>
#include <cstdint>
#include "cc.cuh"

namespace {
#define AT(s) (cudaStream_t) (s)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
#define TC 1
#else
#define TC 0
#endif
__device__ __forceinline__ float bf(float x) {
    const uint32_t b = __float_as_uint(x);
    return __uint_as_float((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
}
__device__ __forceinline__ float pow2(int e) { return e < -126 ? 0.f : __uint_as_float((uint32_t) (min(e, 127) + 127) << 23); }
__device__ __forceinline__ uint32_t two(float a, float b) { return (uint32_t) __half_as_ushort(__float2half_rn(a)) | (uint32_t) __half_as_ushort(__float2half_rn(b)) << 16; }
__device__ __forceinline__ float w12(uint32_t w, uint32_t one) { return __uint_as_float((w & 0x87ff0000u) | one); }
__device__ __forceinline__ float w12(uint32_t a, uint32_t b, uint32_t c, uint32_t one) {
    return __uint_as_float(((a >> 4) & 0x07800000u) | ((c >> 11) & 0x000f0000u) | ((b & 0x40000000u) << 1) | ((b >> 7) & 0x00700000u) | one);
}
// Order of a dense matrix: panels of 16 rows, in them steps of 16 columns, in them 32 lanes with 4 words each. Lane 4 g + q holds rows g and g + 8, columns 2 q, 2 q + 1 of
// the step's first half (words 0, 1) and second half (2, 3). Rows of activations: panels of 8 rows, steps of 16, lanes with 2 words: row g, columns 2 q, 2 q + 1 of each half.
__device__ __forceinline__ size_t wat(int r, int c, int k) {
    return (((size_t) (r / 16) * (k / 16) + c / 16) * 32 + r % 8 * 4 + c % 8 / 2) * 4 + c % 16 / 8 * 2 + r % 16 / 8;
}
__device__ __forceinline__ size_t xat(int t, int c, int k) { return (((size_t) (t / 8) * (k / 16) + c / 16) * 32 + t % 8 * 4 + c % 8 / 2) * 2 + c % 16 / 8; }

// 12-bit groups (kernels/nemo.cu, mv_k) to f16, `top` = the largest scale of the matrix: it becomes 2^14. One warp a row, 16 rows a block.
__global__ void __launch_bounds__(512) unpack_k(const uint4* __restrict__ w, const uint8_t* __restrict__ sc, uint32_t* __restrict__ o, int rows, int k, int top) {
    const int r = blockIdx.x * 16 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const uint4* p = w + (size_t) r * (k / 32) * 3;
    const uint32_t one = 112u << 23;
    for (int g = lane; g < k / 32; g += 32) {
        const int g0 = g - lane, n = min(32, k / 32 - g0);
        uint32_t q[12] = {};
        float d = 0.f;
        if (r < rows) {
            const uint4 v0 = p[3 * g], v1 = p[3 * g + 1], v2 = p[3 * g + 2];
            const uint32_t v[12] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w};
#pragma unroll
            for (int i = 0; i < 12; ++i) q[i] = v[i];
            d = pow2((int) sc[(size_t) r * (k / 32) + g] - top + 14);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float c[4];
            if (j < 6) {
                c[0] = w12(q[2 * j], one), c[1] = w12(q[2 * j] << 16, one), c[2] = w12(q[2 * j + 1], one), c[3] = w12(q[2 * j + 1] << 16, one);
            } else {
                const uint32_t* h = q + 6 * (j - 6);
                c[0] = w12(h[0], h[1], h[2], one), c[1] = w12(h[0] << 16, h[1] << 16, h[2] << 16, one);
                c[2] = w12(h[3], h[4], h[5], one), c[3] = w12(h[3] << 16, h[4] << 16, h[5] << 16, one);
            }
            const int at = 32 * g0 + 4 * (j * n + lane);
            o[wat(r, at, k)] = two(c[0] * d, c[1] * d);
            o[wat(r, at + 2, k)] = two(c[2] * d, c[3] * d);
        }
    }
}
// rows of activations to f16: row t times 2^(14 - its largest exponent), ex[t] = that exponent - 14. Rows t .. up to a multiple of 8 become zero.
__global__ void __launch_bounds__(256) rows_k(const float* __restrict__ x, int ld, uint32_t* __restrict__ o, int* __restrict__ ex, int k, int t) {
    __shared__ uint32_t sh[8];
    const int r = blockIdx.x, l = threadIdx.x;
    if (r >= t) {
        for (int i = l; i < k / 2; i += 256) o[xat(r, 2 * i, k)] = 0;
        if (l == 0) ex[r] = 0;
        return;
    }
    x += (size_t) r * ld;
    uint32_t m = 0;
    for (int i = l; i < k; i += 256) m = max(m, __float_as_uint(x[i]) & 0x7fffffffu);
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, i));
    if ((l & 31) == 0) sh[l >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) m = max(m, sh[i]);
    const int e = m ? (int) (m >> 23) - 127 : 14;
    const float d = pow2(14 - e);
    for (int i = l; i < k / 2; i += 256) o[xat(r, 2 * i, k)] = two(x[2 * i] * d, x[2 * i + 1] * d);
    if (l == 0) ex[r] = e - 14;
}
#if TC
// c [16 rows][8 columns] += a [16][8] b [8][8]; lane 4 g + q: a = (g, 2 q ..), (g + 8, 2 q ..); b = (2 q .., g); c = (g, 2 q), (g, 2 q + 1), (g + 8, 2 q), (g + 8, 2 q + 1)
__device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}
#endif
// y[t][ldy] = W x[t], W in panels of 16 rows, x in panels of 8 activation rows, sums in f32 on the tensor cores.
// SB steps of 16 columns at a time: the next batch is asked for while this one is multiplied, and the threads meet twice a batch instead of once a step (NM57).
template <int SB, int MP, int NP>   // MP panels of 16 rows, NP of 8 activation rows a block; a warp takes 2 by 4, a block MP / 2 * NP / 4 warps
__global__ void mm_k(const uint4* __restrict__ w, const uint2* __restrict__ x, const int* __restrict__ ex, float* __restrict__ y, int ldy, int rows, int k, int t, int wex, int round) {
#if TC
    __shared__ uint4 as[SB][MP * 32];
    __shared__ uint2 bs[SB][NP * 32];
    constexpr int WN = NP / 4, W = MP / 2 * WN, LB = (NP + W - 1) / W;   // activation panels, warps, activation panels a warp loads
    static_assert(MP <= W, "a warp loads one row panel at most");
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, g = lane >> 2, q = lane & 3;
    const int p0 = blockIdx.y * MP, n0 = blockIdx.x * NP, steps = k / 16, pm = wid / WN, pn = wid % WN;
    const bool aw = wid < MP && (p0 + wid) * 16 < rows;
    const uint4* wp = w + (size_t) (p0 + wid) * steps * 32 + lane;
    float c[2][4][4] = {};
    uint4 av[SB]; uint2 bv[SB][LB];
    auto load = [&](int i) {
#pragma unroll
        for (int s = 0; s < SB; ++s) {
            av[s] = aw && i + s < steps ? wp[(size_t) (i + s) * 32] : make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int l = 0; l < LB; ++l) {
                const int n = l * W + wid;
                bv[s][l] = n < NP && (n0 + n) * 8 < t && i + s < steps ? x[((size_t) (n0 + n) * steps + i + s) * 32 + lane] : make_uint2(0, 0);
            }
        }
    };
    load(0);
    for (int i = 0; i < steps; i += SB) {
#pragma unroll
        for (int s = 0; s < SB; ++s) {
            if (id < MP * 32) as[s][id] = av[s];
#pragma unroll
            for (int l = 0; l < LB; ++l)
                if (l * W + wid < NP) bs[s][(l * W + wid) * 32 + lane] = bv[s][l];
        }
        if (i + SB < steps) load(i + SB);
        __syncthreads();
#pragma unroll
        for (int s = 0; s < SB; ++s) {
            uint4 a[2]; uint2 b[4];
#pragma unroll
            for (int m = 0; m < 2; ++m) a[m] = as[s][(2 * pm + m) * 32 + lane];
#pragma unroll
            for (int n = 0; n < 4; ++n) b[n] = bs[s][(4 * pn + n) * 32 + lane];
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int n = 0; n < 4; ++n) mma(c[m][n], a[m].x, a[m].y, b[n].x), mma(c[m][n], a[m].z, a[m].w, b[n].y);
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = (p0 + 2 * pm + m) * 16 + g + (j >> 1) * 8, u = (n0 + 4 * pn + n) * 8 + 2 * q + (j & 1);
                if (r >= rows || u >= t) continue;
                const int e = wex + ex[u];
                const float v = c[m][n][j] * pow2(e / 2) * pow2(e - e / 2);
                y[(size_t) u * ldy + r] = round ? bf(v) : v;
            }
#endif
}
// ---- experts of a chunk. An item is one expert with up to 32 of the rows that chose it. uses [..]: row * 10 + place in the row's routing.
constexpr int LAT = 768, TOP = 10, NT = 32, MR = 128;
struct Item {
    int up, down;    // places of W1 and W2 in the pool (nemo.cu)
    int first, n;    // its part of `uses`
};
// a slot's codes (kernels/nemo.cu): the code whose lowest bit is AT, times d
constexpr uint32_t EM = 0x01c00000u, SG = 0x80000000u;
template <int AT>
__device__ __forceinline__ float code(uint32_t c) {
    const uint32_t a = AT <= 22 ? c << (AT <= 22 ? 22 - AT : 0) : c >> (AT > 22 ? AT - 22 : 0);
    return __uint_as_float((a & EM) | ((c << (28 - AT)) & SG));
}
// row t of x to f16 as rows_k, but one row after the other
__global__ void __launch_bounds__(256) lat_k(const float* __restrict__ x, uint32_t* __restrict__ o, int* __restrict__ ex) {
    __shared__ uint32_t sh[8];
    const int r = blockIdx.x, l = threadIdx.x;
    x += (size_t) r * LAT, o += (size_t) r * LAT / 2;
    uint32_t m = 0;
    for (int i = l; i < LAT; i += 256) m = max(m, __float_as_uint(x[i]) & 0x7fffffffu);
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, i));
    if ((l & 31) == 0) sh[l >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) m = max(m, sh[i]);
    const int e = m ? (int) (m >> 23) - 127 : 14;
    const float d = pow2(14 - e);
    for (int i = l; i < LAT / 2; i += 256) o[i] = two(x[2 * i] * d, x[2 * i + 1] * d);
    if (l == 0) ex[r] = e - 14;
}
// UP: inner values a [use - base][ff] = relu2(W1 x), f16 times 64 (they are at most 256). Else out [uses[i]][768] = W2 a. 128 rows of the matrix by 32 uses a block.
template <bool UP>
__global__ void __launch_bounds__(256) expert_k(const uint8_t* __restrict__ pool, const Item* __restrict__ items, const int* __restrict__ uses, int base, const uint32_t* __restrict__ lat, const int* __restrict__ ex,
                                                uint32_t* __restrict__ a, float* __restrict__ out, int ff) {
#if TC
    __shared__ uint4 as[2][MR / 16 * 32];
    __shared__ uint2 bs[2][NT / 8 * 32];
    __shared__ int top[MR], tw[8][MR / 4], us[NT];
    const Item it = items[blockIdx.y];
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, g = lane >> 2, q = lane & 3, r0 = blockIdx.x * MR, k = UP ? LAT : ff;
    const uint8_t* e = pool + (size_t) ff * (LAT / 2 + LAT / 32) * (UP ? it.up : it.down);
    const uint8_t* sc = e + (size_t) ff * (LAT / 2);
    // the largest scale of each row becomes 2 (more would not fit d below): f16 then holds the codes exactly down to 2^-24 of it
    if (id < NT) us[id] = id < it.n ? uses[it.first + id] : -1;
    if (UP) {
        if (id < MR) {
            int m = 0;
            for (int i = 0; i < LAT / 32; ++i) m = max(m, (int) sc[(size_t) (r0 + id) * (LAT / 32) + i]);
            top[id] = m;
        }
    } else {
        uint32_t m0 = 0, m1 = 0;   // bytes 0, 2 and 1, 3
        for (int i = wid; i < ff / 32; i += 8) {
            const uint32_t v = ((const uint32_t*) (sc + (size_t) i * LAT + r0))[lane], a0 = v & 0x00ff00ffu, a1 = (v >> 8) & 0x00ff00ffu;
            m0 = max(m0 & 0xffffu, a0 & 0xffffu) | max(m0 >> 16, a0 >> 16) << 16;
            m1 = max(m1 & 0xffffu, a1 & 0xffffu) | max(m1 >> 16, a1 >> 16) << 16;
        }
        tw[wid][lane] = (int) (m0 | m1 << 8);
        __syncthreads();
        if (id < MR) {
            int m = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) m = max(m, (tw[i][id >> 2] >> (8 * (id & 3))) & 255);
            top[id] = m;
        }
    }
    __syncthreads();
    const int pm = 2 * (wid >> 1), pn = 2 * (wid & 1);   // the warp: 32 rows by 16 uses
    float c[2][2][4] = {};
    const int u = id >> 3, use = us[u];
    const uint2* xp = (const uint2*) (UP ? lat + (size_t) (max(use, 0) / TOP) * (LAT / 2) : a + (size_t) (it.first - base + u) * (ff / 2)) + (id & 7);
    auto put = [&](int r, int c, float x, float y) {
        ((uint32_t*) &as[c >> 4][(r >> 4) * 32 + (r & 7) * 4 + ((c & 7) >> 1)])[((c & 15) >> 3) * 2 + ((r & 15) >> 3)] = two(x, y);
    };
    for (int s = 0; s < k / 32; ++s) {
        if (UP) {
            const int r = id >> 1, w0 = 2 * (id & 1);
            const uint2 v = *(const uint2*) (e + (size_t) (r0 + r) * (LAT / 2) + s * 16 + 4 * w0);
            const float d = pow2((int) sc[(size_t) (r0 + r) * (LAT / 32) + s] - top[r] + 1) * 0x1p126f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t x = j ? v.y : v.x;
                const int at = 4 * (w0 + j);
                put(r, at, code<0>(x) * d, code<8>(x) * d), put(r, at + 2, code<16>(x) * d, code<24>(x) * d);
                put(r, at + 16, code<4>(x) * d, code<12>(x) * d), put(r, at + 18, code<20>(x) * d, code<28>(x) * d);
            }
        } else {
            const int at = 2 * (id >> 4), w = id & 15, r = (w >> 2) * 32 + (w & 3) * 4;
            const uint32_t* p = (const uint32_t*) (e + (size_t) (s * 32 + at) * (LAT / 2)) + r0 / 8 + w;
            const uint32_t x = p[0], y = p[LAT / 8];
            const uint32_t e0 = *(const uint32_t*) (sc + (size_t) s * LAT + r0 + r), e1 = *(const uint32_t*) (sc + (size_t) s * LAT + r0 + r + 16);
#define ROW(B)                                                                                                                       \
    {                                                                                                                                \
        const float d0 = pow2((int) ((e0 >> (8 * B)) & 255u) - top[r + B] + 1) * 0x1p126f, d1 = pow2((int) ((e1 >> (8 * B)) & 255u) - top[r + 16 + B] + 1) * 0x1p126f; \
        put(r + B, at, code<8 * B>(x) * d0, code<8 * B>(y) * d0), put(r + 16 + B, at, code<8 * B + 4>(x) * d1, code<8 * B + 4>(y) * d1);                                \
    }
            ROW(0) ROW(1) ROW(2) ROW(3)
#undef ROW
        }
        {
            const uint2 low = use >= 0 ? xp[(size_t) s * 8] : make_uint2(0, 0);   // four columns
            const int at = 4 * (id & 7);
            uint32_t* o = (uint32_t*) &bs[at >> 4][(u >> 3) * 32 + (u & 7) * 4 + ((at & 7) >> 1)] + ((at & 15) >> 3);
            o[0] = low.x, o[2] = low.y;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint4 a0 = as[h][pm * 32 + lane], a1 = as[h][(pm + 1) * 32 + lane];
            const uint2 b0 = bs[h][pn * 32 + lane], b1 = bs[h][(pn + 1) * 32 + lane];
            mma(c[0][0], a0.x, a0.y, b0.x), mma(c[0][0], a0.z, a0.w, b0.y), mma(c[0][1], a0.x, a0.y, b1.x), mma(c[0][1], a0.z, a0.w, b1.y);
            mma(c[1][0], a1.x, a1.y, b0.x), mma(c[1][0], a1.z, a1.w, b0.y), mma(c[1][1], a1.x, a1.y, b1.x), mma(c[1][1], a1.z, a1.w, b1.y);
        }
        __syncthreads();
    }
    if (UP) {
        // rows in pairs of neighbours make a word of the output: through shared memory, 32 rows at a time (a lane holds rows g and g + 8)
        float* t = (float*) as;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r = (pm + m) * 16 + g + (j >> 1) * 8, v = (pn + n) * 8 + 2 * q + (j & 1);
                    if (v < it.n) {
                        const int x = top[r] - 127 - 1 + ex[us[v] / TOP];
                        const float z = c[m][n][j] * pow2(x / 2) * pow2(x - x / 2);
                        float i = 0.f;
                        if (z > 0.f) i = bf(16.f * tanhf(z * 0.0625f)), i = bf(i * i);
                        t[(v & 7) * MR + r + (pn >> 1) * 8 * MR] = i * 64.f;
                    }
                }
            __syncthreads();
            // 16 uses (8 of each warp column) by 128 rows are 1024 words, 4 a thread
            for (int i = id; i < 16 * MR / 2; i += 256) {
                const int l = i / (MR / 2), v = (l >> 3) * 16 + n * 8 + (l & 7), r = i % (MR / 2) * 2;
                if (v < it.n) a[((size_t) (it.first - base + v) * ff + r0 + r) / 2] = two(t[l * MR + r], t[l * MR + r + 1]);
            }
            __syncthreads();
        }
    } else {
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r = (pm + m) * 16 + g + (j >> 1) * 8, v = (pn + n) * 8 + 2 * q + (j & 1);
                    if (v < it.n) out[(size_t) us[v] * LAT + r0 + r] = c[m][n][j] * pow2(top[r] - 127 - 1 - 6);
                }
    }
#endif
}
// y[t] = sum over the row's experts, in router order, of w out
__global__ void __launch_bounds__(256) mix_k(const float* __restrict__ out, const float* __restrict__ w, float* __restrict__ y, int t) {
    const int i = blockIdx.x * 256 + threadIdx.x, r = i / LAT;
    if (r >= t) return;
    float v[TOP], s = 0.f;
#pragma unroll
    for (int j = 0; j < TOP; ++j) v[j] = out[(size_t) (r * TOP + j) * LAT + i % LAT];
#pragma unroll
    for (int j = 0; j < TOP; ++j) s = fmaf(v[j], w[r * TOP + j], s);
    y[i] = s;
}
// out [uses[i]][768] = v [i][768], read from page-locked host memory; without v: zero
__global__ void place_k(float* __restrict__ out, const int* __restrict__ uses, const float* __restrict__ v) {
    float* o = out + (size_t) uses[blockIdx.x] * LAT;
    for (int i = threadIdx.x; i < LAT; i += 256) o[i] = v ? v[(size_t) blockIdx.x * LAT + i] : 0.f;
}
// Eight bits a weight: int8 with a scale per 32 weights of a row, for the tensor cores. The byte u = v + 128 is put into the mantissa of an f16: bits 0x6400 | u are
// 1152 + v exactly, and the accumulator starts at -1152 times the sum of the group's activations.
// w: [band of 16 rows][group of 32 columns][lane] 16 bytes. Lane 4 g + q, word j: rows g, g + 8 at column 8 j + 2 q, then both at the next column.
// s: [band][g][group] two bytes, for rows g and g + 8: a float with 5 bits of exponent and 3 of mantissa, (code << 20) + base as f32 bits.
__device__ __forceinline__ float scale8(uint32_t c, uint32_t base) { return __uint_as_float(((c & 255u) << 20) + base); }
#if TC
__device__ __forceinline__ void mma1(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}
#endif
// the upper four bits of each byte with 8 below them: 1152 + v + 0.5 in the f16 trick above, so the accumulator starts at -1152.5 times the activations
__device__ __forceinline__ uint32_t hi4(uint32_t w) { return (w & 0xf0f0f0f0u) | 0x08080808u; }
// y [T][rows] = W x [T][k] for a window: two bands a block, S warps a band. Every 32 activations have their own exponent, which goes into the group's scale.
template <int T, int S, int KM>
__global__ void __launch_bounds__(2 * S * 32) mv8_k(const uint4* __restrict__ w, const uint16_t* __restrict__ s, const float* __restrict__ x, float* __restrict__ y, int rows, int k, uint32_t base, int round) {
#if TC
    __shared__ __align__(16) uint32_t xs[T * KM / 2];
    __shared__ float xe[KM / 32][T], xg[KM / 32][T], red[2 * (S - 1)][32][4];
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, G = k / 32, q = lane & 3;
#pragma unroll
    for (int t = 0; t < T; ++t)
        // four lanes a group with eight values each; k is a multiple of 256, so a warp's eight groups all exist or none does
        for (int g = wid * 8 + (lane >> 2); g < G; g += 2 * S * 8) {
            const float2* p = (const float2*) x + (size_t) t * (k / 2) + g * 16 + q;
            float2 u[4];
            uint32_t m = 0, h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                u[j] = p[4 * j];
                m = max(m, max(__float_as_uint(u[j].x) & 0x7fffffffu, __float_as_uint(u[j].y) & 0x7fffffffu));
            }
            m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
            const uint32_t up = min(268u - (m >> 23), 254u);   // the largest to 2^14 .. 2^15
            const float d = __uint_as_float(up << 23);
            float v = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                h[j] = two(u[j].x * d, u[j].y * d);
                v += __half2float(__ushort_as_half((unsigned short) h[j])) + __half2float(__ushort_as_half((unsigned short) (h[j] >> 16)));
            }
            *(uint4*) &xs[t * (k / 2) + g * 16 + q * 4] = make_uint4(h[0], h[1], h[2], h[3]);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if (q == 0) xe[g][t] = pow2(127 - (int) up), xg[g][t] = -1152.f * v;
        }
    __syncthreads();
    const int band = blockIdx.x * 2 + wid / S, part = wid % S, g = lane >> 2;
    float o[4] = {};
    if (band * 16 < rows) {
        const int from = part * (G / S), to = from + G / S, t0 = min(2 * q, T - 1), t1 = min(2 * q + 1, T - 1);
        const uint4* wp = w + (size_t) band * G * 32 + lane;
        const uint16_t* sp = s + (size_t) band * 8 * G + g * G;
        const uint32_t* xp = xs + (g < T ? g : 0) * (k / 2) + q * 4;
        uint4 wn[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) wn[i] = wp[(size_t) (from + i) * 32];
        uint2 sn = *(const uint2*) (sp + from);
        for (int c = from; c < to; c += 4) {
            uint4 wc[4];
            const uint2 sc = sn;
#pragma unroll
            for (int i = 0; i < 4; ++i) wc[i] = wn[i];
            if (c + 4 < to) {
#pragma unroll
                for (int i = 0; i < 4; ++i) wn[i] = wp[(size_t) (c + 4 + i) * 32];
                sn = *(const uint2*) (sp + c + 4);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint4 b = make_uint4(0, 0, 0, 0);
                if (g < T) b = *(const uint4*) (xp + (c + i) * 16);
                const uint32_t v[4] = {wc[i].x, wc[i].y, wc[i].z, wc[i].w}, bb[4] = {b.x, b.y, b.z, b.w};
                float a[4];
                a[0] = a[2] = xg[c + i][t0], a[1] = a[3] = xg[c + i][t1];
#pragma unroll
                for (int j = 0; j < 4; ++j) mma1(a, (v[j] & 0x00ff00ffu) | 0x64006400u, ((v[j] >> 8) & 0x00ff00ffu) | 0x64006400u, bb[j]);
                const uint32_t h = (i < 2 ? sc.x : sc.y) >> (16 * (i & 1));
                const float s0 = scale8(h, base), s1 = scale8(h >> 8, base), f0 = xe[c + i][t0], f1 = xe[c + i][t1];
                o[0] = fmaf(a[0] * s0, f0, o[0]), o[1] = fmaf(a[1] * s0, f1, o[1]), o[2] = fmaf(a[2] * s1, f0, o[2]), o[3] = fmaf(a[3] * s1, f1, o[3]);
            }
        }
    }
    if (part)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[wid / S * (S - 1) + part - 1][lane][i] = o[i];
    __syncthreads();
    if (part) return;
#pragma unroll
    for (int p = 0; p < S - 1; ++p)
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] += red[wid / S * (S - 1) + p][lane][i];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = 2 * q + (i & 1), r = band * 16 + g + (i >> 1) * 8;
        if (t < T && r < rows) y[(size_t) t * rows + r] = round ? bf(o[i]) : o[i];
    }
#endif
}
// For more rows than fit `mv8_k`'s shared memory (NM50): their activations are put in order once, in VRAM, and one read of the matrix serves P panels of eight rows. Same sums in
// the same order as `mv8_k`, so the same bits. o: [panel][group][row of the panel][q] 16 bytes, e: [panel][group][q] 1 / scale of rows 2 q, 2 q + 1 and their starts: -zero times their sums.
// sq, if any: [panel][group][q] sums of their squares.
__global__ void __launch_bounds__(256) prep8_k(const float* __restrict__ x, uint4* __restrict__ o, float* __restrict__ e, float* __restrict__ sq, float zero, int k, int t) {
    const int r = blockIdx.x, G = k / 32, q = threadIdx.x & 3, p = r / 8, i = r % 8;
    for (int g = threadIdx.x >> 2; g < G; g += 64) {
        uint4* to = o + ((size_t) (p * G + g) * 8 + i) * 4 + q;
        float* ex = e + ((size_t) (p * G + g) * 4 + (i >> 1)) * 4 + (i & 1);
        if (r >= t) {
            *to = make_uint4(0, 0, 0, 0);
            if (q == 0) ex[0] = ex[2] = 0.f;
            if (q == 0 && sq) sq[(size_t) (p * G + g) * 8 + i] = 0.f;
            continue;
        }
        const float2* v = (const float2*) x + (size_t) r * (k / 2) + g * 16 + q;
        float2 u[4];
        uint32_t m = 0, h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            u[j] = v[4 * j];
            m = max(m, max(__float_as_uint(u[j].x) & 0x7fffffffu, __float_as_uint(u[j].y) & 0x7fffffffu));
        }
        m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
        const uint32_t up = min(268u - (m >> 23), 254u);
        const float d = __uint_as_float(up << 23);
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            h[j] = two(u[j].x * d, u[j].y * d);
            s += __half2float(__ushort_as_half((unsigned short) h[j])) + __half2float(__ushort_as_half((unsigned short) (h[j] >> 16)));
        }
        *to = make_uint4(h[0], h[1], h[2], h[3]);
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        if (q == 0) ex[0] = pow2(127 - (int) up), ex[2] = -zero * s;
        if (!sq) continue;
        s = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) s = fmaf(u[j].x, u[j].x, fmaf(u[j].y, u[j].y, s));
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        if (q == 0) sq[(size_t) (p * G + g) * 8 + i] = s;
    }
}
template <int P, int S>
__global__ void __launch_bounds__(2 * S * 32) mv8w_k(const uint4* __restrict__ w, const uint16_t* __restrict__ s, const uint4* __restrict__ x, const float4* __restrict__ e, float* __restrict__ y, int rows, int k, int t, uint32_t base, int round) {
#if TC
    __shared__ float red[2 * (S - 1)][32][P * 4];
    constexpr int A = 4;   // groups asked for ahead
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, G = k / 32, q = lane & 3, band = blockIdx.x * 2 + wid / S, part = wid % S, g = lane >> 2;
    float o[P][4] = {};
    if (band * 16 < rows) {
        const int from = part * (G / S), to = from + G / S;
        const uint4* wp = w + (size_t) band * G * 32 + lane;
        const uint16_t* sp = s + (size_t) band * 8 * G + g * G;
        uint4 wn[A], xn[P][A];
        float4 en[P][A];
        uint2 sn = *(const uint2*) (sp + from);
        auto ask = [&](int c) {
#pragma unroll
            for (int i = 0; i < A; ++i) {
                wn[i] = wp[(size_t) (c + i) * 32];
#pragma unroll
                for (int p = 0; p < P; ++p) xn[p][i] = x[(size_t) (p * G + c + i) * 32 + lane], en[p][i] = e[(size_t) (p * G + c + i) * 4 + q];
            }
        };
        ask(from);
        for (int c = from; c < to; c += A) {
            uint4 wc[A], xc[P][A];
            float4 ec[P][A];
            const uint2 sc = sn;
#pragma unroll
            for (int i = 0; i < A; ++i) {
                wc[i] = wn[i];
#pragma unroll
                for (int p = 0; p < P; ++p) xc[p][i] = xn[p][i], ec[p][i] = en[p][i];
            }
            if (c + A < to) ask(c + A), sn = *(const uint2*) (sp + c + A);
#pragma unroll
            for (int i = 0; i < A; ++i) {
                const uint32_t v[4] = {wc[i].x, wc[i].y, wc[i].z, wc[i].w}, h = (i < 2 ? sc.x : sc.y) >> (16 * (i & 1));
                const float s0 = scale8(h, base), s1 = scale8(h >> 8, base);
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    const uint32_t b[4] = {xc[p][i].x, xc[p][i].y, xc[p][i].z, xc[p][i].w};
                    const float4 f = ec[p][i];
                    float a[4] = {f.z, f.w, f.z, f.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) mma1(a, (v[j] & 0x00ff00ffu) | 0x64006400u, ((v[j] >> 8) & 0x00ff00ffu) | 0x64006400u, b[j]);
                    o[p][0] = fmaf(a[0] * s0, f.x, o[p][0]), o[p][1] = fmaf(a[1] * s0, f.y, o[p][1]), o[p][2] = fmaf(a[2] * s1, f.x, o[p][2]), o[p][3] = fmaf(a[3] * s1, f.y, o[p][3]);
                }
            }
        }
    }
    if (part)
#pragma unroll
        for (int i = 0; i < P * 4; ++i) red[wid / S * (S - 1) + part - 1][lane][i] = o[i >> 2][i & 3];
    __syncthreads();
    if (part) return;
#pragma unroll
    for (int p = 0; p < S - 1; ++p)
#pragma unroll
        for (int i = 0; i < P * 4; ++i) o[i >> 2][i & 3] += red[wid / S * (S - 1) + p][lane][i];
#pragma unroll
    for (int i = 0; i < P * 4; ++i) {
        const int u = (i >> 2) * 8 + 2 * q + (i & 1), r = band * 16 + g + ((i >> 1) & 1) * 8;
        if (u < t && r < rows) y[(size_t) u * rows + r] = round ? bf(o[i >> 2][i & 3]) : o[i >> 2][i & 3];
    }
#endif
}
// The output layer in two passes (NM36): the 8-bit matrix lies there as two planes, the upper four bits of every byte and the lower four. This kernel is `mv8_k` on the upper
// plane alone, half the bytes: v = 16 hi + lo - 128 counts as 16 hi + 7.5 - 128. What is missing, sum (lo - 7.5) x scale, behaves like noise with the deviation
// sqrt(16^2 / 12 sum over groups of scale^2 |x|^2) (measured on the model: at most 5.7 of those in 67 million values); wide = SIGMAS of them. most[t] = the largest
// y - wide of the row, as a sortable integer: only values with y + wide >= most can be the largest, and `refine_k` computes those exactly.
// Planes: [band][group][lane] 8 bytes; a byte of the first word holds word 0's nibble (high) and word 1's (low) of `mv8_k`'s layout, of the second words 2 and 3.
constexpr float SIGMAS = 10.f;
__device__ __forceinline__ int sortable(float v) { const int b = __float_as_int(v); return b < 0 ? b ^ 0x7fffffff : b; }
template <int T>
__global__ void __launch_bounds__(256) mv4_k(const uint2* __restrict__ w, const uint16_t* __restrict__ s, const float* __restrict__ x, float* __restrict__ y, float* __restrict__ wide, int* most, int* low, int rows, uint32_t base) {
#if TC
    constexpr int S = 4, KM = 3072, k = KM;
    __shared__ __align__(16) uint32_t xs[T * KM / 2];
    __shared__ float xe[KM / 32][T], xg[KM / 32][T], en[KM / 32][T], red[2 * (S - 1)][32][8];
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, G = k / 32, q = lane & 3;
#pragma unroll
    for (int t = 0; t < T; ++t)
        // four lanes a group with eight values each; k is a multiple of 256, so a warp's eight groups all exist or none does
        for (int g = wid * 8 + (lane >> 2); g < G; g += 2 * S * 8) {
            const float2* p = (const float2*) x + (size_t) t * (k / 2) + g * 16 + q;
            float2 u[4];
            uint32_t m = 0, h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                u[j] = p[4 * j];
                m = max(m, max(__float_as_uint(u[j].x) & 0x7fffffffu, __float_as_uint(u[j].y) & 0x7fffffffu));
            }
            m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
            const uint32_t up = min(268u - (m >> 23), 254u);   // the largest to 2^14 .. 2^15
            const float d = __uint_as_float(up << 23);
            float v = 0.f, n2 = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) n2 = fmaf(u[j].x, u[j].x, fmaf(u[j].y, u[j].y, n2));
            n2 += __shfl_xor_sync(0xffffffffu, n2, 1);
            n2 += __shfl_xor_sync(0xffffffffu, n2, 2);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                h[j] = two(u[j].x * d, u[j].y * d);
                v += __half2float(__ushort_as_half((unsigned short) h[j])) + __half2float(__ushort_as_half((unsigned short) (h[j] >> 16)));
            }
            *(uint4*) &xs[t * (k / 2) + g * 16 + q * 4] = make_uint4(h[0], h[1], h[2], h[3]);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if (q == 0) xe[g][t] = pow2(127 - (int) up), xg[g][t] = -1152.5f * v, en[g][t] = n2;
        }
    __syncthreads();
    const int band = blockIdx.x * 2 + wid / S, part = wid % S, g = lane >> 2;
    float o[8] = {};   // four sums, four variances
    if (band * 16 < rows) {
        const int from = part * (G / S), to = from + G / S, t0 = min(2 * q, T - 1), t1 = min(2 * q + 1, T - 1);
        const uint2* wp = w + (size_t) band * G * 32 + lane;
        const uint16_t* sp = s + (size_t) band * 8 * G + g * G;
        const uint32_t* xp = xs + (g < T ? g : 0) * (k / 2) + q * 4;
        uint2 wn[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) wn[i] = wp[(size_t) (from + i) * 32];
        uint2 sn = *(const uint2*) (sp + from);
        for (int c = from; c < to; c += 4) {
            uint2 wc[4];
            const uint2 sc = sn;
#pragma unroll
            for (int i = 0; i < 4; ++i) wc[i] = wn[i];
            if (c + 4 < to) {
#pragma unroll
                for (int i = 0; i < 4; ++i) wn[i] = wp[(size_t) (c + 4 + i) * 32];
                sn = *(const uint2*) (sp + c + 4);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint4 b = make_uint4(0, 0, 0, 0);
                if (g < T) b = *(const uint4*) (xp + (c + i) * 16);
                const uint32_t v[4] = {hi4(wc[i].x), hi4(wc[i].x << 4), hi4(wc[i].y), hi4(wc[i].y << 4)}, bb[4] = {b.x, b.y, b.z, b.w};
                float a[4];
                a[0] = a[2] = xg[c + i][t0], a[1] = a[3] = xg[c + i][t1];
#pragma unroll
                for (int j = 0; j < 4; ++j) mma1(a, (v[j] & 0x00ff00ffu) | 0x64006400u, ((v[j] >> 8) & 0x00ff00ffu) | 0x64006400u, bb[j]);
                const uint32_t h = (i < 2 ? sc.x : sc.y) >> (16 * (i & 1));
                const float s0 = scale8(h, base), s1 = scale8(h >> 8, base), f0 = xe[c + i][t0], f1 = xe[c + i][t1];
                o[0] = fmaf(a[0] * s0, f0, o[0]), o[1] = fmaf(a[1] * s0, f1, o[1]), o[2] = fmaf(a[2] * s1, f0, o[2]), o[3] = fmaf(a[3] * s1, f1, o[3]);
                const float e0 = en[c + i][t0], e1 = en[c + i][t1], q0 = s0 * s0, q1 = s1 * s1;
                o[4] = fmaf(q0, e0, o[4]), o[5] = fmaf(q0, e1, o[5]), o[6] = fmaf(q1, e0, o[6]), o[7] = fmaf(q1, e1, o[7]);
            }
        }
    }
    if (part)
#pragma unroll
        for (int i = 0; i < 8; ++i) red[wid / S * (S - 1) + part - 1][lane][i] = o[i];
    __syncthreads();
    if (part) return;
#pragma unroll
    for (int p = 0; p < S - 1; ++p)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] += red[wid / S * (S - 1) + p][lane][i];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = 2 * q + (i & 1), r = band * 16 + g + (i >> 1) * 8;
        if (t >= T || r >= rows) o[i] = -INFINITY;
        else {
            const float d = SIGMAS * 4.6188f * sqrtf(o[4 + i]);
            y[(size_t) t * rows + r] = o[i], wide[(size_t) t * rows + r] = d;
            o[i] -= d;
        }
    }
    // lanes q hold rows t = 2 q and 2 q + 1
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float m = fmaxf(o[i], o[i + 2]);
#pragma unroll
        for (int f = 4; f < 32; f <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, f));
        if (g == 0 && 2 * q + i < T) {
            // for the largest only, or for the k largest: `kth_k` finds their bar among the blocks' largest
            if (low) low[(2 * q + i) * gridDim.x + blockIdx.x] = sortable(m);
            else atomicMax(most + 2 * q + i, sortable(m));
        }
    }
#endif
}
// `mv4_k` for five to eight rows, as `mv8w_k` is `mv8_k` for many: the same bits.
__global__ void __launch_bounds__(256) mv4w_k(const uint2* __restrict__ w, const uint16_t* __restrict__ s, const uint4* __restrict__ x, const float4* __restrict__ e, const float2* __restrict__ sq, float* __restrict__ y, float* __restrict__ wide,
                                              int* most, int* low, int rows, int T, uint32_t base) {
#if TC
    constexpr int S = 4, A = 4, G = 3072 / 32;
    __shared__ float red[2 * (S - 1)][32][8];
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, q = lane & 3, band = blockIdx.x * 2 + wid / S, part = wid % S, g = lane >> 2;
    float o[8] = {};
    if (band * 16 < rows) {
        const int from = part * (G / S), to = from + G / S;
        const uint2* wp = w + (size_t) band * G * 32 + lane;
        const uint16_t* sp = s + (size_t) band * 8 * G + g * G;
        uint2 wn[A], sn = *(const uint2*) (sp + from);
        uint4 xn[A];
        float4 en[A];
        float2 qn[A];
        auto ask = [&](int c) {
#pragma unroll
            for (int i = 0; i < A; ++i) wn[i] = wp[(size_t) (c + i) * 32], xn[i] = x[(size_t) (c + i) * 32 + lane], en[i] = e[(c + i) * 4 + q], qn[i] = sq[(c + i) * 4 + q];
        };
        ask(from);
        for (int c = from; c < to; c += A) {
            uint2 wc[A];
            uint4 xc[A];
            float4 ec[A];
            float2 qc[A];
            const uint2 sc = sn;
#pragma unroll
            for (int i = 0; i < A; ++i) wc[i] = wn[i], xc[i] = xn[i], ec[i] = en[i], qc[i] = qn[i];
            if (c + A < to) ask(c + A), sn = *(const uint2*) (sp + c + A);
#pragma unroll
            for (int i = 0; i < A; ++i) {
                const uint32_t v[4] = {hi4(wc[i].x), hi4(wc[i].x << 4), hi4(wc[i].y), hi4(wc[i].y << 4)}, b[4] = {xc[i].x, xc[i].y, xc[i].z, xc[i].w}, h = (i < 2 ? sc.x : sc.y) >> (16 * (i & 1));
                float a[4] = {ec[i].z, ec[i].w, ec[i].z, ec[i].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) mma1(a, (v[j] & 0x00ff00ffu) | 0x64006400u, ((v[j] >> 8) & 0x00ff00ffu) | 0x64006400u, b[j]);
                const float s0 = scale8(h, base), s1 = scale8(h >> 8, base), f0 = ec[i].x, f1 = ec[i].y;
                o[0] = fmaf(a[0] * s0, f0, o[0]), o[1] = fmaf(a[1] * s0, f1, o[1]), o[2] = fmaf(a[2] * s1, f0, o[2]), o[3] = fmaf(a[3] * s1, f1, o[3]);
                const float e0 = qc[i].x, e1 = qc[i].y, q0 = s0 * s0, q1 = s1 * s1;
                o[4] = fmaf(q0, e0, o[4]), o[5] = fmaf(q0, e1, o[5]), o[6] = fmaf(q1, e0, o[6]), o[7] = fmaf(q1, e1, o[7]);
            }
        }
    }
    if (part)
#pragma unroll
        for (int i = 0; i < 8; ++i) red[wid / S * (S - 1) + part - 1][lane][i] = o[i];
    __syncthreads();
    if (part) return;
#pragma unroll
    for (int p = 0; p < S - 1; ++p)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] += red[wid / S * (S - 1) + p][lane][i];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = 2 * q + (i & 1), r = band * 16 + g + (i >> 1) * 8;
        if (t >= T || r >= rows) o[i] = -INFINITY;
        else {
            const float d = SIGMAS * 4.6188f * sqrtf(o[4 + i]);
            y[(size_t) t * rows + r] = o[i], wide[(size_t) t * rows + r] = d;
            o[i] -= d;
        }
    }
    // lanes q hold rows t = 2 q and 2 q + 1
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float m = fmaxf(o[i], o[i + 2]);
#pragma unroll
        for (int f = 4; f < 32; f <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, f));
        if (g == 0 && 2 * q + i < T) {
            // for the largest only, or for the k largest: `kth_k` finds their bar among the blocks' largest
            if (low) low[(2 * q + i) * gridDim.x + blockIdx.x] = sortable(m);
            else atomicMax(most + 2 * q + i, sortable(m));
        }
    }
#endif
}
// The values that can still be the largest (or, with `all`, every one), exactly as the whole 8 bits have them. A block looks after 128 rows of the matrix.
// Row blockIdx.x: most = the K-th largest of `n` values, to 2^-13 of it from below. They are lower bounds of different logits, so at least K logits reach it.
constexpr int BARS = 4096;
__global__ void __launch_bounds__(256) kth_k(const int* __restrict__ low, int n, int K, int* __restrict__ most) {
    __shared__ uint32_t v[BARS];
    __shared__ int part[8];
    const int id = threadIdx.x;
    for (int i = id; i < n; i += 256) v[i] = (uint32_t) low[blockIdx.x * n + i] ^ 0x80000000u;
    __syncthreads();
    uint32_t cur = 0;
    for (int bit = 31; bit >= 10; --bit) {
        const uint32_t c = cur | 1u << bit;
        int m = 0;
        for (int i = id; i < n; i += 256) m += v[i] >= c;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m += __shfl_xor_sync(0xffffffffu, m, o);
        if ((id & 31) == 0) part[id >> 5] = m;
        __syncthreads();
        m = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) m += part[i];
        if (m >= K) cur = c;
        __syncthreads();
    }
    if (id == 0) most[blockIdx.x] = (int) (cur ^ 0x80000000u);
}
__global__ void __launch_bounds__(256) refine_k(const uint2* __restrict__ lo, const uint16_t* __restrict__ s, const float* __restrict__ x, float* __restrict__ y, const float* __restrict__ wide,
                                                const int* __restrict__ most, int rows, int T, uint32_t base, int all) {
    constexpr int k = 3072, G = k / 32;
    __shared__ int list[1024], n;
    __shared__ float part[8];
    const int id = threadIdx.x;
    if (id == 0) n = 0;
    __syncthreads();
    for (int i = id; i < 128 * T; i += 256) {
        const int t = i >> 7, r = blockIdx.x * 128 + (i & 127);
        if (r >= rows) continue;
        const size_t at = (size_t) t * rows + r;
        if (all || sortable(y[at] + wide[at]) >= most[t]) list[atomicAdd(&n, 1)] = i;
    }
    __syncthreads();
    const int todo = n;
    __syncthreads();
    for (int a = 0; a < todo; ++a) {
        const int t = list[a] >> 7, r = blockIdx.x * 128 + (list[a] & 127), band = r / 16, g = r % 8, up = r % 16 / 8;
        float v = 0.f;
        for (int i = id; i < G * 4; i += 256) {
            const int c = i >> 2, q = i & 3;
            const uint2 u = lo[((size_t) band * G + c) * 32 + 4 * g + q];
            const uint32_t w[4] = {u.x >> 4, u.x, u.y >> 4, u.y};
            float d = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 p = *(const float2*) (x + (size_t) t * k + c * 32 + 8 * j + 2 * q);
                const uint32_t b = w[j] >> (8 * up);
                d = fmaf((float) (int) (b & 15u) - 7.5f, p.x, fmaf((float) (int) (b >> 16 & 15u) - 7.5f, p.y, d));
            }
            v = fmaf(d, scale8(s[(size_t) band * 8 * G + g * G + c] >> (8 * up), base), v);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if ((id & 31) == 0) part[id >> 5] = v;
        __syncthreads();
        if (id == 0) {
            for (int i = 1; i < 8; ++i) v += part[i];
            y[(size_t) t * rows + r] += v;
        }
        __syncthreads();
    }
}
// 8 bits to the dense order, times 2^-wex. Exact: seven bits of value times four of scale fit f16's eleven. A block a band.
__global__ void __launch_bounds__(256) unpack8_k(const uint4* __restrict__ w, const uint16_t* __restrict__ s, uint32_t* __restrict__ o, int k, uint32_t base, int wex) {
    const int band = blockIdx.x, lane = threadIdx.x & 31, G = k / 32;
    const float d = pow2(-wex);
    for (int c = threadIdx.x >> 5; c < G; c += 8) {
        const uint4 u = w[((size_t) band * G + c) * 32 + lane];
        const uint32_t v[4] = {u.x, u.y, u.z, u.w}, h = s[(size_t) band * 8 * G + (lane >> 2) * G + c];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const float f = scale8(h >> (8 * hi), base) * d;
                const uint32_t b = v[j] >> (8 * hi);
                o[(((size_t) band * 2 * G + 2 * c + j / 2) * 32 + lane) * 4 + j % 2 * 2 + hi] = two((float) ((int) (b & 255u) - 128) * f, (float) ((int) (b >> 16 & 255u) - 128) * f);
            }
    }
}
inline int blocks(int n, int b) { return (n + b - 1) / b; }
// ---- DSA's index scores and the choice of the keys (nemo.cu has the forms for cards without tensor cores)
constexpr int IH = 4, ID = 128;
// a float's bits as an unsigned key in the same order (-0 counts as 0)
__device__ __forceinline__ uint32_t okey(float x) {
    const uint32_t b = __float_as_uint(x + 0.f);
    return b ^ ((uint32_t) ((int32_t) b >> 31) | 0x80000000u);
}
// The index scores of 32 rows on the tensor cores (NM55). Keys and queries hold BF16 values, which fit f16 once scaled: the sums are of exact products, as iscore_k's.
// A dot product does not care about the order of its columns: lane 4 g + q takes the columns 32 q .. 32 q + 31 of its keys, 2 of them a step, so it reads whole uint4s.
// q [32][IH][128] to f16, each query by its power of two: o[query / 8][step][lane], the lane's (32 q + 2 step, g), (.. + 1, g)
__global__ void __launch_bounds__(128) qrows_k(const float* __restrict__ q, uint32_t* __restrict__ o, int* __restrict__ ex) {
    __shared__ float sh[4];
    const int r = blockIdx.x, l = threadIdx.x;
    float v = q[(size_t) r * ID + l], m = fabsf(v);
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, i));
    if ((l & 31) == 0) sh[l >> 5] = m;
    __syncthreads();
    m = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
    const int e = m > 0.f ? (int) (__float_as_uint(m) >> 23) - 127 : 0;
    v *= pow2(14 - e);
    const float n = __shfl_xor_sync(0xffffffffu, v, 1);
    if (l & 1) return;
    const uint32_t h = (uint32_t) __half_as_ushort(__float2half_rn(v)) | (uint32_t) __half_as_ushort(__float2half_rn(n)) << 16;
    o[((size_t) (r >> 3) * 16 + ((l & 31) >> 1)) * 32 + (l >> 5) + (r & 7) * 4] = h;
    if (l == 0) ex[r] = e - 14;
}
// two BF16 values to f16 times 2^KS; below 2^-(14 + KS) they become 0; the caller vouches for |v| < 2^(16 - KS)
constexpr int KS = 11;
__device__ __forceinline__ uint32_t keys2(uint32_t w) {
    constexpr uint32_t H = 0x80008000u, B = (uint32_t) (127 - 15 - KS) << 7;
    const uint32_t r = (w | H) - (B | B << 16), g = r & H;
    return ((r & (g - (g >> 15))) << 3) | (w & H);
}
// M: tiles of two rows; SP: panels of 16 keys a warp
template <int M, int SP>
__global__ void __launch_bounds__(256) iscore_tc_k(const uint32_t* __restrict__ q, const int* __restrict__ ex, const float* __restrict__ w, const uint16_t* __restrict__ keys, float* __restrict__ score, int stride, const int* __restrict__ at, int rows) {
#if TC
    __shared__ __align__(16) uint32_t qs[M * 16 * 32];
    __shared__ float ws[M * 8];
    const int n = *at + rows, id = threadIdx.x, lane = id & 31, g = lane >> 2, c4 = lane & 3;
    const int first = blockIdx.x * (256 / 32) * SP * 16;
    if (first >= n) return;
    for (int i = id; i < M * 16 * 32 / 4; i += 256) ((uint4*) qs)[i] = ((const uint4*) q)[i];
    if (id < M * 8) ws[id] = id >= rows * IH ? 0.f : w[id] * 0.044194173824159216f * pow2(ex[id] - KS);
    __syncthreads();
#pragma unroll 1
    for (int p = 0; p < SP; ++p) {
        const int k0 = first + ((id >> 5) * SP + p) * 16;
        if (k0 >= n) return;
        const uint4 *a0 = (const uint4*) (keys + (size_t) (k0 + g) * ID + c4 * 32), *a1 = a0 + ID;   // 8 keys on: 8 * ID * 2 bytes = ID uint4s
        const uint4 u[4] = {a0[0], a0[1], a0[2], a0[3]}, v[4] = {a1[0], a1[1], a1[2], a1[3]};
        float c[M][4] = {};
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const uint4 x = u[s >> 2], y = v[s >> 2];
            const uint32_t a = keys2((s & 3) == 0 ? x.x : (s & 3) == 1 ? x.y : (s & 3) == 2 ? x.z : x.w), b = keys2((s & 3) == 0 ? y.x : (s & 3) == 1 ? y.y : (s & 3) == 2 ? y.z : y.w);
#pragma unroll
            for (int m = 0; m < M; ++m) mma(c[m], a, b, qs[(m * 16 + s) * 32 + (c4 + g * 4)]);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {   // two rows a tile, their heads in lanes q = 0, 1 and 2, 3
            const float w0 = ws[m * 8 + 2 * c4], w1 = ws[m * 8 + 2 * c4 + 1];
            float s0 = w0 * fmaxf(c[m][0], 0.f) + w1 * fmaxf(c[m][1], 0.f), s1 = w0 * fmaxf(c[m][2], 0.f) + w1 * fmaxf(c[m][3], 0.f);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1), s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            const int t = 2 * m + (c4 >> 1);
            if (!(c4 & 1) && t < rows) {
                float* o = score + (size_t) t * stride + k0 + g;
                if (k0 + g < n) o[0] = s0;
                if (k0 + g + 8 < n) o[8] = s1;
            }
        }
    }
#endif
}
// As select_k (NM56), in three rounds over the scores instead of six: 4,096 classes by a score's upper 12 bits, then those of the class the k-th is in, exactly, then the output.
constexpr int SC = 4096;
__global__ void __launch_bounds__(1024) select3_k(const float* __restrict__ score, int stride, int* __restrict__ sel, const int* __restrict__ at, int k) {
    const int pos = *at;
    __shared__ uint32_t hist[SC], pre, rem, some, sub[256];
    __shared__ int cnt[32], wide;
    __shared__ uint32_t best[32];
    const int t = blockIdx.x, n = pos + t + 1, id = threadIdx.x, lane = id & 31, wid = id >> 5;
    const float* s = score + (size_t) t * stride;
    if (n <= k) {
        for (int i = id; i < n; i += 1024) sel[(size_t) t * k + i] = i;
        return;
    }
    for (int i = id; i < SC; i += 1024) hist[i] = 0;
    __syncthreads();
    for (int i = id; i < (n + 3) / 4; i += 1024) {
        const float4 v = ((const float4*) s)[i];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (i * 4 + j < n) atomicAdd(&hist[okey(j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w) >> 20], 1u);
    }
    __syncthreads();
    // from the top: sums of 128 classes a warp, then inside the one
    {
        uint32_t m = 0;
        for (int i = lane; i < 128; i += 32) m += hist[(31 - wid) * 128 + i];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m += __shfl_xor_sync(0xffffffffu, m, o);
        if (lane == 0) best[wid] = m;
    }
    __syncthreads();
    if (id == 0) {
        uint32_t r = k; int g = 0;
        while (g < 31 && best[g] < r) r -= best[g++];
        int b = (31 - g) * 128 + 127;
        while (b > 0 && hist[b] < r) r -= hist[b--];
        pre = b, rem = r, some = 0, wide = hist[b] > SC;
    }
    __syncthreads();
    const uint32_t cls = pre;
    uint32_t th = cls << 20;
    if (!wide) {   // the class's scores, kept in `hist`
        for (int i = id; i < (n + 3) / 4; i += 1024) {
            const float4 v = ((const float4*) s)[i];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t o = okey(j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w);
                if (o >> 20 == cls && i * 4 + j < n) hist[atomicAdd(&some, 1u)] = o;
            }
        }
        __syncthreads();
    }
    const int m = some;
    for (int sh = 12; sh >= -4; sh -= 8) {
        if (id < 256) sub[id] = 0;
        __syncthreads();
        const int lo8 = max(sh, 0), bits = sh < 0 ? 15 : 255;   // 8, 8 and 4 bits
        const uint32_t up = sh == 12 ? ~0u << 20 : sh == 4 ? ~0u << 12 : ~0u << 4;
        if (!wide) {
            for (int i = id; i < m; i += 1024) if ((hist[i] & up) == th) atomicAdd(&sub[(hist[i] >> lo8) & bits], 1u);
        } else
            for (int i = id; i < n; i += 1024) { const uint32_t o = okey(s[i]); if ((o & up) == th) atomicAdd(&sub[(o >> lo8) & bits], 1u); }
        __syncthreads();
        if (id == 0) {
            int b = bits;
            while (b > 0 && sub[b] < rem) rem -= sub[b--];
            pre = th | (uint32_t) b << lo8;
        }
        __syncthreads();
        th = pre;
        __syncthreads();
    }
    // above the threshold: all; at it: the first `rem`. Warp w takes the w-th run of positions, 32 of them at a time, so the output is in order.
    const int run = ((n + 1023) / 1024) * 32, a = min(n, wid * run), z = min(n, a + run), left = (int) rem;
    int eq = 0, over = 0;
    for (int i = a + lane; i < z; i += 32) { const uint32_t v = okey(s[i]); over += v > th, eq += v == th; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) over += __shfl_xor_sync(0xffffffffu, over, o), eq += __shfl_xor_sync(0xffffffffu, eq, o);
    auto before = [&](int mine) {
        if (lane == 0) cnt[wid] = mine;
        __syncthreads();
        int v = 0;
        for (int j = lane; j < wid; j += 32) v += cnt[j];
        int r = 0;
        for (int j = 0; j < wid; ++j) r += cnt[j];
        __syncthreads();
        return r;
    };
    int e = before(eq), o = before(over + max(0, min(eq, left - e)));
    int* out = sel + (size_t) t * k;
    for (int i = a; i < z; i += 32) {
        const uint32_t v = i + lane < z ? okey(s[i + lane]) : 0u, bit = 1u << lane;
        const uint32_t is = __ballot_sync(0xffffffffu, i + lane < z && v == th);
        const bool mine = i + lane < z && (v > th || (v == th && e + __popc(is & (bit - 1)) < left));
        const uint32_t all = __ballot_sync(0xffffffffu, mine);
        if (mine) out[o + __popc(all & (bit - 1))] = i + lane;
        o += __popc(all), e += __popc(is);
    }
}
}  // namespace

extern "C" {
int nemo_matvec(const uint32_t* w, const uint8_t* sc, const float* x, float* y, int rows, int k, int t, int round, void* s);
int nemo_has_tc() { return wm_cc() >= 75; }
// x at 8 bytes, k a multiple of 256
int nemo_matvec8(const uint32_t* w, const uint8_t* sc, const float* x, float* y, int rows, int k, int t, uint32_t base, int round, void* s) {
    if (k % 256 || k > 6144 || (size_t) x % 8) return (int) cudaErrorInvalidValue;
    const int most = k > 3072 ? 3 : 4;   // shared memory
    for (int r = 0; r < t;) {
        const int n = min(most, t - r);
        const float* xr = x + (size_t) r * k;
        float* yr = y + (size_t) r * rows;
#define MV8S(T, S, K) mv8_k<T, S, K><<<blocks(rows, 32), 64 * S, 0, AT(s)>>>((const uint4*) w, (const uint16_t*) sc, xr, yr, rows, k, base, round)
#define MV8(T, K) (k % 512 ? MV8S(T, 2, K) : MV8S(T, 4, K))
        if (k > 3072) n == 1 ? MV8(1, 6144) : n == 2 ? MV8(2, 6144) : MV8(3, 6144);
        else n == 1 ? MV8(1, 3072) : n == 2 ? MV8(2, 3072) : n == 3 ? MV8(3, 3072) : MV8(4, 3072);
#undef MV8
#undef MV8S
        r += n;
    }
    return (int) cudaGetLastError();
}
// as nemo_matvec8, up to 16 rows from one read of the matrix; tmp: 16 bytes aligned, t rounded up to 8 times k / 2 words, then as many times k / 8
int nemo_matvec8w(const uint32_t* w, const uint8_t* sc, const float* x, float* y, int rows, int k, int t, uint32_t base, int round, uint32_t* tmp, void* s) {
    if (k % 256 || (size_t) x % 8 || t > 16) return (int) cudaErrorInvalidValue;
    const int n = (t + 7) / 8 * 8;
    float* e = (float*) (tmp + (size_t) n * (k / 2));
    prep8_k<<<n, 256, 0, AT(s)>>>(x, (uint4*) tmp, e, nullptr, 1152.f, k, t);
#define MV8W(P, S) mv8w_k<P, S><<<blocks(rows, 32), 64 * S, 0, AT(s)>>>((const uint4*) w, (const uint16_t*) sc, (const uint4*) tmp, (const float4*) e, y, rows, k, t, base, round)
    if (k % 512) n == 8 ? MV8W(1, 2) : MV8W(2, 2);
    else n == 8 ? MV8W(1, 4) : MV8W(2, 4);
#undef MV8W
    return (int) cudaGetLastError();
}
// `mv8_k`'s product in two passes, up to eight rows of 3072 at a time; `lo` words behind w: the lower plane. y: the largest value of each row and all that came near it are exact.
int nemo_head(const uint32_t* w, size_t lo, const uint8_t* sc, const float* x, float* y, float* wide, int* most, int rows, int t, uint32_t base, int top, uint32_t* tmp, void* s) {
    // top: 0 = every logit exact, 1 = the largest, k = the k largest. most: 8 values, for k > 1 BARS a row behind them. tmp, for t > 4: as nemo_matvec8w's
    if ((size_t) x % 8 || top < 0 || (top > 1 && blocks(rows, 32) > BARS)) return (int) cudaErrorInvalidValue;
    int* low = top > 1 ? most + 8 : nullptr;
    const uint2* hi = (const uint2*) w;
    const uint16_t* q = (const uint16_t*) sc;
    for (int r = 0, n; r < t; r += n) {
        n = min(t - r > 4 ? 8 : 4, t - r);
        const float* xr = x + (size_t) r * 3072;
        float *yr = y + (size_t) r * rows, *wr = wide + (size_t) r * rows;
        cudaMemsetAsync(most, 0x80, 8 * sizeof(int), AT(s));
#define MV4(T) mv4_k<T><<<blocks(rows, 32), 256, 0, AT(s)>>>(hi, q, xr, yr, wr, most, low, rows, base)
        if (n > 4) {
            float *e = (float*) (tmp + 8 * 1536), *sq = e + 8 * 192;
            prep8_k<<<8, 256, 0, AT(s)>>>(xr, (uint4*) tmp, e, sq, 1152.5f, 3072, n);
            mv4w_k<<<blocks(rows, 32), 256, 0, AT(s)>>>(hi, q, (const uint4*) tmp, (const float4*) e, (const float2*) sq, yr, wr, most, low, rows, n, base);
        } else
            n == 1 ? MV4(1) : n == 2 ? MV4(2) : n == 3 ? MV4(3) : MV4(4);
#undef MV4
        if (low) kth_k<<<n, 256, 0, AT(s)>>>(low, blocks(rows, 32), top, most);
        refine_k<<<blocks(rows, 128), 256, 0, AT(s)>>>((const uint2*) (w + lo), q, xr, yr, wr, most, rows, n, base, top == 0);
    }
    return (int) cudaGetLastError();
}
int nemo_unpack8(const uint32_t* w, const uint8_t* sc, uint32_t* o, int rows, int k, uint32_t base, int wex, void* s) {
    unpack8_k<<<blocks(rows, 16), 256, 0, AT(s)>>>((const uint4*) w, (const uint16_t*) sc, o, k, base, wex);
    return (int) cudaGetLastError();
}
// words a dense matrix takes: rows rounded up to 16
int nemo_unpack(const uint32_t* w, const uint8_t* sc, uint32_t* o, int rows, int k, int top, void* s) {
    unpack_k<<<blocks(rows, 16), 512, 0, AT(s)>>>((const uint4*) w, sc, o, rows, k, top);
    return (int) cudaGetLastError();
}
// xh: t rounded up to 8 rows of k / 2 words; ex: as many ints
int nemo_rows(const float* x, int ld, uint32_t* xh, int* ex, int k, int t, void* s) {
    if (k % 16) return (int) cudaErrorInvalidValue;
    rows_k<<<blocks(t, 8) * 8, 256, 0, AT(s)>>>(x, ld, xh, ex, k, t);
    return (int) cudaGetLastError();
}
int nemo_mm(const uint32_t* w, const uint32_t* xh, const int* ex, float* y, int ldy, int rows, int k, int t, int wex, int round, void* s) {
    mm_k<2, 8, 8><<<dim3(blocks(t, 64), blocks(rows, 128)), 256, 0, AT(s)>>>((const uint4*) w, (const uint2*) xh, ex, y, ldy, rows, k, t, wex, round);
    return (int) cudaGetLastError();
}
// lat [t][768] to f16: h [t][384] words, ex [t]
int nemo_lat(const float* x, uint32_t* h, int* ex, int t, void* s) {
    lat_k<<<t, 256, 0, AT(s)>>>(x, h, ex);
    return (int) cudaGetLastError();
}
// items [n]; a: (uses of these items) x ff / 2 words, uses[base] is its first row; out [t * 10][768]
int nemo_chunk_experts(const uint8_t* pool, const void* items, const int* uses, int base, const uint32_t* lat, const int* ex, uint32_t* a, float* out, int ff, int n, void* s) {
    if (ff % 128) return (int) cudaErrorInvalidValue;
    expert_k<true><<<dim3(ff / MR, n), 256, 0, AT(s)>>>(pool, (const Item*) items, uses, base, lat, ex, a, out, ff);
    expert_k<false><<<dim3(LAT / MR, n), 256, 0, AT(s)>>>(pool, (const Item*) items, uses, base, lat, ex, a, out, ff);
    return (int) cudaGetLastError();
}
int nemo_place(float* out, const int* uses, const float* v, int n, void* s) {
    place_k<<<n, 256, 0, AT(s)>>>(out, uses, v);
    return (int) cudaGetLastError();
}
int nemo_mix(const float* out, const float* w, float* y, int t, void* s) {
    mix_k<<<blocks(t * LAT, 256), 256, 0, AT(s)>>>(out, w, y, t);
    return (int) cudaGetLastError();
}
// As nemo_select, on the tensor cores: the k best of all keys up to each of t <= 32 rows' own. `score` [t][bound rounded up to 4], `tmp` (t rounded up to a power of two) x 264 words.
// The caller vouches for keys below 2^(16 - KS) = 32.
int nemo_select_tc(const float* q, const float* w, const uint16_t* keys, float* score, int* sel, const int* pos, int bound, int t, int k, uint32_t* tmp, void* s) {
    if (bound < k || t < 1 || t > 32) return (int) cudaErrorInvalidValue;
    constexpr int P = 2;
    const int stride = (bound + 3) & ~3, m = t <= 2 ? 1 : t <= 4 ? 2 : t <= 8 ? 4 : t <= 16 ? 8 : 16, n = blocks(bound, 128 * P);
    int* ex = (int*) tmp + m * 512;
    qrows_k<<<t * IH, 128, 0, AT(s)>>>(q, tmp, ex);
#define S(M) case M: iscore_tc_k<M, P><<<n, 256, 0, AT(s)>>>(tmp, ex, w, keys, score, stride, pos, t); break
    switch (m) { S(1); S(2); S(4); S(8); S(16); }
#undef S
    select3_k<<<t, 1024, 0, AT(s)>>>(score, stride, sel, pos, k);
    return (int) cudaGetLastError();
}
}
