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
// y[t][ldy] = W x[t]: 128 rows of W by 128 rows of x a block; a warp has 32 by 32
constexpr int MP = 8, NP = 16;   // panels a block
__global__ void __launch_bounds__(512) mm_k(const uint4* __restrict__ w, const uint2* __restrict__ x, const int* __restrict__ ex, float* __restrict__ y, int ldy, int rows, int k, int t, int wex, int round) {
#if TC
    __shared__ uint4 as[2][MP * 32];
    __shared__ uint2 bs[2][NP * 32];
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, g = lane >> 2, q = lane & 3;
    const int p0 = blockIdx.x * MP, n0 = blockIdx.y * NP, steps = k / 16, pm = wid >> 2, pn = wid & 3;   // the warp: row panels 2 pm, 2 pm + 1, activation panels 4 pn ..
    const bool aw = id < MP * 32 && (p0 + (id >> 5)) * 16 < rows, bx = (n0 + (id >> 5)) * 8 < t;
    const uint4* wp = w + (size_t) (p0 + (id >> 5)) * steps * 32 + lane;
    const uint2* xp = x + (size_t) (n0 + (id >> 5)) * steps * 32 + lane;
    float c[2][4][4] = {};
    uint4 av = aw ? wp[0] : make_uint4(0, 0, 0, 0);
    uint2 bv = bx ? xp[0] : make_uint2(0, 0);
    for (int i = 0; i < steps; ++i) {
        const int s = i & 1;
        if (id < MP * 32) as[s][id] = av;
        bs[s][id] = bv;
        if (i + 1 < steps) {   // asked for now, used after this step's products
            if (aw) av = wp[(size_t) (i + 1) * 32];
            if (bx) bv = xp[(size_t) (i + 1) * 32];
        }
        __syncthreads();
        uint4 a[2];
        uint2 b[4];
#pragma unroll
        for (int m = 0; m < 2; ++m) a[m] = as[s][(2 * pm + m) * 32 + lane];
#pragma unroll
        for (int n = 0; n < 4; ++n) b[n] = bs[s][(4 * pn + n) * 32 + lane];
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int n = 0; n < 4; ++n) mma(c[m][n], a[m].x, a[m].y, b[n].x), mma(c[m][n], a[m].z, a[m].w, b[n].y);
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
    size_t at;       // of the expert's half in the pool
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
    const uint8_t* e = pool + it.at + (UP ? 0 : (size_t) ff * (LAT / 2 + LAT / 32));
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
// y [T][rows] = W x [T][k] for a window: four bands a block, two warps a band
template <int T, int KM> __global__ void __launch_bounds__(256) mv8_k(const uint4* __restrict__ w, const uint16_t* __restrict__ s, const float* __restrict__ x, float* __restrict__ y, int rows, int k, uint32_t base, int round) {
#if TC
    constexpr int B = 4, D = 4, N = 256;
    __shared__ __align__(16) uint32_t xs[T * KM / 2];
    __shared__ float xg[KM / 32][T], red[B][32][4];
    __shared__ uint32_t sh[8][T];
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, G = k / 32, q = lane & 3;
    uint32_t m[T] = {};
    int ex[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        for (int i = id; i < k / 4; i += N) {
            const uint4 v = ((const uint4*) x)[t * (k / 4) + i];
            m[t] = max(max(m[t], max(v.x & 0x7fffffffu, v.y & 0x7fffffffu)), max(v.z & 0x7fffffffu, v.w & 0x7fffffffu));
        }
#pragma unroll
        for (int i = 16; i > 0; i >>= 1) m[t] = max(m[t], __shfl_xor_sync(0xffffffffu, m[t], i));
        if (lane == 0) sh[wid][t] = m[t];
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) m[t] = max(m[t], sh[i][t]);
        ex[t] = m[t] ? (int) (m[t] >> 23) - 127 - 14 : 0;
        const float d = pow2(-ex[t]);
        // four lanes a group with eight values each; k is a multiple of 256, so a warp's eight groups all exist or none does
        for (int g = wid * 8 + (lane >> 2); g < G; g += 64) {
            const float2* p = (const float2*) x + (size_t) t * (k / 2) + g * 16 + q;
            uint32_t h[4];
            float v = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 u = p[4 * j];
                h[j] = two(u.x * d, u.y * d);
                v += __half2float(__ushort_as_half((unsigned short) h[j])) + __half2float(__ushort_as_half((unsigned short) (h[j] >> 16)));
            }
            *(uint4*) &xs[t * (k / 2) + g * 16 + q * 4] = make_uint4(h[0], h[1], h[2], h[3]);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if (q == 0) xg[g][t] = -1152.f * v;
        }
    }
    __syncthreads();
    const int band = blockIdx.x * B + wid / 2, part = wid & 1, g = lane >> 2;
    float o[4] = {};
    if (band * 16 < rows) {
        const int from = part * (G / 2), to = from + G / 2;
        const uint4* wp = w + (size_t) band * G * 32 + lane;
        const uint16_t* sp = s + (size_t) band * 8 * G + g * G;
        const uint32_t* xp = xs + (g < T ? g : 0) * (k / 2) + q * 4;
        uint4 wn[D];
#pragma unroll
        for (int i = 0; i < D; ++i) wn[i] = wp[(size_t) (from + i) * 32];
        uint2 sn = make_uint2(*(const uint32_t*) (sp + from), *(const uint32_t*) (sp + from + 2));
        for (int c = from; c < to; c += D) {
            uint4 wc[D];
            const uint2 sc = sn;
#pragma unroll
            for (int i = 0; i < D; ++i) wc[i] = wn[i];
            if (c + D < to) {
#pragma unroll
                for (int i = 0; i < D; ++i) wn[i] = wp[(size_t) (c + D + i) * 32];
                sn = make_uint2(*(const uint32_t*) (sp + c + D), *(const uint32_t*) (sp + c + D + 2));
            }
#pragma unroll
            for (int i = 0; i < D; ++i) {
                uint4 b = make_uint4(0, 0, 0, 0);
                if (g < T) b = *(const uint4*) (xp + (c + i) * 16);
                const uint32_t v[4] = {wc[i].x, wc[i].y, wc[i].z, wc[i].w}, bb[4] = {b.x, b.y, b.z, b.w};
                float a[4];
                a[0] = a[2] = 2 * q < T ? xg[c + i][min(2 * q, T - 1)] : 0.f;
                a[1] = a[3] = 2 * q + 1 < T ? xg[c + i][min(2 * q + 1, T - 1)] : 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) mma1(a, (v[j] & 0x00ff00ffu) | 0x64006400u, ((v[j] >> 8) & 0x00ff00ffu) | 0x64006400u, bb[j]);
                const uint32_t h = (i < 2 ? sc.x : sc.y) >> (16 * (i & 1));
                const float s0 = scale8(h, base), s1 = scale8(h >> 8, base);
                o[0] = fmaf(a[0], s0, o[0]), o[1] = fmaf(a[1], s0, o[1]), o[2] = fmaf(a[2], s1, o[2]), o[3] = fmaf(a[3], s1, o[3]);
            }
        }
    }
    if (part)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[wid / 2][lane][i] = o[i];
    __syncthreads();
    if (part) return;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = 2 * q + (i & 1), r = band * 16 + g + (i >> 1) * 8;
        if (t >= T || r >= rows) continue;
        const float v = (o[i] + red[wid / 2][lane][i]) * pow2(ex[t]);
        y[(size_t) t * rows + r] = round ? bf(v) : v;
    }
#endif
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
}  // namespace

extern "C" {
int nemo_matvec(const uint32_t* w, const uint8_t* sc, const float* x, float* y, int rows, int k, int t, int round, void* s);
int nemo_has_tc() { return wm_cc() >= 75; }
// x at 16 bytes, k a multiple of 256
int nemo_matvec8(const uint32_t* w, const uint8_t* sc, const float* x, float* y, int rows, int k, int t, uint32_t base, int round, void* s) {
    if (k % 256 || k > 6144 || (size_t) x % 16) return (int) cudaErrorInvalidValue;
    const int most = k > 3072 ? 3 : 4;   // shared memory
    for (int r = 0; r < t;) {
        const int n = min(most, t - r);
        const float* xr = x + (size_t) r * k;
        float* yr = y + (size_t) r * rows;
#define MV8(T, K) mv8_k<T, K><<<blocks(rows, 64), 256, 0, AT(s)>>>((const uint4*) w, (const uint16_t*) sc, xr, yr, rows, k, base, round)
        if (k > 3072) n == 1 ? MV8(1, 6144) : n == 2 ? MV8(2, 6144) : MV8(3, 6144);
        else n == 1 ? MV8(1, 3072) : n == 2 ? MV8(2, 3072) : n == 3 ? MV8(3, 3072) : MV8(4, 3072);
#undef MV8
        r += n;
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
    mm_k<<<dim3(blocks(rows, 16 * MP), blocks(t, 8 * NP)), 512, 0, AT(s)>>>((const uint4*) w, (const uint2*) xh, ex, y, ldy, rows, k, t, wex, round);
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
}
