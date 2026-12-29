// NemoChonk (docs/NEMOCHONK.md): products for prompt chunks. A matrix is unpacked once a chunk to f16 in the order the tensor cores take it, then multiplied by many rows.
// f16 holds a BF16 value (8 bits of mantissa) exactly over 28 binades below 2^15: matrices are scaled as a whole, activations by row; products and sums are f32.
#include <type_traits>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "cc.cuh"
#include "in8.cuh"
#include "ex2.cuh"
#include "xwrite.cuh"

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
__device__ __forceinline__ uint32_t two(float a, float b) { return (uint32_t) __half_as_ushort(__float2half_rn(a)) | (uint32_t) __half_as_ushort(__float2half_rn(b)) << 16; }
__device__ __forceinline__ float2 halves(uint32_t v, float p) { return make_float2(__half2float(__ushort_as_half((uint16_t) v)) * p, __half2float(__ushort_as_half((uint16_t) (v >> 16))) * p); }
__device__ __forceinline__ float w12(uint32_t w, uint32_t one) { return __uint_as_float((w & 0x87ff0000u) | one); }
__device__ __forceinline__ float w12(uint32_t a, uint32_t b, uint32_t c, uint32_t one) {
    return __uint_as_float(((a >> 4) & 0x07800000u) | ((c >> 11) & 0x000f0000u) | ((b & 0x40000000u) << 1) | ((b >> 7) & 0x00700000u) | one);
}
// Order of a dense matrix: panels of 16 rows, in them steps of 16 columns, in them 32 lanes with 4 words each. Lane 4 g + q holds rows g and g + 8, columns 2 q, 2 q + 1 of
// the step's first half (words 0, 1) and second half (2, 3). Rows of activations: panels of 8 rows, steps of 32, lanes with 4 words: row g, columns 2 q, 2 q + 1 of each quarter.
__device__ __forceinline__ size_t wat(int r, int c, int k) {
    return (((size_t) (r / 16) * (k / 16) + c / 16) * 32 + r % 8 * 4 + c % 8 / 2) * 4 + c % 16 / 8 * 2 + r % 16 / 8;
}
__device__ __forceinline__ size_t xat(int t, int c, int k) { return (((size_t) (t / 8) * (k / 32) + c / 32) * 32 + t % 8 * 4 + c % 8 / 2) * 4 + c % 32 / 8; }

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
// exponent of the largest of a block's 256 magnitudes, m: this thread's, as bits; 14 when all are zero
__device__ __forceinline__ int most(uint32_t m, uint32_t* sh, uint32_t* all = nullptr) {
    const int l = threadIdx.x;
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, i));
    if ((l & 31) == 0) sh[l >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) m = max(m, sh[i]);
    if (all) *all = m;
    return m ? (int) (m >> 23) - 127 : 14;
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
    const int e = most(m, sh);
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
// y[t][ldy] = W x[t] (ex null: x is f16 times 64), W in panels of 16 rows, x in panels of 8 activation rows, k a multiple of 32, sums in f32 on the tensor cores. A warp takes 32 rows by 64 activation rows and
// keeps its weights in registers; only the activations go through shared memory, whose queue was what the tensor cores waited for (NM80). The next step is asked for while this
// one is multiplied; two buffers in turn, so the threads meet once a step.
// A block: R groups of 32 rows by A groups of 64 activation rows, a warp each.
template <int R, int A>
__global__ void mm_k(const uint4* __restrict__ w, const uint4* __restrict__ x, const int* __restrict__ ex, float* __restrict__ y, int ldy, int rows, int k, int t, int wex, int round) {
#if TC
    constexpr int W = R * A, L = 8 / R;   // warps; panels a warp loads
    static_assert(R <= 8, "");
    __shared__ uint4 bs[2][A * 8][32];
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, g = lane >> 2, q = lane & 3, ag = wid % A, steps = k / 32;
    const int p0 = (blockIdx.y * R + wid / A) * 2, n0 = blockIdx.x * A * 8;
    const uint4* wp[2] = {w + (size_t) p0 * (k / 16) * 32 + lane, w + (size_t) (p0 + 1) * (k / 16) * 32 + lane};
    const bool has[2] = {p0 * 16 < rows, (p0 + 1) * 16 < rows};
    float c[2][8][4] = {};
    uint4 wv[2][2] = {}, xv[L];
    auto ask = [&](int s) {
        if (s >= steps) return;
#pragma unroll
        for (int m = 0; m < 2; ++m)
            if (has[m]) wv[m][0] = wp[m][(size_t) (2 * s) * 32], wv[m][1] = wp[m][(size_t) (2 * s + 1) * 32];
#pragma unroll
        for (int l = 0; l < L; ++l) {
            const int n = n0 + l * W + wid;
            xv[l] = n * 8 < t ? x[((size_t) n * steps + s) * 32 + lane] : make_uint4(0, 0, 0, 0);
        }
    };
    auto give = [&](int s) {
        if (s >= steps) return;
#pragma unroll
        for (int l = 0; l < L; ++l) bs[s & 1][l * W + wid][lane] = xv[l];
    };
    ask(0), give(0);
    __syncthreads();
    for (int s = 0; s < steps; ++s) {
        const uint4 a[2][2] = {{wv[0][0], wv[0][1]}, {wv[1][0], wv[1][1]}};
        ask(s + 1);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const uint4 b = bs[s & 1][ag * 8 + n][lane];
#pragma unroll
            for (int m = 0; m < 2; ++m) mma(c[m][n], a[m][0].x, a[m][0].y, b.x), mma(c[m][n], a[m][0].z, a[m][0].w, b.y), mma(c[m][n], a[m][1].x, a[m][1].y, b.z), mma(c[m][n], a[m][1].z, a[m][1].w, b.w);
        }
        give(s + 1);
        __syncthreads();
    }
#pragma unroll
    for (int n = 0; n < 8; ++n)
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int u = (n0 + 8 * ag + n) * 8 + 2 * q + l;
            if (u >= t) continue;
            const int e = wex + (ex ? ex[u] : -6);
            const float e0 = pow2(e / 2), e1 = pow2(e - e / 2);
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int r = (p0 + m) * 16 + g + j * 8;
                    if (r >= rows) continue;
                    const float v = c[m][n][2 * j + l] * e0 * e1;
                    y[(size_t) u * ldy + r] = round ? bf(v) : v;
                }
        }
#endif
}
// `mm_k` with a result of 16 bits in the order of `xat`, which the next product takes: BF16 values, or what the feed-forward layers' square keeps of them, as f16 times 64
// (`inner_k`'s scale: they are at most 256; no row needs an exponent of its own). With w1 both cards' halves of a matrix: first card 0's, so that both get the same bits.
// Two lanes swap what they lack, then each has 16 bytes that lie together: 8 stores a thread instead of 64 (NM88). sx, sy: steps of 32 columns from one panel to the next.
struct Half {
    const uint4 *w, *x;
    const int* ex;   // null: 2^-6 for all rows
    int sx, wex;
};
template <int R>
__global__ void __launch_bounds__(R * 32) mul16_k(const Half h0, const Half h1, uint4* __restrict__ y, int sy, int rows, int k, int t, int square) {
#if TC
    constexpr int LOADS = 8 / R;
    __shared__ uint4 bs[2][8][32];
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, g = lane >> 2, q = lane & 3, steps = k / 32, at = blockIdx.y * R + wid, n0 = blockIdx.x * 8;
    const bool has = at * 32 < rows;
    float c[2][8][4] = {};
    auto pass = [&](const uint4* w, const uint4* x, int sx) {
        const uint4* wp[2] = {w + (size_t) (2 * at) * (k / 16) * 32 + lane, w + (size_t) (2 * at + 1) * (k / 16) * 32 + lane};
        uint4 wv[2][2] = {}, xv[LOADS];
        auto ask = [&](int s) {
            if (s >= steps) return;
#pragma unroll
            for (int m = 0; m < 2; ++m)
                if (has) wv[m][0] = wp[m][(size_t) (2 * s) * 32], wv[m][1] = wp[m][(size_t) (2 * s + 1) * 32];
#pragma unroll
            for (int l = 0; l < LOADS; ++l) {
                const int n = n0 + l * R + wid;
                xv[l] = n * 8 < t ? x[((size_t) n * sx + s) * 32 + lane] : make_uint4(0, 0, 0, 0);
            }
        };
        auto give = [&](int s) {
            if (s >= steps) return;
#pragma unroll
            for (int l = 0; l < LOADS; ++l) bs[s & 1][l * R + wid][lane] = xv[l];
        };
        ask(0), give(0);
        __syncthreads();
        for (int s = 0; s < steps; ++s) {
            const uint4 a[2][2] = {{wv[0][0], wv[0][1]}, {wv[1][0], wv[1][1]}};
            ask(s + 1);
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const uint4 b = bs[s & 1][n][lane];
#pragma unroll
                for (int m = 0; m < 2; ++m) mma(c[m][n], a[m][0].x, a[m][0].y, b.x), mma(c[m][n], a[m][0].z, a[m][0].w, b.y), mma(c[m][n], a[m][1].x, a[m][1].y, b.z), mma(c[m][n], a[m][1].z, a[m][1].w, b.w);
            }
            give(s + 1);
            __syncthreads();
        }
    };
    auto scale = [&](const int* ex, int wex, int u) { return wex + (ex ? (u < t ? ex[u] : 0) : -6); };
    const bool both = h1.w != nullptr;
    pass(h0.w, h0.x, h0.sx);
    if (both) {
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int u = (n0 + n) * 8 + 2 * q + l;
                const float d = pow2(scale(h0.ex, h0.wex, u) - scale(h1.ex, h1.wex, u));
#pragma unroll
                for (int m = 0; m < 2; ++m) c[m][n][l] *= d, c[m][n][2 + l] *= d;
            }
        pass(h1.w, h1.x, h1.sx);
    }
    if (!has) return;
    const int* ex = both ? h1.ex : h0.ex;
    const int wex = both ? h1.wex : h0.wex;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        if ((n0 + n) * 8 >= t) continue;
        uint32_t v[2][4];   // [row 2 q + l][columns g + 8 i]
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int e = scale(ex, wex, (n0 + n) * 8 + 2 * q + l);
            const float e0 = pow2(e / 2), e1 = pow2(e - e / 2);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float x = bf(c[i >> 1][n][2 * (i & 1) + l] * e0 * e1);
                if (square) {
                    const float z = x > 0.f ? 16.f * tanhf(x * 0.0625f) : 0.f;
                    v[l][i] = __half_as_ushort(__float2half_rn(bf(z * z) * 64.f));
                } else {
                    v[l][i] = __float_as_uint(x) >> 16;
                }
            }
        }
        // lane 4 g + q keeps row 2 q + g % 2 and gives the other one to the lane with the column beside its own
        const int odd = g & 1;
        const uint32_t a = __shfl_xor_sync(0xffffffffu, odd ? v[0][0] | v[0][1] << 16 : v[1][0] | v[1][1] << 16, 4), b = __shfl_xor_sync(0xffffffffu, odd ? v[0][2] | v[0][3] << 16 : v[1][2] | v[1][3] << 16, 4);
        const uint32_t w[4] = {a & 0xffffu, a >> 16, b & 0xffffu, b >> 16};
        uint4 o;
        if (odd) o = make_uint4(w[0] | v[1][0] << 16, w[1] | v[1][1] << 16, w[2] | v[1][2] << 16, w[3] | v[1][3] << 16);
        else o = make_uint4(v[0][0] | w[0] << 16, v[0][1] | w[1] << 16, v[0][2] | w[2] << 16, v[0][3] | w[3] << 16);
        y[((size_t) (n0 + n) * sy + at) * 32 + 4 * (2 * q + odd) + (g >> 1)] = o;
    }
#endif
}
// ---- between two phases of a block, a row a block: the streams take what the last phase gave and the next one's inputs leave them, in one pass (NM88).
constexpr int WID = 3072;
__device__ __forceinline__ float2 pair(const uint32_t* d, int r, int c) {
    const uint32_t w = d[xat(r, c, WID)];
    return make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
}
__device__ __forceinline__ float4 four(const uint32_t* d, int r, int c) {
    const float2 a = pair(d, r, c), b = pair(d, r, c + 2);
    return make_float4(a.x, a.y, b.x, b.y);
}
// What reads the streams: their weights, the norm's, where the rows go (as `rows_k` leaves them).
struct Look {
    const float *w, *norm;
    uint32_t* o;
    int* ex;
};
// x [N][12]: columns 4 (l + 256 j) .. + 3 of row r for each of N readers, q their squares summed over this thread: normalised, BF16, and as `rows_k` leaves them
template <int N>
__device__ __forceinline__ void leave(float (&x)[N][12], float (&q)[N], const Look* look, int r, float eps, float (*sh)[8]) {
    const int l = threadIdx.x;
#pragma unroll
    for (int n = 0; n < N; ++n) {
#pragma unroll
        for (int i = 16; i > 0; i >>= 1) q[n] += __shfl_xor_sync(0xffffffffu, q[n], i);
        if ((l & 31) == 0) sh[n][l >> 5] = q[n];
    }
    __syncthreads();
    uint32_t top[N] = {};
#pragma unroll
    for (int n = 0; n < N; ++n) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += sh[n][i];
        const float inv = rsqrtf(s / WID + eps);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float4 v = ((const float4*) look[n].norm)[l + 256 * j];
            const float m[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) x[n][4 * j + i] = bf(x[n][4 * j + i] * inv * m[i]), top[n] = max(top[n], __float_as_uint(x[n][4 * j + i]) & 0x7fffffffu);
        }
#pragma unroll
        for (int i = 16; i > 0; i >>= 1) top[n] = max(top[n], __shfl_xor_sync(0xffffffffu, top[n], i));
    }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < N; ++n)
        if ((l & 31) == 0) ((uint32_t*) sh[n])[l >> 5] = top[n];
    __syncthreads();
#pragma unroll
    for (int n = 0; n < N; ++n) {
        uint32_t m = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) m = max(m, ((const uint32_t*) sh[n])[i]);
        const int e = m ? (int) (m >> 23) - 127 : 14;
        const float d = pow2(14 - e);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int c = 4 * (l + 256 * j);
            look[n].o[xat(r, c, WID)] = two(x[n][4 * j] * d, x[n][4 * j + 1] * d);
            look[n].o[xat(r, c + 2, WID)] = two(x[n][4 * j + 2] * d, x[n][4 * j + 3] * d);
        }
        if (l == 0) look[n].ex[r] = e - 14;
    }
}
// h [t][3][3072] = keep h + wr a, then + wr b; a and b rows of BF16 values in the order of `xat`, which may lie where the results go.
template <int D, int N>
__global__ void __launch_bounds__(256) turn_k(float* __restrict__ h, const uint32_t* a, const uint32_t* b, const float* __restrict__ keep, const float* __restrict__ wr, const Look l0, const Look l1, int t, float eps) {
    __shared__ float sh[2][8];
    const int r = blockIdx.x, l = threadIdx.x;
    const Look look[2] = {l0, l1};
    if (r >= t) {
#pragma unroll
        for (int n = 0; n < N; ++n) {
            for (int i = l; i < WID / 2; i += 256) look[n].o[xat(r, 2 * i, WID)] = 0;
            if (l == 0) look[n].ex[r] = 0;
        }
        return;
    }
    float x[N ? N : 1][12];
    float q[N ? N : 1] = {};
    float4* p = (float4*) (h + (size_t) r * 3 * WID);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = l + 256 * j;
        float4 s[3];
#pragma unroll
        for (int m = 0; m < 3; ++m) s[m] = p[i + m * (WID / 4)];
        if (D > 0) {
            const float4 v = four(a, r, 4 * i);
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                const float k = keep[m], w = wr[m];
                s[m] = make_float4(fmaf(s[m].x, k, w * v.x), fmaf(s[m].y, k, w * v.y), fmaf(s[m].z, k, w * v.z), fmaf(s[m].w, k, w * v.w));
            }
        }
        if (D > 1) {
            const float4 v = four(b, r, 4 * i);
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                const float w = wr[m];
                // two roundings, as `write_k` does it
                s[m] = make_float4(__fadd_rn(s[m].x, __fmul_rn(w, v.x)), __fadd_rn(s[m].y, __fmul_rn(w, v.y)), __fadd_rn(s[m].z, __fmul_rn(w, v.z)), __fadd_rn(s[m].w, __fmul_rn(w, v.w)));
            }
        }
        if (D > 0) {
#pragma unroll
            for (int m = 0; m < 3; ++m) p[i + m * (WID / 4)] = s[m];
        }
#pragma unroll
        for (int n = 0; n < N; ++n) {
            const float w0 = look[n].w[0], w1 = look[n].w[1], w2 = look[n].w[2];
            float* o = x[n] + 4 * j;
            o[0] = bf(fmaf(s[0].x, w0, fmaf(s[1].x, w1, s[2].x * w2))), o[1] = bf(fmaf(s[0].y, w0, fmaf(s[1].y, w1, s[2].y * w2)));
            o[2] = bf(fmaf(s[0].z, w0, fmaf(s[1].z, w1, s[2].z * w2))), o[3] = bf(fmaf(s[0].w, w0, fmaf(s[1].w, w1, s[2].w * w2)));
            q[n] += o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3];
        }
    }
    if constexpr (N > 0) leave<N>(x, q, look, r, eps, sh);
}
// Rows x [t][3072], f32 or (P) BF16 in the order of `xat`, normalised as `leave` does.
template <bool P>
__global__ void __launch_bounds__(256) rms16_k(const float* __restrict__ x, const Look to, int t, float eps) {
    __shared__ float sh[1][8];
    const int r = blockIdx.x, l = threadIdx.x;
    if (r >= t) {
        for (int i = l; i < WID / 2; i += 256) to.o[xat(r, 2 * i, WID)] = 0;
        if (l == 0) to.ex[r] = 0;
        return;
    }
    float v[1][12], q[1] = {};
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = l + 256 * j;
        const float4 f = P ? four((const uint32_t*) x, r, 4 * i) : ((const float4*) (x + (size_t) r * WID))[i];
        v[0][4 * j] = f.x, v[0][4 * j + 1] = f.y, v[0][4 * j + 2] = f.z, v[0][4 * j + 3] = f.w;
        q[0] += f.x * f.x + f.y * f.y + f.z * f.z + f.w * f.w;
    }
    leave<1>(v, q, &to, r, eps, sh);
}
// Layer norm of such rows of f16 with their exponents: o, oex = w (x - mean) / deviation + b, BF16.
__global__ void __launch_bounds__(256) ln_rows_k(const uint32_t* __restrict__ x, const int* __restrict__ ex, const float* __restrict__ w, const float* __restrict__ b, uint32_t* __restrict__ o, int* __restrict__ oex,
                                                 int t, float eps) {
    __shared__ uint32_t sh[8];
    const int r = blockIdx.x, l = threadIdx.x;
    if (r >= t) {
        for (int i = l; i < WID / 2; i += 256) o[xat(r, 2 * i, WID)] = 0;
        if (l == 0) oex[r] = 0;
        return;
    }
    const float p = pow2(ex[r]);
    float2 v[6];
    float m = 0.f, q = 0.f;
#pragma unroll
    for (int j = 0; j < 6; ++j) v[j] = halves(x[xat(r, 2 * (l + 256 * j), WID)], p), m += v[j].x + v[j].y;
    auto sum = [&](float a) {
#pragma unroll
        for (int i = 16; i > 0; i >>= 1) a += __shfl_xor_sync(0xffffffffu, a, i);
        if ((l & 31) == 0) ((float*) sh)[l >> 5] = a;
        __syncthreads();
        a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) a += ((float*) sh)[i];
        __syncthreads();
        return a;
    };
    m = sum(m) / WID;
#pragma unroll
    for (int j = 0; j < 6; ++j) q += (v[j].x - m) * (v[j].x - m) + (v[j].y - m) * (v[j].y - m);
    const float inv = rsqrtf(sum(q) / WID + eps);
    uint32_t top = 0;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int c = 2 * (l + 256 * j);
        const float2 wv = *(const float2*) (w + c), bv = *(const float2*) (b + c);
        v[j].x = bf((v[j].x - m) * inv * wv.x + bv.x), v[j].y = bf((v[j].y - m) * inv * wv.y + bv.y);
        top = max(top, max(__float_as_uint(v[j].x) & 0x7fffffffu, __float_as_uint(v[j].y) & 0x7fffffffu));
    }
    const int e = most(top, sh);
    const float d = pow2(14 - e);
#pragma unroll
    for (int j = 0; j < 6; ++j) o[xat(r, 2 * (l + 256 * j), WID)] = two(v[j].x * d, v[j].y * d);
    if (l == 0) oex[r] = e - 14;
}
// BF16 of a + b, rows of f16 with their exponents, `rows` of 3072 values: both cards' addends. Which is whose does not change a bit.
__global__ void __launch_bounds__(256) both_k(const uint32_t* __restrict__ a, const int* __restrict__ ax, const uint32_t* __restrict__ b, const int* __restrict__ bx, uint32_t* __restrict__ o, int t) {
    const int r = blockIdx.x;
    const float pa = pow2(r < t ? ax[r] : 0), pb = pow2(r < t ? bx[r] : 0);
    for (int i = threadIdx.x; i < WID / 2; i += 256) {
        const size_t at = xat(r, 2 * i, WID);
        const float2 u = halves(a[at], pa), v = halves(b[at], pb);
        o[at] = r < t ? __float_as_uint(bf(u.x + v.x)) >> 16 | (__float_as_uint(bf(u.y + v.y)) & 0xffff0000u) : 0u;
    }
}
// ---- experts of a chunk. An item is one expert with up to 32 (`outer_k`: 64) of the rows that chose it. uses [..]: row * 10 + place in the row's routing.
constexpr int LAT = 768, TOP = 10, NT = 32;
struct Item {
    int up, down;    // places of W1 and W2 in the pool (nemo.cu)
    int first, n;    // its part of `uses`
};
// row t of x to f16 as rows_k, but one row after the other
__global__ void __launch_bounds__(256) lat_k(const float* __restrict__ x, uint32_t* __restrict__ o, int* __restrict__ ex, float* __restrict__ one) {
    __shared__ uint32_t sh[8];
    const int r = blockIdx.x, l = threadIdx.x;
    x += (size_t) r * LAT, o += (size_t) r * LAT / 2;
    uint32_t m = 0;
    for (int i = l; i < LAT; i += 256) m = max(m, __float_as_uint(x[i]) & 0x7fffffffu);
    const int e = most(m, sh, &m);
    const float d = pow2(14 - e);
    for (int i = l; i < LAT / 2; i += 256) o[i] = two(x[2 * i] * d, x[2 * i + 1] * d);
    if (l == 0) ex[r] = e - 14, one[r] = m ? __uint_as_float(m) * d * (1.f / 127.f) : 1.f;
}
// f16 bits of the codes at bits 4 B and 4 B + 16 of v, times f: a code (sign, two bits of exponent, one of mantissa) is an f16 with the same low exponent bits, 2^15 times too small
template <int B>
__device__ __forceinline__ uint32_t code2(uint32_t v, uint32_t f) {
    const uint32_t m = (B == 3 ? v >> 3 : v << (B == 3 ? 0 : 9 - 4 * B)) & 0x0e000e00u, r = m | ((v << (12 - 4 * B)) & 0x80008000u);
    __half2 a, b;
    *(uint32_t*) &a = r, *(uint32_t*) &b = f;
    a = __hmul2(a, b);
    return *(uint32_t*) &a;
}
// f16 2^(15 - d), twice
__device__ __forceinline__ uint32_t near2(uint32_t d) { return 0x78007800u - d * 0x04000400u; }
__device__ __forceinline__ uint32_t far2(uint32_t d) { return (d < 30 ? (30 - d) << 10 : d < 40 ? 1u << (39 - d) : 0u) * 0x10001u; }
// High bytes of the f16s of a code's eight values 2^-d times too large by 2^15: 0, 1, 2, 3, 4, 6, 8, 12 are 00, 3c, 40, 42, 44, 46, 48, 4a, all but the first less 4 d; the low bytes are zero.
// Looking them up spares the products: one of halves (HMUL2) keeps the tensor cores busy for 2.75 cycles (NM92).
struct Tab { uint32_t lo, hi; };
__device__ __forceinline__ Tab tab(uint32_t d) { return {0x42403c00u - d * 0x04040400u, 0x4a484644u - d * 0x04040404u}; }
// Bytes 2 H, 2 H + 1 of v: f16s of both low nibbles, and of both high ones. v4: v << 4, m: v without the signs
template <int H>
__device__ __forceinline__ void codes(const Tab& t, uint32_t v, uint32_t v4, uint32_t m, uint32_t& low, uint32_t& high) {
    constexpr uint32_t K = H ? 0x3424 : 0x1404, S = 0x7f007f00u;
    const uint32_t p = __byte_perm(t.lo, t.hi, H ? m >> 16 : m), x = __byte_perm(v, 0, K), y = __byte_perm(v4, 0, K);
    low = (p << 8 & S) | (y & ~S), high = (p & S) | (x & ~S);
}
// Bits of relu2(c row use) times 2^-106: its f16, times 64, are bits 13 .. 28. `use` holds a factor of 1 / 72, so that the product's clamp to 0 .. 1 is relu and the tanh's saturation.
// 16 tanh(z / 16) = x P(u) / Q(u) with x = z / 72, u = x^2: 2.3e-8 off at most, 3.4e-7 in f32. To BF16 by rounding half up: a tie would need 16 zeros. Its square to BF16 by rounding half down,
// which for squares of numbers of 8 bits is ties to even (their ties, 136^2, 152^2 and 168^2, lie above an even neighbour each).
__device__ __forceinline__ uint32_t relu2_bits(float c, float row, float use) {
    float x, r;
    asm("mul.sat.f32 %0, %1, %2;" : "=f"(x) : "f"(c * row), "f"(use));
    const float u = x * x, p = fmaf(fmaf(fmaf(3.649156109e-16f, u, 8.384104907e-15f), u, 2.038985842e-14f), u, 7.993605777e-15f), q = fmaf(fmaf(fmaf(1.453917265e+00f, u, 9.154206276e+00f), u, 9.300765991e+00f), u, 1.f);
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(q));
    const float v = __uint_as_float((__float_as_uint(x * r * p) + 0x8000u) & 0xffff0000u);
    return __float_as_uint(v * v) + 0x7fffu;
}
// A warp unpacks the weights it multiplies in its registers; through shared memory they cost more than the products (NM81). Only the activations go through it: read from L1 by every warp
// they cost more (NM92). 128 registers at most, else only half as many warps fit. The order of columns inside a step and of rows inside a warp follows the bytes of the codes.
// Inner values a [use - base][ff] = relu2(W1 x) of up to 32 uses, f16 times 64 (they are at most 256). A block has 256 rows, a step 128 columns.
//   Lane 4 g + q has columns 32 q .. 32 q + 31 (16 bytes) of rows 16 m + 2 g + i: bytes 0, 1 of word j are one pair of columns in the low nibbles, one in the high ones; so are bytes 2, 3
__global__ void __launch_bounds__(256, 2) inner_k(const uint8_t* __restrict__ pool, const Item* __restrict__ items, const int* __restrict__ uses, int base, const uint32_t* __restrict__ lat, const int* __restrict__ ex,
                                                  uint32_t* __restrict__ a) {
#if TC
    constexpr int ff = 2048, steps = LAT / 128;   // of a card's half: the uses' rows are at fixed distances
    __shared__ uint4 bs[2][4][4][32];   // [turn][8 uses][word][lane]
    __shared__ float px[NT];
    const Item it = items[blockIdx.y];
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, g = lane >> 2, q = lane & 3, r0 = (blockIdx.x * 8 + wid) * 32;
    const uint8_t* e = pool + half_bytes(ff) * it.up;
    uint2 mine[4];   // scales of rows 2 g, 2 g + 1, 16 + 2 g, 17 + 2 g
#pragma unroll
    for (int i = 0; i < 4; ++i) mine[i] = ((const uint2*) (e + (size_t) ff * (LAT / 2)))[r0 + (i >> 1) * 16 + 2 * g + (i & 1)];
    // activations: a thread has 32 bytes of a quarter of a step's columns of one use
    const int u = id >> 3, qa = id >> 1 & 3, h = id & 1, use = u < it.n ? uses[it.first + u] : -1;
    const uint4* xp = (const uint4*) (lat + (size_t) (max(use, 0) / TOP) * (LAT / 2) + 16 * qa) + h;
    if ((id & 7) == 0) px[u] = use < 0 ? 0.f : pow2(ex[use / TOP]) * (1.f / 72.f);
    uint4 xv[2], wv[4];
    auto ask = [&](int s) { if (use >= 0 && s < steps) xv[0] = xp[16 * s], xv[1] = xp[16 * s + 2]; };
    auto give = [&](int s) {
        if (use < 0 || s >= steps) return;
        uint4(*o)[32] = bs[s & 1][u >> 3];
        const int l = (u & 7) * 4 + qa;
        o[2 * h][l] = make_uint4(xv[0].x, xv[0].y, xv[1].x, xv[1].y), o[2 * h + 1][l] = make_uint4(xv[0].z, xv[0].w, xv[1].z, xv[1].w);
    };
    const uint8_t* wp = e + (size_t) (r0 + 2 * g) * (LAT / 2) + 16 * q;
    auto fetch = [&](int s) {
        if (s >= steps) return;
#pragma unroll
        for (int i = 0; i < 4; ++i) wv[i] = *(const uint4*) (wp + ((i >> 1) * 16 + (i & 1)) * (LAT / 2) + (size_t) s * 64);
    };
    float c[2][4][4] = {};
    auto run = [&](auto groups, auto full) {
        constexpr int M = decltype(groups)::value;
        constexpr bool ALL = decltype(full)::value;
        for (int s = 0; s < steps; ++s) {
            ask(s + 1);
            uint32_t w[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) w[0][i] = wv[i].x, w[1][i] = wv[i].y, w[2][i] = wv[i].z, w[3][i] = wv[i].w;
            fetch(s + 1);
            const int k = 4 * s + q;
            Tab t[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) t[i] = tab((k < 12 ? mine[i].x >> (8 + 2 * k) : mine[i].y >> 2 * (k - 12)) & 3u);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 x[M];
#pragma unroll
                for (int n = 0; n < M; ++n) x[n] = bs[s & 1][n][j][lane];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t lo[4], hi[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t v = w[j][i], v4 = v << 4, m = v & 0x77777777u;
                        if (h == 0) codes<0>(t[i], v, v4, m, lo[i], hi[i]); else codes<1>(t[i], v, v4, m, lo[i], hi[i]);
                    }
#pragma unroll
                    for (int n = 0; n < M; ++n) {
                        const uint32_t y0 = h ? x[n].y : x[n].x, y1 = h ? x[n].w : x[n].z;
                        mma(c[0][n], lo[0], lo[1], y0), mma(c[1][n], lo[2], lo[3], y0), mma(c[0][n], hi[0], hi[1], y1), mma(c[1][n], hi[2], hi[3], y1);
                    }
                }
            }
            give(s + 1);
            __syncthreads();
        }
        float pr[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) pr[i] = pow2((int) (mine[i].x & 255u) - 128);
        uint32_t* to = a + ((size_t) (it.first - base + 2 * q) * ff + r0 + 2 * g) / 2;
        const float* ps = px + 2 * q;
        auto two_bits = [](uint32_t a, uint32_t b) { return __byte_perm(a, b, 0x7632) << 3; };
#pragma unroll
        for (int n = 0; n < M; ++n)
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const float p = ps[8 * n + l];
                const uint32_t o0 = two_bits(relu2_bits(c[0][n][l], pr[0], p), relu2_bits(c[0][n][2 + l], pr[1], p)), o1 = two_bits(relu2_bits(c[1][n][l], pr[2], p), relu2_bits(c[1][n][2 + l], pr[3], p));
                if (ALL || 8 * n + 2 * q + l < it.n) to[(8 * n + l) * (ff / 2)] = o0, to[(8 * n + l) * (ff / 2) + 8] = o1;
            }
    };
    ask(0), fetch(0), give(0);
    __syncthreads();
    if (it.n == NT) run(std::integral_constant<int, 4>(), std::true_type());
    else if (it.n > 16) run(std::integral_constant<int, 4>(), std::false_type());
    else run(std::integral_constant<int, 2>(), std::false_type());
#endif
}
// out [uses[i]][768] = W2 a of up to 64 uses: a block has 256 rows, a step 32 columns. Lane 4 g + q has columns 8 q .. 8 q + 7, and of each the two bytes that hold rows 2 g + j (low nibbles)
// and 16 + 2 g + j (high ones)
__global__ void __launch_bounds__(256, 2) outer_k(const uint8_t* __restrict__ pool, const Item* __restrict__ items, const int* __restrict__ uses, int base, const uint32_t* __restrict__ a, float* __restrict__ out, int ff, int* late) {
#if TC
    __shared__ uint4 bs[2][8][32];   // [turn][8 uses][lane]
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, g = lane >> 2, q = lane & 3, r0 = (blockIdx.x * 8 + wid) * 32, steps = ff / 32;
    const Item it = items[blockIdx.y];
    const uint8_t* e = pool + half_bytes(ff) * it.down;
    Steps far(e + (size_t) ff * (LAT / 2), ff);
    far.open(ff, late);
    const uint32_t odd[2] = {far.odd(0), far.odd(32)};
    const int u = id >> 2, qa = id & 3;   // activations: this thread's use and quarter of a step
    const uint4* xp = (const uint4*) (a + (size_t) (it.first - base + u) * (ff / 2)) + qa;
    const uint8_t* wp = e + (size_t) (8 * q) * (LAT / 2) + r0 / 2 + 2 * g;
    uint4 xv;
    uint32_t wv[8], sv = 0;
    auto ask = [&](int s) { if (u < it.n && s < steps) xv = xp[4 * s]; };
    auto give = [&](int s) { if (u < it.n && s < steps) bs[s & 1][u >> 3][(u & 7) * 4 + qa] = xv; };
    auto fetch = [&](int s) {
        if (s >= steps) return;
#pragma unroll
        for (int i = 0; i < 8; ++i) wv[i] = *(const uint16_t*) (wp + (size_t) (s * 32 + i) * (LAT / 2));
        sv = far.step[(size_t) s * 96 + r0 / 8 + (g >> 1)];
    };
    float c[2][8][4] = {};
    auto run = [&](auto groups) {
        constexpr int M = decltype(groups)::value;
        for (int s = 0; s < steps; ++s) {
            ask(s + 1);
            uint32_t d[4][4];   // [pair of columns][row]
            const uint32_t m = sv >> 4 * (g & 1);
            const Tab t[4] = {tab(m & 3u), tab(m >> 2 & 3u), tab(m >> 8 & 3u), tab(m >> 10 & 3u)};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) {   // byte j of both columns
                    const uint32_t z = __byte_perm(wv[2 * i], wv[2 * i + 1], j ? 0x5151 : 0x4040), z4 = z << 4;
                    d[i][j] = __byte_perm(t[j].lo, t[j].hi, z4 & 0x7070u) | (__byte_perm(z4, 0, 0x1404) & 0x80008000u);
                    d[i][2 + j] = __byte_perm(t[2 + j].lo, t[2 + j].hi, z & 0x7070u) | (__byte_perm(z, 0, 0x1404) & 0x80008000u);
                }
            if (odd[s >> 5] >> (s & 31) & 1u) {   // rows whose scale is further off than two bits can say: by products, as before
                uint32_t f[4] = {near2(m & 3u), near2(m >> 2 & 3u), near2(m >> 8 & 3u), near2(m >> 10 & 3u)};
#pragma unroll 1
                for (uint32_t i = 0; i < far.n; ++i) {
                    const uint32_t v = far.list[4 + i], r = v & 1023u;
                    if ((v >> 10 & 63u) == s && r / 32 * 32 == r0 && (r & 14u) == 2 * g) f[(r >> 3 & 2u) + (r & 1u)] = far2(v >> 16);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) { const uint32_t v = wv[2 * i] | wv[2 * i + 1] << 16; d[i][0] = code2<0>(v, f[0]), d[i][1] = code2<2>(v, f[1]), d[i][2] = code2<1>(v, f[2]), d[i][3] = code2<3>(v, f[3]); }
            }
            fetch(s + 1);
#pragma unroll
            for (int n = 0; n < M; ++n) {
                const uint4 x = bs[s & 1][n][lane];
                mma(c[0][n], d[0][0], d[0][1], x.x), mma(c[1][n], d[0][2], d[0][3], x.x);
                mma(c[0][n], d[1][0], d[1][1], x.y), mma(c[1][n], d[1][2], d[1][3], x.y);
                mma(c[0][n], d[2][0], d[2][1], x.z), mma(c[1][n], d[2][2], d[2][3], x.z);
                mma(c[0][n], d[3][0], d[3][1], x.w), mma(c[1][n], d[3][2], d[3][3], x.w);
            }
            give(s + 1);
            __syncthreads();
        }
        float pr[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) pr[i] = pow2((int) far.top[r0 + (i >> 1) * 16 + 2 * g + (i & 1)] - 134);
#pragma unroll
        for (int n = 0; n < M; ++n)
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int v = 8 * n + 2 * q + l;
                if (v >= it.n) continue;
                float* to = out + (size_t) uses[it.first + v] * LAT + r0 + 2 * g;
                *(float2*) to = make_float2(c[0][n][l] * pr[0], c[0][n][2 + l] * pr[1]), *(float2*) (to + 16) = make_float2(c[1][n][l] * pr[2], c[1][n][2 + l] * pr[3]);
            }
    };
    ask(0), fetch(0), give(0);
    __syncthreads();
    if (it.n > 48) run(std::integral_constant<int, 8>());
    else if (it.n > 32) run(std::integral_constant<int, 6>());
    else if (it.n > 16) run(std::integral_constant<int, 4>());
    else run(std::integral_constant<int, 2>());
#endif
}
// The same for up to 32 uses, faster when items of 64 would be far from full: a block has 128 rows, a step 64 columns
__global__ void __launch_bounds__(128) outer32_k(const uint8_t* __restrict__ pool, const Item* __restrict__ items, const int* __restrict__ uses, int base, const uint32_t* __restrict__ a, float* __restrict__ out, int ff, int* late) {
#if TC
    __shared__ uint4 bs[2][4][2][32];   // [turn][8 uses][32 columns][lane]
    __shared__ int us[NT];
    const Item it = items[blockIdx.y];
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, g = lane >> 2, q = lane & 3, r0 = (blockIdx.x * 4 + wid) * 32, np = (it.n + 7) >> 3, steps = ff / 64;
    const uint8_t* e = pool + half_bytes(ff) * it.down;
    if (id < NT) us[id] = id < it.n ? uses[it.first + id] : -1;
    Steps far(e + (size_t) ff * (LAT / 2), ff);
    far.open(ff, late);
    uint32_t top[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) top[i] = far.top[r0 + (i >> 1) * 16 + 2 * g + (i & 1)];
    const uint32_t odd[2] = {far.odd(0), far.odd(32)};
    __syncthreads();
    const int u = id >> 2, qa = id & 3;
    const uint4* xp = (const uint4*) (a + (size_t) (it.first - base + u) * (ff / 2)) + qa;
    uint4 xv[2];
    auto ask = [&](int s) { if (u < it.n && s < steps) xv[0] = xp[8 * s], xv[1] = xp[8 * s + 4]; };
    auto give = [&](int s) { if (u < it.n && s < steps) bs[s & 1][u >> 3][0][(u & 7) * 4 + qa] = xv[0], bs[s & 1][u >> 3][1][(u & 7) * 4 + qa] = xv[1]; };
    uint32_t cv[2][4][2], sv[2];
    const uint8_t* wp = e + (size_t) (8 * q) * (LAT / 2) + r0 / 2 + 2 * g;
    auto fetch = [&](int s) {
        if (s >= steps) return;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int i = 0; i < 8; ++i) cv[h][i >> 1][i & 1] = *(const uint16_t*) (wp + (size_t) (s * 64 + 32 * h + i) * (LAT / 2));
            sv[h] = far.step[(size_t) (2 * s + h) * 96 + r0 / 8 + (g >> 1)];
        }
    };
    float c[2][4][4] = {};
    ask(0), fetch(0), give(0);
    __syncthreads();
    for (int s = 0; s < steps; ++s) {
        ask(s + 1);
        const uint4(*b)[2][32] = bs[s & 1];
        uint32_t w[2][4], z[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            z[h] = sv[h];
#pragma unroll
            for (int i = 0; i < 4; ++i) w[h][i] = cv[h][i][0] | cv[h][i][1] << 16;
        }
        fetch(s + 1);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint4 x[4];
#pragma unroll
            for (int n = 0; n < 4; ++n)
                if (n < np) x[n] = b[n][h][lane];
            // of rows 2 g, 2 g + 1, 16 + 2 g, 17 + 2 g
            uint32_t f[4];
            const uint32_t m = z[h] >> 4 * (g & 1);
            f[0] = near2(m & 3u), f[1] = near2(m >> 2 & 3u), f[2] = near2(m >> 8 & 3u), f[3] = near2(m >> 10 & 3u);
            const int k = 2 * s + h;
            if (odd[k >> 5] >> (k & 31) & 1u)
#pragma unroll 1
                for (uint32_t i = 0; i < far.n; ++i) {
                    const uint32_t v = far.list[4 + i], r = v & 1023u;
                    if ((v >> 10 & 63u) == k && r / 32 * 32 == r0 && (r & 14u) == 2 * g) f[(r >> 3 & 2u) + (r & 1u)] = far2(v >> 16);
                }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t v = w[h][i], d0 = code2<0>(v, f[0]), d1 = code2<2>(v, f[1]), d2 = code2<1>(v, f[2]), d3 = code2<3>(v, f[3]);
#pragma unroll
                for (int n = 0; n < 4; ++n)
                    if (n < np) {
                        const uint32_t y = i == 0 ? x[n].x : i == 1 ? x[n].y : i == 2 ? x[n].z : x[n].w;
                        mma(c[0][n], d0, d1, y), mma(c[1][n], d2, d3, y);
                    }
            }
        }
        give(s + 1);
        __syncthreads();
    }
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int v = 8 * n + 2 * q + l;
            if (v >= it.n) continue;
            float* to = out + (size_t) us[v] * LAT + r0 + 2 * g;
#pragma unroll
            for (int m = 0; m < 2; ++m) *(float2*) (to + 16 * m) = make_float2(c[m][n][l] * pow2((int) top[2 * m] - 134), c[m][n][2 + l] * pow2((int) top[2 * m + 1] - 134));
        }
#endif
}
#include "soft.cuh"
// y[t] = sum over the row's experts, in router order, of w out
// Weighted sums of each row's experts, in f16 with an exponent a row: that is what the cards exchange (NM84)
__global__ void __launch_bounds__(256) mix_k(const float* __restrict__ out, const float* __restrict__ w, uint32_t* __restrict__ o, int* __restrict__ ex) {
    __shared__ uint32_t sh[8];
    const int r = blockIdx.x, l = threadIdx.x;
    out += (size_t) r * TOP * LAT, w += r * TOP, o += (size_t) r * LAT / 2;
    float v[LAT / 256];
    uint32_t m = 0;
#pragma unroll
    for (int i = 0; i < LAT / 256; ++i) {
        v[i] = 0.f;
#pragma unroll
        for (int j = 0; j < TOP; ++j) v[i] = fmaf(out[(size_t) j * LAT + 256 * i + l], w[j], v[i]);
        m = max(m, __float_as_uint(v[i]) & 0x7fffffffu);
    }
    const int e = most(m, sh);
    const float d = pow2(14 - e);
#pragma unroll
    for (int i = 0; i < LAT / 256; ++i) {
        const float a = v[i] * d, b = __shfl_xor_sync(0xffffffffu, a, 1);
        if (!(l & 1)) o[128 * i + l / 2] = two(a, b);
    }
    if (l == 0) ex[r] = e - 14;
}
// Both cards' `mix_k`, added and normalised, as rows for `mm_k`. Which is whose does not change a bit: powers of two scale without rounding.
__global__ void __launch_bounds__(256) sums_k(const uint32_t* __restrict__ a, const int* __restrict__ ax, const uint32_t* __restrict__ b, const int* __restrict__ bx, const float* __restrict__ norm,
                                              uint32_t* __restrict__ o, int* __restrict__ ex, int t, float eps) {
    __shared__ uint32_t sh[8];
    const int r = blockIdx.x, l = threadIdx.x;
    if (r >= t) {
        for (int i = l; i < LAT / 2; i += 256) o[xat(r, 2 * i, LAT)] = 0;
        if (l == 0) ex[r] = 0;
        return;
    }
    a += (size_t) r * LAT / 2, b += (size_t) r * LAT / 2;
    const float pa = pow2(ax[r]), pb = pow2(bx[r]);
    float2 v[2] = {};
    float q = 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j)
        if (l + 256 * j < LAT / 2) {
            const float2 c = halves(a[l + 256 * j], pa), d = halves(b[l + 256 * j], pb);
            v[j] = make_float2(c.x + d.x, c.y + d.y);
            q += v[j].x * v[j].x + v[j].y * v[j].y;
        }
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) q += __shfl_xor_sync(0xffffffffu, q, i);
    if ((l & 31) == 0) ((float*) sh)[l >> 5] = q;
    __syncthreads();
    q = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) q += ((float*) sh)[i];
    __syncthreads();
    const float inv = rsqrtf(q / LAT + eps);
    uint32_t m = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j)
        if (l + 256 * j < LAT / 2) {
            v[j].x = bf(v[j].x * inv * norm[2 * (l + 256 * j)]), v[j].y = bf(v[j].y * inv * norm[2 * (l + 256 * j) + 1]);
            m = max(m, max(__float_as_uint(v[j].x) & 0x7fffffffu, __float_as_uint(v[j].y) & 0x7fffffffu));
        }
    const int e = most(m, sh);
    const float d = pow2(14 - e);
#pragma unroll
    for (int j = 0; j < 2; ++j)
        if (l + 256 * j < LAT / 2) o[xat(r, 2 * (l + 256 * j), LAT)] = two(v[j].x * d, v[j].y * d);
    if (l == 0) ex[r] = e - 14;
}
// The experts' inputs of some uses into page-locked host memory, 768 floats each: few blocks, beside what the card computes meanwhile
__global__ void __launch_bounds__(256) hand_k(const uint32_t* __restrict__ lat, const int* __restrict__ ex, const int* __restrict__ uses, float* __restrict__ host, int n) {
    __shared__ int row;
    const int l = threadIdx.x;
    for (int u = blockIdx.x; u < n; u += gridDim.x) {
        if (l == 0) row = uses[u] / TOP;
        __syncthreads();
        const int r = row;
        const float p = pow2(ex[r]);
        for (int i = l; i < LAT / 2; i += 256) ((float2*) (host + (size_t) u * LAT))[i] = halves(lat[(size_t) r * LAT / 2 + i], p);
        __syncthreads();
    }
}
// out [uses[i]][768] = v [i][768], read from page-locked host memory; without v: zero
__global__ void place_k(float* __restrict__ out, const int* __restrict__ uses, const float* __restrict__ v) {
    float* o = out + (size_t) uses[blockIdx.x] * LAT;
    for (int i = threadIdx.x; i < LAT; i += 256) o[i] = v ? v[(size_t) blockIdx.x * LAT + i] : 0.f;
}
// Half slots of the pool: what is in pairs[i].x goes to pairs[i].y; no half is named twice. `pairs`: page-locked host memory
constexpr int MOVERS = 4;   // blocks a half
__global__ void __launch_bounds__(256) move_k(uint4* __restrict__ pool, const int2* __restrict__ pairs, int quads) {
    __shared__ int2 sh;
    if (threadIdx.x == 0) sh = pairs[blockIdx.y];
    __syncthreads();
    const uint4* from = pool + (size_t) sh.x * quads;
    uint4* to = pool + (size_t) sh.y * quads;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < quads; i += 256 * MOVERS) to[i] = from[i];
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
// Up to 16 rows through one or two 8-bit matrices (NM66), y [t][rows]. Inputs: in8.cuh, P panels of eight rows; FEW: at most four rows, the other lanes have nothing to load. One
// block for 16 rows of the matrix, S warps with a part of its columns each. Reading the matrix is all that counts: with inputs in VRAM instead of a copy in each block's shared memory
// and few registers there is work for the whole card until the end, and 1 row takes as long as 8. Order of the matrix: `pack8` in src/nemo.rs.
struct By8 {
    const uint4* w;
    const uint16_t* s;
    float* y;
    int rows;
    uint32_t base;
    int round;
};
// The sums of 16 rows (`band` of a) with up to 8 P rows of inputs, in the block's first warp (true there): o [panel][4], lane 4 g + q: rows g and g + 8 of the band, inputs 2 q and
// 2 q + 1 of the panel. red [S - 1][32][4 P]: shared memory. S warps share the columns.
template <int S, int P, bool FEW>
__device__ __forceinline__ bool mul8_sums(const By8& a, int band, float (*red)[32][P * 4], const uint4* __restrict__ x, const float4* __restrict__ e, int k, float (&o)[P][4]) {
#pragma unroll
    for (int i = 0; i < P * 4; ++i) o[i >> 2][i & 3] = 0.f;
#if TC
    const int lane = threadIdx.x & 31, part = threadIdx.x >> 5, G = k / 32, q = lane & 3, g = lane >> 2;
    const uint4* __restrict__ w = a.w + (size_t) band * G * 32 + lane;
    const uint16_t* __restrict__ s = a.s + (size_t) band * 8 * G + g * G;
    // whole pairs of groups: their scales are one word
    const int from = G / 2 * part / S * 2, to = G / 2 * (part + 1) / S * 2;
    for (int c = from; c < to; c += 2) {
        uint4 v[2], b[P][2];
        float4 f[P][2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            v[i] = w[(size_t) (c + i) * 32];
#pragma unroll
            for (int p = 0; p < P; ++p) {
                b[p][i] = make_uint4(0, 0, 0, 0);
                if (!FEW || g < 4) b[p][i] = x[(size_t) (p * G + c + i) * 32 + lane];
                f[p][i] = e[(size_t) (p * G + c + i) * 4 + q];
            }
        }
        const uint32_t h = *(const uint32_t*) (s + c);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t u[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
            const float s0 = scale8(h >> 16 * i, a.base), s1 = scale8(h >> (16 * i + 8), a.base);
#pragma unroll
            for (int p = 0; p < P; ++p) {
                const uint32_t d[4] = {b[p][i].x, b[p][i].y, b[p][i].z, b[p][i].w};
                const float4 m = f[p][i];
                float r[4] = {m.z, m.w, m.z, m.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) mma1(r, (u[j] & 0x00ff00ffu) | 0x64006400u, ((u[j] >> 8) & 0x00ff00ffu) | 0x64006400u, d[j]);
                o[p][0] = fmaf(r[0] * s0, m.x, o[p][0]), o[p][1] = fmaf(r[1] * s0, m.y, o[p][1]), o[p][2] = fmaf(r[2] * s1, m.x, o[p][2]), o[p][3] = fmaf(r[3] * s1, m.y, o[p][3]);
            }
        }
    }
    if (part)
#pragma unroll
        for (int i = 0; i < P * 4; ++i) red[part - 1][lane][i] = o[i >> 2][i & 3];
    __syncthreads();
    if (part) return false;
#pragma unroll
    for (int p = 0; p < S - 1; ++p)
#pragma unroll
        for (int i = 0; i < P * 4; ++i) o[i >> 2][i & 3] += red[p][lane][i];
    return true;
#else
    return false;
#endif
}
template <int S, int P, bool FEW>
__global__ void __launch_bounds__(S * 32) mul8_k(By8 a, By8 second, const uint4* __restrict__ x, const float4* __restrict__ e, int k, int t) {
    __shared__ float red[S - 1][32][P * 4];
    int band = blockIdx.x;
    if (band * 16 >= a.rows) band -= (a.rows + 15) / 16, a = second;
    float o[P][4];
    if (!mul8_sums<S, P, FEW>(a, band, red, x, e, k, o)) return;
    const int q = threadIdx.x & 3, g = threadIdx.x >> 2;
#pragma unroll
    for (int i = 0; i < P * 4; ++i) {
        const int u = (i >> 2) * 8 + 2 * q + (i & 1), r = band * 16 + g + ((i >> 1) & 1) * 8;
        if (u < t && r < a.rows) a.y[(size_t) u * a.rows + r] = a.round ? bf(o[i >> 2][i & 3]) : o[i >> 2][i & 3];
    }
}
#include "soft8.cuh"
#include "soft4.cuh"
#include "soft_few.cuh"
#include "soft_byte.cuh"
// The product that ends a mixer or a feed-forward, with the exchange of its addend and all that follows it (NM106): blocks 0 .. t - 1 have a row each (`xwrite_row`), the others
// multiply. Those pack their results for the other card (xpack.cuh) and put them to `own` in this card's memory; a row's block sends on what has come. So most of the way through PCIe
// is over when the last rows are done, and no kernel has to start in between. A row's block writes the next products' inputs over this one's only when it has all of its row: by
// then every other block has read them. Up to 8 rows.
struct Close {
    float* h;
    int4 *own, *tx;
    const int4* rx;
    int* late;
    const float *u, *keep, *wr;
    Next n0, n1;
    Gate gate;
    int mark;
    float eps;
};
template <int N, bool FEW>
__global__ void __launch_bounds__(384, 2) mulx_k(By8 a, const uint4* __restrict__ x, const float4* __restrict__ e, int k, int t, Close c) {
    __shared__ float red[11][32][4];
    if ((int) blockIdx.x < t) {
        xwrite_row<N>(blockIdx.x, &red[0][0][0], c.h, nullptr, c.own, c.tx, c.rx, c.late, c.mark, c.u, c.keep, c.wr, c.n0, c.n1, t, c.eps, c.gate);
        return;
    }
    const int band = blockIdx.x - t, q = threadIdx.x & 3, g = threadIdx.x >> 2;
    float o[1][4];
    if (!mul8_sums<12, 1, FEW>(a, band, red, x, e, k, o)) return;
#pragma unroll
    for (int i = 0; i < 4; ++i) {   // as `xpack`; a value's eight neighbours are in lanes 4 apart
        const float v = o[0][i];
        float m = fabsf(v);
#pragma unroll
        for (int l = 16; l > 2; l >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, l));
        const int ex = min(max(__float_as_int(m) >> 23, 13), 254), v0 = min(__float2int_rn(v * __int_as_float((266 - ex) << 23)), 8191), v1 = __shfl_xor_sync(0xffffffffu, v0, 4);
        const int u = 2 * q + (i & 1);
        if (g & 1 || u >= t) continue;
        int* to = (int*) (c.own + (size_t) u * (a.rows / 8) + band * 2 + (i >> 1)) + g / 2;
        *(volatile int*) to = v0 << 18 | (v1 & 0x3fff) << 4 | (ex >> g & 3) << 1 | c.mark;
    }
}
// Inputs of the output layer, and of 8-bit products whose maker did not pack them, as in8.cuh says. sq, if any: [panel][group][row of the panel] sums of their squares.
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
// The output layer in two passes (NM36): the 8-bit matrix lies there as two planes, the upper four bits of every byte and the lower four. This kernel is a product with 8-bit weights on the upper
// plane alone, half the bytes: v = 16 hi + lo - 128 counts as 16 hi + 7.5 - 128. What is missing, sum (lo - 7.5) x scale, behaves like noise with the deviation
// sqrt(16^2 / 12 sum over groups of scale^2 |x|^2) (measured on the model: at most 5.7 of those in 67 million values); wide = SIGMAS of them. most[t] = the largest
// y - wide of the row, as a sortable integer: only values with y + wide >= most can be the largest, and `refine_k` computes those exactly.
// Planes: [band][group][lane] 8 bytes; a byte of the first word holds word 0's nibble (high) and word 1's (low) of `pack8`'s layout, of the second words 2 and 3.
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
// `mv4_k` for five to eight rows, whose inputs are packed first (in8.cuh): the same bits.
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
__global__ void __launch_bounds__(256) kth_k(const int* __restrict__ low, int n, int K, int* __restrict__ most, const float* __restrict__ within) {
    __shared__ uint32_t v[BARS];
    __shared__ int part[8];
    const int id = threadIdx.x;
    for (int i = id; i < n; i += 256) v[i] = (uint32_t) low[blockIdx.x * n + i] ^ 0x80000000u;
    __syncthreads();
    uint32_t cur = 0, top = 0;
    if (within) {
        // the largest of all, for sure; what is further below it is of no interest
        for (int i = id; i < n; i += 256) top = max(top, v[i]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) top = max(top, __shfl_xor_sync(0xffffffffu, top, o));
        if ((id & 31) == 0) part[id >> 5] = (int) top;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) top = max(top, (uint32_t) part[i]);
        __syncthreads();
    }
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
    if (id == 0) {
        int bar = (int) (cur ^ 0x80000000u);
        if (within) bar = max(bar, sortable(__int_as_float(sortable(__int_as_float((int) (top ^ 0x80000000u)))) - *within));
        most[blockIdx.x] = bar;
    }
}
// A row's codes are whole bytes of words it shares with the row eight further, so rows can be written side by side.
__global__ void __launch_bounds__(256) head_copy_k(uint8_t* hi, uint8_t* lo, uint8_t* s, int* names, const int* at) {
    constexpr int G = 3072 / 32;
    const int from = at[3 * blockIdx.x], to = at[3 * blockIdx.x + 1], a = from % 16 / 8, b = to % 16 / 8;
    for (int i = threadIdx.x; i < G * 8; i += 256) {
        // word i % 8 of group i / 8, in both planes
        const size_t x = ((((size_t) (from / 16) * G + i / 8) * 32 + from % 8 * 4) * 2 + i % 8) * 4, y = ((((size_t) (to / 16) * G + i / 8) * 32 + to % 8 * 4) * 2 + i % 8) * 4;
        hi[y + b] = hi[x + a], hi[y + b + 2] = hi[x + a + 2], lo[y + b] = lo[x + a], lo[y + b + 2] = lo[x + a + 2];
        if (i < G) s[(((size_t) (to / 16) * 8 + to % 8) * G + i) * 2 + b] = s[(((size_t) (from / 16) * 8 + from % 8) * G + i) * 2 + a];
    }
    if (threadIdx.x == 0) names[to] = at[3 * blockIdx.x + 2];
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
// two BF16 values to f16 times 2^KS; below 2^-(14 + KS) they become 0; the caller vouches for |v| < 2^(16 - KS)
constexpr int KS = 11;
__device__ __forceinline__ uint32_t keys2(uint32_t w) {
    constexpr uint32_t H = 0x80008000u, B = (uint32_t) (127 - 15 - KS) << 7;
    const uint32_t r = (w | H) - (B | B << 16), g = r & H;
    return ((r & (g - (g >> 15))) << 3) | (w & H);
}
// The choice from a list (NM79): SAMPLE of a row's scores, spread evenly, give a bound that its k best lie above (`bound_k`); the scoring lists what does, LIST at most.
constexpr int SAMPLE = 4096, LIST = 6144;
struct Listed {
    float* samp;     // [rows][SAMPLE], where the scores of all keys go afterwards
    float2* lim;     // [rows]: the bound, classes of the list a unit of score
    uint2* list;     // [rows][LIST]: position, score
    int* cnt;        // [rows]
};
// M: tiles of two rows; SP: panels of 16 keys a warp; KIND 0: the scores of all keys, 1: and the lists, 2: the sample's scores.
// The queries [rows][IH][128] become f16, each by its power of two, as [query / 8][step][lane]: the lane's (32 q + 2 step, g), (.. + 1, g). Each block of the kinds 0 and 2 does that
// itself (NM110), and the first one leaves them, with their powers, for kind 1.
template <int M, int SP, int KIND>
__global__ void __launch_bounds__(256) iscore_tc_k(const float* raw, uint32_t* q, int* ex, const float* __restrict__ w, const uint16_t* __restrict__ keys, float* __restrict__ score, int stride, const int* __restrict__ at, int rows, Listed li) {
#if TC
    __shared__ __align__(16) uint32_t qs[M * 16 * 32];
    __shared__ float ws[M * 8], ls[M * 2];
    const int pos = *at, n = KIND == 2 ? SAMPLE : pos + rows, id = threadIdx.x, lane = id & 31, g = lane >> 2, c4 = lane & 3;
    const int first = blockIdx.x * (256 / 32) * SP * 16;
    if (first >= n) return;
    if (KIND != 1) {
#pragma unroll 1
        for (int r = id >> 5; r < M * 8; r += 8) {
            const float4 a = r < rows * IH ? ((const float4*) raw)[r * (ID / 4) + lane] : float4{};
            const float v[4] = {a.x, a.y, a.z, a.w};
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
            for (int i = 16; i > 0; i >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, i));
            const int e = m > 0.f ? (int) (__float_as_uint(m) >> 23) - 127 : 0;
            const float f = pow2(14 - e);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int l = 4 * lane + 2 * j, o = (r / 8 * 16 + ((l & 31) >> 1)) * 32 + (l >> 5) + (r & 7) * 4;
                const uint32_t h = (uint32_t) __half_as_ushort(__float2half_rn(v[2 * j] * f)) | (uint32_t) __half_as_ushort(__float2half_rn(v[2 * j + 1] * f)) << 16;
                qs[o] = h;
                if (blockIdx.x == 0) q[o] = h;
            }
            if (lane == 0) {
                ws[r] = r < rows * IH ? w[r] * 0.044194173824159216f * pow2(e - 14 - KS) : 0.f;
                if (blockIdx.x == 0) ex[r] = e - 14;
            }
        }
    } else {
        for (int i = id; i < M * 16 * 32 / 4; i += 256) ((uint4*) qs)[i] = ((const uint4*) q)[i];
        if (id < M * 8) ws[id] = id >= rows * IH ? 0.f : w[id] * 0.044194173824159216f * pow2(ex[id] - KS);
    }
    if (KIND == 1 && id < 2 * M) ls[id] = id < rows ? li.lim[id].x : INFINITY;
    __syncthreads();
    auto where = [&](int i) { return KIND == 2 ? (int) ((2u * i + 1) * (uint32_t) (pos + 1) / (2 * SAMPLE)) : i; };
#pragma unroll 1
    for (int p = 0; p < SP; ++p) {
        const int k0 = first + ((id >> 5) * SP + p) * 16;
        if (k0 >= n) return;
        const uint4 *a0 = (const uint4*) (keys + (size_t) where(k0 + g) * ID + c4 * 32), *a1 = (const uint4*) (keys + (size_t) where(k0 + g + 8) * ID + c4 * 32);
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
                float* o = KIND == 2 ? li.samp + (size_t) t * SAMPLE + k0 + g : score + (size_t) t * stride + k0 + g;
                if (k0 + g < n) o[0] = s0;
                if (k0 + g + 8 < n) o[8] = s1;
            }
            if (KIND == 1) {   // row t sees its own key and those before
                const int last = pos + t;
                const uint32_t b0 = __ballot_sync(0xffffffffu, !(c4 & 1) && k0 + g <= last && s0 >= ls[t]), b1 = __ballot_sync(0xffffffffu, !(c4 & 1) && k0 + g + 8 <= last && s1 >= ls[t]);
                if (b0 | b1) {
                    const uint32_t row = 0x11111111u << (c4 & 2), bit = 1u << lane;
                    const int n0 = __popc(b0 & row), n1 = __popc(b1 & row);
                    int o = 0;
                    if (g == 0 && !(c4 & 1) && n0 + n1) o = atomicAdd(li.cnt + t, n0 + n1);
                    o = __shfl_sync(0xffffffffu, o, c4 & 2);
                    const int i0 = o + __popc(b0 & row & (bit - 1)), i1 = o + n0 + __popc(b1 & row & (bit - 1));
                    if ((b0 & bit) && i0 < LIST) li.list[(size_t) t * LIST + i0] = make_uint2(k0 + g, __float_as_uint(s0));
                    if ((b1 & bit) && i1 < LIST) li.list[(size_t) t * LIST + i1] = make_uint2(k0 + g + 8, __float_as_uint(s1));
                }
            }
        }
    }
#endif
}
// As select_k (NM56), in three rounds over the scores instead of six: 4,096 classes by a score's upper 12 bits, then those of the class the k-th is in, exactly, then the output.
constexpr int SC = 4096;
// ---- attention on the tensor cores (NM78): the scores, weights and sums of all heads of a row over 128 of its keys, a block; `amerge_k` puts the parts together. Queries, keys and
// values hold BF16 values, which fit f16 exactly once scaled; a weight is two f16 (22 bits), so the sums are as good as f32's.
constexpr int AK = 128, AH = 16, APART = 256 + 2;
// two BF16 values as f16 times 2^s, b = (127 - 15 - s) << 7 in both halves; what is too small for f16 becomes 0
__device__ __forceinline__ uint32_t bf2h(uint32_t w, uint32_t b) {
    constexpr uint32_t H = 0x80008000u;
    const uint32_t r = (w | H) - b, g = r & H;
    return ((r & (g - (g >> 15))) << 3) | (w & H);
}
// H tiles of 8 heads. The grid's x is the row: neighbours choose mostly the same keys, which are then in the card's cache.
template <int H>
__global__ void __launch_bounds__(256) attn_tc_k(const float* __restrict__ q, const uint16_t* __restrict__ keys, const uint16_t* __restrict__ vals, const int* __restrict__ sel, float* __restrict__ part,
                                                 int nh, const int* __restrict__ at, int k, int parts, uint32_t kb, uint32_t vb, float ks, float vs) {
#if TC
    __shared__ __align__(16) uint32_t sh[2 * 32 * 32];   // the queries [tile of 8][step][lane]; then the weights' upper parts [head][key / 2], then their lower parts
    __shared__ float qe[AH], mx[8 * AH], ws[8 * AH];
    __shared__ int ps[AK];
    const int t = blockIdx.x, part0 = blockIdx.y, id = threadIdx.x, lane = id & 31, wid = id >> 5, g = lane >> 2, c4 = lane & 3;
    const int i0 = part0 * AK, n = sel ? min(k, *at + t + 1) : *at + t + 1;
    if (id < AK) ps[id] = i0 + id >= n ? 0 : sel ? sel[(size_t) t * k + i0 + id] : i0 + id;
    // a warp takes H queries: each to f16 by its power of two. Lane 4 g + q multiplies columns 64 q .. 64 q + 63, two a step.
#pragma unroll
    for (int j = 0; j < H; ++j) {
        const int h = H * wid + j;
        float v[8] = {}, m = 0.f;
        if (h < nh) {
            const float4* x = (const float4*) (q + ((size_t) t * nh + h) * 256) + 2 * lane;
            const float4 a = x[0], b = x[1];
            v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[i]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const int e = m > 0.f ? (int) (__float_as_uint(m) >> 23) - 127 : 0;
        const float f = pow2(14 - e);
#pragma unroll
        for (int i = 0; i < 4; ++i) sh[((h >> 3) * 32 + (lane & 7) * 4 + i) * 32 + (h & 7) * 4 + (lane >> 3)] = two(v[2 * i] * f, v[2 * i + 1] * f);
        if (lane == 0) qe[h] = pow2(e - 14) * ks;
    }
    __syncthreads();
    // scores of 16 keys a warp: s[tile][..] = (key g, heads 2 q and 2 q + 1), (key g + 8, the same)
    float s[H][4] = {};
    const int key0 = 16 * wid + g;
    // the values too: a block has its data after one wait for the memory instead of five (NM110)
    uint2 xs[AK / 8], ys[AK / 8];
#pragma unroll
    for (int b = 0; b < AK / 8; ++b) {
        xs[b] = *(const uint2*) (vals + (size_t) ps[8 * b + 2 * c4] * 256 + 32 * wid + 4 * g);
        ys[b] = *(const uint2*) (vals + (size_t) ps[8 * b + 2 * c4 + 1] * 256 + 32 * wid + 4 * g);
    }
    {
        const uint4 *a0 = (const uint4*) (keys + (size_t) ps[key0] * 256 + 64 * c4), *a1 = (const uint4*) (keys + (size_t) ps[key0 + 8] * 256 + 64 * c4);
        uint4 u[8], v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) u[i] = a0[i], v[i] = a1[i];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const uint4 x = u[i >> 2], y = v[i >> 2];
            const uint32_t a = bf2h((i & 3) == 0 ? x.x : (i & 3) == 1 ? x.y : (i & 3) == 2 ? x.z : x.w, kb), b = bf2h((i & 3) == 0 ? y.x : (i & 3) == 1 ? y.y : (i & 3) == 2 ? y.z : y.w, kb);
            mma(s[0], a, b, sh[i * 32 + lane]);
            if (H == 2) mma(s[H - 1], a, b, sh[(32 + i) * 32 + lane]);
        }
    }
    const bool in[2] = {i0 + key0 < n, i0 + key0 + 8 < n};
#pragma unroll
    for (int j = 0; j < 4 * H; ++j) {
        const int h = (j >> 2) * 8 + 2 * c4 + (j & 1);
        float& x = s[j >> 2][j & 3];
        x = in[j >> 1 & 1] ? x * qe[h] : -INFINITY;
    }
#pragma unroll
    for (int j = 0; j < 2 * H; ++j) {   // the warp's largest of each head
        float m = fmaxf(s[j >> 1][j & 1], s[j >> 1][2 + (j & 1)]);
#pragma unroll
        for (int o = 16; o > 2; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (g == 0) mx[wid * AH + (j >> 1) * 8 + 2 * c4 + (j & 1)] = m;
    }
    __syncthreads();
    uint16_t *hi = (uint16_t*) sh, *lo = hi + 8 * H * AK;
#pragma unroll
    for (int j = 0; j < 2 * H; ++j) {
        const int h = (j >> 1) * 8 + 2 * c4 + (j & 1);
        float m = mx[h], w = 0.f;
#pragma unroll
        for (int i = 1; i < 8; ++i) m = fmaxf(m, mx[i * AH + h]);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float x = s[j >> 1][2 * i + (j & 1)], e = x > -INFINITY ? expf(x - m) : 0.f, f = e * 16384.f;
            const __half a = __float2half_rn(f);
            hi[h * AK + key0 + 8 * i] = __half_as_ushort(a), lo[h * AK + key0 + 8 * i] = __half_as_ushort(__float2half_rn(f - __half2float(a)));
            w += e;
        }
#pragma unroll
        for (int o = 16; o > 2; o >>= 1) w += __shfl_xor_sync(0xffffffffu, w, o);
        if (g == 0) ws[wid * AH + h] = w;
        if (g == 0 && wid == 0 && h < nh) part[(((size_t) t * nh + h) * parts + part0) * APART + 256] = m;
    }
    __syncthreads();
    if (id < nh) {
        float w = ws[id];
#pragma unroll
        for (int i = 1; i < 8; ++i) w += ws[i * AH + id];
        part[(((size_t) t * nh + id) * parts + part0) * APART + 257] = w;
    }
    // sums: 32 columns a warp, [16 rows][8 keys] x [8 keys][8 columns], the rows 16 heads' weights, or 8 heads' upper and lower parts; lane 4 g + q reads the columns 4 g .. 4 g + 3 of keys 2 q and 2 q + 1, one for each of four tiles
    float d[4][4] = {};
    const uint32_t *hi2 = (const uint32_t*) hi, *lo2 = (const uint32_t*) lo;
#pragma unroll
    for (int b = 0; b < AK / 8; b += 4) {
        uint2 x[4], y[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = xs[b + j], y[j] = ys[b + j];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int o = 4 * (b + j) + c4;
            const uint32_t h0 = hi2[g * (AK / 2) + o], h1 = hi2[(g + 8) * (AK / 2) + o], l0 = H == 2 ? lo2[g * (AK / 2) + o] : 0, l1 = H == 2 ? lo2[(g + 8) * (AK / 2) + o] : 0;
            const uint32_t v[4] = {(x[j].x & 0xffffu) | y[j].x << 16, x[j].x >> 16 | (y[j].x & 0xffff0000u), (x[j].y & 0xffffu) | y[j].y << 16, x[j].y >> 16 | (y[j].y & 0xffff0000u)};
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const uint32_t w = bf2h(v[f], vb);
                mma(d[f], h0, h1, w);
                if (H == 2) mma(d[f], l0, l1, w);
            }
        }
    }
    // (row g, columns 8 q .. 8 q + 7), (row g + 8, the same)
#pragma unroll
    for (int j = 0; j < H; ++j) {
        const int h = g + 8 * j;
        if (h >= nh) continue;
        auto v = [&](int f, int i) { return (H == 2 ? d[f][2 * j + i] : d[f][i] + d[f][2 + i]) * vs; };
        float2* o = (float2*) (part + (((size_t) t * nh + h) * parts + part0) * APART + 32 * wid + 8 * c4);
        o[0] = make_float2(v(0, 0), v(1, 0)), o[1] = make_float2(v(2, 0), v(3, 0)), o[2] = make_float2(v(0, 1), v(1, 1)), o[3] = make_float2(v(2, 1), v(3, 1));
    }
#endif
}
// Of 32 * per counts the place from which those behind it and it reach r; r: how much is left for it. For a whole warp.
__device__ __forceinline__ int reach(const uint32_t* c, int per, int& r) {
    const int lane = threadIdx.x & 31;
    int mine = 0;
    for (int j = 0; j < per; ++j) mine += c[(31 - lane) * per + j];
    int pre = mine;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, pre, o);
        if (lane >= o) pre += v;
    }
    const uint32_t there = __ballot_sync(0xffffffffu, pre >= r);
    const int l = there ? __ffs(there) - 1 : 31;
    r -= __shfl_sync(0xffffffffu, pre - mine, l);
    const uint32_t* p = c + (31 - l) * per;
    int j = per - 1;
    while (j > 0 && (int) p[j] < r) r -= p[j--];
    return (31 - l) * per + j;
}
// Row blockIdx.x's bound: of the sample's scores the one 4 standard deviations behind the place where the k-th best of all is to be expected
__global__ void __launch_bounds__(512) bound_k(const float* __restrict__ samp, float2* __restrict__ lim, int* __restrict__ cnt, const int* __restrict__ at, int k) {
    __shared__ uint32_t hist[SC], sum[32];
    __shared__ float lo[16], hi[16];
    const int t = blockIdx.x, id = threadIdx.x, lane = id & 31, wid = id >> 5;
    float v[SAMPLE / 512], a = INFINITY, z = -INFINITY;
#pragma unroll
    for (int j = 0; j < SAMPLE / 512; ++j) v[j] = samp[(size_t) t * SAMPLE + id + 512 * j], a = fminf(a, v[j]), z = fmaxf(z, v[j]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fminf(a, __shfl_xor_sync(0xffffffffu, a, o)), z = fmaxf(z, __shfl_xor_sync(0xffffffffu, z, o));
    if (lane == 0) lo[wid] = a, hi[wid] = z;
    for (int i = id; i < SC; i += 512) hist[i] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 16; ++i) a = fminf(a, lo[i]), z = fmaxf(z, hi[i]);
    const float f = z > a ? (SC - 1) / (z - a) : 0.f;
#pragma unroll
    for (int j = 0; j < SAMPLE / 512; ++j) atomicAdd(&hist[min((int) ((v[j] - a) * f), SC - 1)], 1u);
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t m = 0;
        for (int i = lane; i < 128; i += 32) m += hist[(2 * wid + h) * 128 + i];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m += __shfl_xor_sync(0xffffffffu, m, o);
        if (lane == 0) sum[2 * wid + h] = m;
    }
    __syncthreads();
    if (wid == 0) {
        const float e = (float) SAMPLE * k / (*at + t + 1);
        int r = min((int) (e + 4.f * sqrtf(e)) + 3, SAMPLE);
        const int g = reach(sum, 1, r), c = g * 128 + reach(hist + g * 128, 4, r);
        const float b = f > 0.f ? a + c / f : a;
        if (lane == 0) lim[t] = make_float2(b, z > b ? (SC - 2) / (z - b) : 0.f), cnt[t] = 0;
    }
}
// The k best of row t's list, in the order of their positions; false: too many equal ones. `hist`: 2 SC words, one a 32 positions
__device__ __forceinline__ bool from_list(const Listed& li, int t, int n, int m, int k, int* __restrict__ out, uint32_t* hist, uint32_t* best, int* cnt, uint32_t* some) {
    __shared__ uint2 mem[1024];
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5;
    const float2 lim = li.lim[t];
    uint2 e[LIST / 1024];
    int c[LIST / 1024];
#pragma unroll
    for (int j = 0; j < LIST / 1024; ++j) {
        const int i = id + 1024 * j;
        e[j] = i < m ? li.list[(size_t) t * LIST + i] : make_uint2(0, 0);
        c[j] = i < m ? max(0, (int) fminf((__uint_as_float(e[j].y) - lim.x) * lim.y, SC - 1)) : -1;
    }
#pragma unroll
    for (int j = 0; j < SC / 1024; ++j) hist[id + 1024 * j] = 0;
    if (id == 0) *some = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < LIST / 1024; ++j)
        if (c[j] >= 0) atomicAdd(&hist[c[j]], 1u);
    __syncthreads();
    uint32_t s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) s += hist[wid * 128 + lane + 32 * i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) best[wid] = s;
    __syncthreads();
    int r = k;
    const int g = reach(best, 1, r), cl = g * 128 + reach(hist + g * 128, 4, r);
    __syncthreads();
    // from here on `hist` holds a bit for every position; the class in which the k-th lies, on its own
    for (int i = id; i < (n + 31) / 32; i += 1024) hist[i] = 0;
#pragma unroll
    for (int j = 0; j < LIST / 1024; ++j)
        if (c[j] == cl) {
            const uint32_t q = atomicAdd(some, 1u);
            if (q < 1024) mem[q] = e[j];
        }
    __syncthreads();
    const int own = *some;
    if (own > 1024) return false;
#pragma unroll
    for (int j = 0; j < LIST / 1024; ++j)
        if (c[j] > cl) atomicOr(&hist[e[j].x >> 5], 1u << (e[j].x & 31));
    if (id < own) {
        const uint2 v = mem[id];
        const uint32_t a = okey(__uint_as_float(v.y));
        int before = 0;
        for (int i = 0; i < own; ++i) {
            const uint32_t b = okey(__uint_as_float(mem[i].y));
            before += b > a || (b == a && mem[i].x < v.x);
        }
        if (before < r) atomicOr(&hist[v.x >> 5], 1u << (v.x & 31));
    }
    __syncthreads();
    const int words = (n + 31) / 32, run = (words + 1023) / 1024 * 32, a = min(words, wid * run), z = min(words, a + run);
    int mine = 0;
    for (int i = a + lane; i < z; i += 32) mine += __popc(hist[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mine += __shfl_xor_sync(0xffffffffu, mine, o);
    if (lane == 0) cnt[wid] = mine;
    __syncthreads();
    int o = lane < wid ? cnt[lane] : 0;
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) o += __shfl_xor_sync(0xffffffffu, o, i);
    for (int i = a; i < z; i += 32) {
        uint32_t w = i + lane < z ? hist[i + lane] : 0u;
        int q = __popc(w);
        const int p = q;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, q, d);
            if (lane >= d) q += v;
        }
        for (int j = o + q - p; w; w &= w - 1) out[j++] = (i + lane) * 32 + __ffs(w) - 1;
        o += __shfl_sync(0xffffffffu, q, 31);
    }
    return true;
}
template <bool LISTS>
__global__ void __launch_bounds__(1024) select3_k(const float* __restrict__ score, int stride, int* __restrict__ sel, const int* __restrict__ at, int k, Listed li) {
    const int pos = *at;
    __shared__ uint32_t hist[LISTS ? 2 * SC : SC], pre, rem, some, sub[256];
    __shared__ int cnt[32], wide;
    __shared__ uint32_t best[32];
    const int t = blockIdx.x, n = pos + t + 1, id = threadIdx.x, lane = id & 31, wid = id >> 5;
    const float* s = score + (size_t) t * stride;
    if (n <= k) {
        for (int i = id; i < n; i += 1024) sel[(size_t) t * k + i] = i;
        return;
    }
    if (LISTS) {
        const int m = li.cnt[t];
        if (m >= k && m <= LIST && n <= 32 * 2 * SC && from_list(li, t, n, m, k, sel + (size_t) t * k, hist, best, cnt, &some)) return;
        __syncthreads();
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
// WM_NEMO_SOFT: 1 takes soft.cuh on every card, 0 on none; unset: where there are no tensor cores
static bool soft() {
    static const int v = [] { const char* e = getenv("WM_NEMO_SOFT"); return e ? e[0] != '0' : -1; }();
    return v < 0 ? wm_cc() < 75 : v != 0;
}
// whether prompts can go in chunks: on tensor cores, or with soft.cuh
int nemo_chunks() { return wm_cc() >= 75 || soft(); }
int nemo_soft() { return soft(); }
int nemo_trial();
// WM_NEMO_BYTES: which products of prompt chunks take inputs of 8 bits (soft_byte.cuh), 1: those with the main matrices, 2: the experts' first, 3: both; unset: none. set: a test's choice, -1: only
// asks. `nemo_trial` 8 + that number: the same within one load
int nemo_narrow(int set) {
    static int v = [] { const char* e = getenv("WM_NEMO_BYTES"); return e ? atoi(e) & 3 : 0; }();
    if (set >= 0) v = set & 3;
    const int t = nemo_trial();
    return !soft() ? 0 : t & 8 ? t & 3 : v;
}
// tests: the number in the file WM_TRIAL names, read anew every time, chooses between two ways within one load; 0 is what runs in service. 1: the kernels from before UR5K-59
// to 63; 16: `nemo_pick` from before UR5K-66; 32: attention by heads, as before UR5K-68; 8: `nemo_narrow`; the last three can be added. Unset: nothing is read
int nemo_trial() {
    static const char* const f = getenv("WM_TRIAL");
    int v = 0;
    if (FILE* p = f ? fopen(f, "r") : nullptr) {
        if (fscanf(p, "%d", &v) != 1) v = 0;
        fclose(p);
    }
    return v;
}
// inputs for nemo_mul8 out of plain ones; x at 8 bytes
int nemo_pack8(const float* x, uint32_t* p, int k, int t, void* s) {
    if (k % 256 || (size_t) x % 8) return (int) cudaErrorInvalidValue;
    prep8_k<<<t, 256, 0, AT(s)>>>(x, (uint4*) p, in8_sums(p, k, t), nullptr, 1152.f, k, t);
    return (int) cudaGetLastError();
}
// What a block of a big product asks for at once, 11 KB, already keeps an SM's share of the memory busy. More blocks add nothing but a queue in which every other kernel's reads wait
// as well: 6 us each instead of 1.5 (NM105). So with up to eight rows a block takes so much of the SM's shared memory that no second one fits; smaller kernels still do.
size_t alone() {
    static const size_t n = [] { const char* v = getenv("WM_NEMO_ALONE"); return v && *v == '0' ? 0 : 28000; }();
    return n;
}
// t <= 16 rows of packed inputs through one matrix, or through two at once (rows2 > 0)
int nemo_mul8(const uint32_t* w, const uint8_t* sc, float* y, int rows, uint32_t base, int round, const uint32_t* w2, const uint8_t* sc2, float* y2, int rows2, uint32_t base2, int round2,
              uint32_t* p, int k, int t, void* s) {
    if (k % 256 || t < 1 || t > 16) return (int) cudaErrorInvalidValue;
    const By8 a = {(const uint4*) w, (const uint16_t*) sc, y, rows, base, round}, b = {(const uint4*) w2, (const uint16_t*) sc2, y2, rows2, base2, round2};
    const float4* e = (const float4*) in8_sums(p, k, t);
    if (soft()) {
        const int many = rows + rows2 >= 8192 ? 4 : 1, g = blocks(rows, 32 * many) + blocks(rows2, 32 * many);
        for (int r = 0; r < t;) {
            const int c = min(4, t - r);
#define M8(T, K) mul8_soft_k<T, K><<<g, 512, 0, AT(s)>>>(a, b, (const uint4*) p, (const float*) e, k, r, many)
            if (k > 3072 && c == 4) mul8_wide_k<<<blocks(rows, 32) + blocks(rows2, 32), 512, 0, AT(s)>>>(a, b, (const uint4*) p, (const float*) e, k, r);
            else if (k > 3072) c == 1 ? M8(1, 6144) : c == 2 ? M8(2, 6144) : M8(3, 6144);
            else c == 1 ? M8(1, 3072) : c == 2 ? M8(2, 3072) : c == 3 ? M8(3, 3072) : M8(4, 3072);
#undef M8
            r += c;
        }
        return (int) cudaGetLastError();
    }
    const int n = blocks(rows, 16) + blocks(rows2, 16);
    // a matrix of 768 columns is done before a queue builds up
    const size_t sh = k > 768 ? alone() : 0;
    if (t <= 4) mul8_k<12, 1, true><<<n, 384, sh, AT(s)>>>(a, b, (const uint4*) p, e, k, t);
    else if (t <= 8) mul8_k<12, 1, false><<<n, 384, sh, AT(s)>>>(a, b, (const uint4*) p, e, k, t);
    else mul8_k<8, 2, false><<<n, 256, 0, AT(s)>>>(a, b, (const uint4*) p, e, k, t);
    return (int) cudaGetLastError();
}
// nemo_mul8 of a matrix with 3072 rows, not rounded, and nemo_xwrite of its results in one launch; own: as tx, in this card's memory. t <= 8, also because its first t blocks wait (split.cuh)
int nemo_mulx(const uint32_t* w, const uint8_t* sc, uint32_t base, uint32_t* p, int k, int t, float* h, float* own, float* tx, const float* rx, int* late, int mark, const float* u, const float* keep, const float* wr,
              const void* next, int n, float eps, const int* gate, const int* step, int call, void* s) {
    if (k % 256 || t < 1 || t > 8 || n < 0 || n > 2) return (int) cudaErrorInvalidValue;
    const int rows = 3072;
    const By8 a = {(const uint4*) w, (const uint16_t*) sc, nullptr, rows, base, 0};
    const Close c = {h, (int4*) own, (int4*) tx, (const int4*) rx, late, u, keep, wr, n > 0 ? ((const Next*) next)[0] : Next{}, n > 1 ? ((const Next*) next)[1] : Next{}, Gate{gate, step, call}, mark, eps};
    const float4* e = (const float4*) in8_sums(p, k, t);
#define MX(N) t <= 4 ? mulx_k<N, true><<<t + rows / 16, 384, 0, AT(s)>>>(a, (const uint4*) p, e, k, t, c) : mulx_k<N, false><<<t + rows / 16, 384, 0, AT(s)>>>(a, (const uint4*) p, e, k, t, c)
    n == 0 ? MX(0) : n == 1 ? MX(1) : MX(2);
#undef MX
    return (int) cudaGetLastError();
}
// The output layer's product in two passes, up to eight rows of 3072 at a time; `lo` words behind w: the lower plane. y: the largest value of each row and all that came near it are exact.
// at [n][3]: row `from` of the output layer copied over row `to`, which is token names[to]
int nemo_head_copy(uint32_t* w, size_t lo, uint8_t* sc, int* names, const int* at, int n, void* s) {
    if (n > 0) head_copy_k<<<n, 256, 0, AT(s)>>>((uint8_t*) w, (uint8_t*) (w + lo), sc, names, at);
    return (int) cudaGetLastError();
}
int nemo_head(const uint32_t* w, size_t lo, const uint8_t* sc, const float* x, float* y, float* wide, int* most, int rows, int t, uint32_t base, int top, const float* within, uint32_t* tmp, void* s) {
    // top: 0 = every logit exact, 1 = the largest, k = the k largest, or those of them that are at most *within (in VRAM; may be null) below the largest. most: 8 values, for k > 1 BARS a row behind them. tmp, for t > 4: packed inputs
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
        if (low) kth_k<<<n, 256, 0, AT(s)>>>(low, blocks(rows, 32), top, most, within);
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
// sc: scales of an 8-bit matrix that is read as it is, fix: `nemo_fixed_words` of scratch; null: w is f16 from `nemo_unpack`
int nemo_mm(uint32_t* fix, const uint32_t* w, const uint8_t* sc, uint32_t base, const uint32_t* xh, const int* ex, float* y, int ldy, int rows, int k, int t, int wex, int round, void* s) {
    if (sc && nemo_narrow(-1) & 1) {
        bytes_k<<<blocks(t, 8), 256, 0, AT(s)>>>((const uint4*) xh, k / 32, (uint2*) fix, k, t);
        mm4_k<<<dim3(blocks(t, 64), blocks(rows, 128)), 128, 0, AT(s)>>>(Mat8{(const uint4*) w, (const uint16_t*) sc, base}, (const uint2*) fix, ex, y, ldy, rows, k, t, round);
    } else if (sc) {
        fixed_k<<<blocks(t, 8), 256, 0, AT(s)>>>((const uint4*) xh, k / 32, (uint4*) fix, k, t);
        mm8_k<<<dim3(blocks(t, 64), blocks(rows, 128)), 128, 0, AT(s)>>>(Mat8{(const uint4*) w, (const uint16_t*) sc, base}, (const uint4*) fix, ex, y, ldy, rows, k, t, round);
    } else if (soft()) mm_soft_k<<<dim3(blocks(t, 64), blocks(rows, 128)), 128, 0, AT(s)>>>((const uint4*) w, (const uint4*) xh, ex, y, ldy, rows, k, t, wex, round);
    else mm_k<4, 1><<<dim3(blocks(t, 64), blocks(rows, 128)), 128, 0, AT(s)>>>((const uint4*) w, (const uint4*) xh, ex, y, ldy, rows, k, t, wex, round);
    return (int) cudaGetLastError();
}
// lat [t][768] to f16: h [t][384] words, ex [t]; one [t]: the 127th part of a row's largest, in h's units
int nemo_lat(const float* x, uint32_t* h, int* ex, float* one, int t, void* s) {
    lat_k<<<t, 256, 0, AT(s)>>>(x, h, ex, one);
    return (int) cudaGetLastError();
}
// items [n], each with up to 32 uses, then the same uses in items [n64] of up to 64 (0: there are none); a: (uses of these items) x ff / 2 words, uses[base] is its first row; out [t * 10][768]
int nemo_chunk_experts(const uint8_t* pool, const void* items, const int* uses, int base, const uint32_t* lat, const int* ex, const float* one, uint32_t* a, float* out, int ff, int n, int n64, int* late, void* s) {
    if (ff != 2048) return (int) cudaErrorInvalidValue;
    const Item* it = (const Item*) items;
    if (soft()) {
        if (n64 && nemo_trial() != 1) {   // by lists of what is not zero (UR5K-61)
            if (nemo_narrow(-1) & 2) inner4b_k<true, 256, 4><<<dim3(ff / 256, n64), 256, 0, AT(s)>>>(pool, it + n, uses, base, lat, ex, one, a);
            else inner4_k<true, 256, 4><<<dim3(ff / 256, n64), 256, 0, AT(s)>>>(pool, it + n, uses, base, lat, ex, a);
            few4_k<<<dim3(LAT / 256, n64), 256, 0, AT(s)>>>(pool, it + n, uses, base, a, out, ff, late);
            far_few4_k<<<n, 256, 0, AT(s)>>>(pool, it, uses, base, a, out, ff, late);
            return (int) cudaGetLastError();
        }
        inner4_k<false, 512, 2><<<dim3(ff / 512, n), 256, 0, AT(s)>>>(pool, it, uses, base, lat, ex, a);
        outer4_k<<<dim3(NT / US4, n), 192, 0, AT(s)>>>(pool, it, uses, base, a, out, ff, late);
        far4_k<<<n, 256, 0, AT(s)>>>(pool, it, uses, base, a, out, ff, late);
        return (int) cudaGetLastError();
    }
    inner_k<<<dim3(ff / 256, n), 256, 0, AT(s)>>>(pool, it, uses, base, lat, ex, a);
    if (n64) outer_k<<<dim3(LAT / 256, n64), 256, 0, AT(s)>>>(pool, it + n, uses, base, a, out, ff, late);
    else outer32_k<<<dim3(LAT / 128, n), 128, 0, AT(s)>>>(pool, it, uses, base, a, out, ff, late);
    return (int) cudaGetLastError();
}
// only a, for uses whose W2 the host multiplies
int nemo_chunk_inner(const uint8_t* pool, const void* items, const int* uses, int base, const uint32_t* lat, const int* ex, uint32_t* a, int n, void* s) {
    if (soft()) inner4_k<false, 512, 2><<<dim3(4, n), 256, 0, AT(s)>>>(pool, (const Item*) items, uses, base, lat, ex, a);
    else inner_k<<<dim3(8, n), 256, 0, AT(s)>>>(pool, (const Item*) items, uses, base, lat, ex, a);
    return (int) cudaGetLastError();
}
int nemo_place(float* out, const int* uses, const float* v, int n, void* s) {
    place_k<<<n, 256, 0, AT(s)>>>(out, uses, v);
    return (int) cudaGetLastError();
}
int nemo_move(uint8_t* pool, const int* pairs, int n, int ff, void* s) {
    move_k<<<dim3(MOVERS, n), 256, 0, AT(s)>>>((uint4*) pool, (const int2*) pairs, (int) (half_bytes(ff) / 16));
    return (int) cudaGetLastError();
}
int nemo_mix(const float* out, const float* w, uint32_t* h, int* ex, int t, void* s) {
    mix_k<<<t, 256, 0, AT(s)>>>(out, w, h, ex);
    return (int) cudaGetLastError();
}
// halves of a matrix [rows][k]: w0 by rows x0, and by w1's x1 (null: only one); wex: their scales; sx: steps of 32 columns between panels of x, sy of y; ex null: f16 times 64
int nemo_mul16(uint32_t* fix0, uint32_t* fix1, const uint8_t* sc0, uint32_t base0, const uint8_t* sc1, uint32_t base1, const uint32_t* w0, const uint32_t* x0, const int* ex0, int sx0, int wex0, const uint32_t* w1, const uint32_t* x1, const int* ex1, int sx1, int wex1, uint32_t* y, int sy, int rows, int k, int t,
               int square, void* s) {
    if (rows % 32 || k % 32) return (int) cudaErrorInvalidValue;
    const Half a = {(const uint4*) w0, (const uint4*) x0, ex0, sx0, wex0}, b = {(const uint4*) w1, (const uint4*) x1, ex1, sx1, wex1};
    if (sc0 && nemo_narrow(-1) & 1) {
        const Half4 u = {{a.w, (const uint16_t*) sc0, base0}, (const uint2*) fix0, ex0}, v = {{b.w, (const uint16_t*) sc1, base1}, b.x ? (const uint2*) fix1 : nullptr, ex1};
        bytes_k<<<blocks(t, 8), 256, 0, AT(s)>>>(a.x, sx0, (uint2*) fix0, k, t);
        if (b.x) bytes_k<<<blocks(t, 8), 256, 0, AT(s)>>>(b.x, sx1, (uint2*) fix1, k, t);
        mul16_4_k<<<dim3(blocks(t, 64), blocks(rows, 128)), 128, 0, AT(s)>>>(u, v, (uint4*) y, sy, rows, k, t, square);
        return (int) cudaGetLastError();
    }
    if (sc0) {
        const Half8 u = {{a.w, (const uint16_t*) sc0, base0}, (const uint4*) fix0, ex0}, v = {{b.w, (const uint16_t*) sc1, base1}, b.x ? (const uint4*) fix1 : nullptr, ex1};
        fixed_k<<<blocks(t, 8), 256, 0, AT(s)>>>(a.x, sx0, (uint4*) fix0, k, t);
        if (b.x) fixed_k<<<blocks(t, 8), 256, 0, AT(s)>>>(b.x, sx1, (uint4*) fix1, k, t);
        mul16_8_k<<<dim3(blocks(t, 64), blocks(rows, 128)), 128, 0, AT(s)>>>(u, v, (uint4*) y, sy, rows, k, t, square);
        return (int) cudaGetLastError();
    }
    if (soft()) mul16_soft_k<<<dim3(blocks(t, 64), blocks(rows, 128)), 128, 0, AT(s)>>>(a, b, (uint4*) y, sy, rows, k, t, square);
    else mul16_k<4><<<dim3(blocks(t, 64), blocks(rows, 128)), 128, 0, AT(s)>>>(a, b, (uint4*) y, sy, rows, k, t, square);
    return (int) cudaGetLastError();
}
// a, b: what is written (null: nothing); look 0 and 1: weights, norm, rows, exponents (null weights: none)
int nemo_turn(float* h, const uint32_t* a, const uint32_t* b, const float* keep, const float* wr, const float* w0, const float* n0, uint32_t* o0, int* e0, const float* w1, const float* n1, uint32_t* o1, int* e1, int t,
              float eps, void* s) {
    const int g = blocks(t, 8) * 8;
    const Look x = {w0, n0, o0, e0}, y = {w1, n1, o1, e1};
#define TURN(D, N) if (D == (a ? b ? 2 : 1 : 0) && N == (w0 ? w1 ? 2 : 1 : 0)) turn_k<D, N><<<g, 256, 0, AT(s)>>>(h, a, b, keep, wr, x, y, t, eps);
    TURN(0, 1) TURN(0, 2) TURN(1, 0) TURN(1, 1) TURN(1, 2) TURN(2, 0) TURN(2, 1) TURN(2, 2)
#undef TURN
    return (int) cudaGetLastError();
}
// x: f32 [t][3072], or BF16 values in the order of `xat`
int nemo_rms16(const float* x, int packed, const float* norm, uint32_t* o, int* ex, int t, float eps, void* s) {
    const Look to = {nullptr, norm, o, ex};
    if (packed) rms16_k<true><<<blocks(t, 8) * 8, 256, 0, AT(s)>>>(x, to, t, eps);
    else rms16_k<false><<<blocks(t, 8) * 8, 256, 0, AT(s)>>>(x, to, t, eps);
    return (int) cudaGetLastError();
}
int nemo_ln_rows(const uint32_t* x, const int* ex, const float* w, const float* b, uint32_t* o, int* oex, int t, float eps, void* s) {
    ln_rows_k<<<blocks(t, 8) * 8, 256, 0, AT(s)>>>(x, ex, w, b, o, oex, t, eps);
    return (int) cudaGetLastError();
}
int nemo_both(const uint32_t* a, const int* ax, const uint32_t* b, const int* bx, uint32_t* o, int t, void* s) {
    both_k<<<blocks(t, 8) * 8, 256, 0, AT(s)>>>(a, ax, b, bx, o, t);
    return (int) cudaGetLastError();
}
int nemo_sums(const uint32_t* a, const int* ax, const uint32_t* b, const int* bx, const float* norm, uint32_t* xh, int* ex, int t, float eps, void* s) {
    sums_k<<<blocks(t, 8) * 8, 256, 0, AT(s)>>>(a, ax, b, bx, norm, xh, ex, t, eps);
    return (int) cudaGetLastError();
}
int nemo_hand(const uint32_t* lat, const int* ex, const int* uses, float* host, int n, void* s) {
    hand_k<<<min(8, n), 256, 0, AT(s)>>>(lat, ex, uses, host, n);
    return (int) cudaGetLastError();
}
// As nemo_select, on the tensor cores: the k best of all keys up to each of t <= 32 rows' own. `score` [t][bound rounded up to 4], `tmp` (t rounded up to a power of two) x 264 words.
// The caller vouches for keys below 2^(16 - KS) = 32.
int nemo_amerge(const float* part, float* o, uint32_t* p, int parts, int nh, int first, int t, void* s);
// `nemo_attn` on the tensor cores: |keys| < 65504 / 2^ke, |values| < 65504 / 2^ve; `part` [t][nh][parts][258], parts >= the keys of a row / 128
int nemo_attn_tc(const float* q, const uint16_t* keys, const uint16_t* vals, const int* sel, float* part, int parts, float* o, uint32_t* p, int nh, const int* pos, int bound, int first, int t, int k, int ke, int ve,
                 void* s) {
    const int n = sel ? k : bound, np = blocks(n, AK);
    if (np > parts || nh > AH || t < 1 || ke < -30 || ke > 60 || ve < -30 || ve > 60) return (int) cudaErrorInvalidValue;
    auto both = [](int e) { return (uint32_t) (127 - 15 - e) << 7 | (uint32_t) (127 - 15 - e) << 23; };
    const float ks = ldexpf(0.0625f, -ke), vs = ldexpf(1.f / 16384.f, -ve);
    if (nh <= 8) attn_tc_k<1><<<dim3(t, np), 256, 0, AT(s)>>>(q, keys, vals, sel, part, nh, pos, k, np, both(ke), both(ve), ks, vs);
    else attn_tc_k<2><<<dim3(t, np), 256, 0, AT(s)>>>(q, keys, vals, sel, part, nh, pos, k, np, both(ke), both(ve), ks, vs);
    return nemo_amerge(part, o, p, np, nh, first, t, s);
}
// `more`: nullptr, or [t] times (2 LIST + 3) words: the choice from lists.
int nemo_select_tc(const float* q, const float* w, const uint16_t* keys, float* score, int* sel, const int* pos, int bound, int t, int k, uint32_t* tmp, uint32_t* more, void* s) {
    if (bound < k || t < 1 || t > 32) return (int) cudaErrorInvalidValue;
    constexpr int P = 2;
    const int stride = (bound + 3) & ~3, m = t <= 2 ? 1 : t <= 4 ? 2 : t <= 8 ? 4 : t <= 16 ? 8 : 16, n = blocks(bound, 128 * P);
    int* ex = (int*) tmp + m * 512;
    const bool lists = more && bound >= 3 * SAMPLE;
    const Listed li = {score, (float2*) (more + (size_t) t * 2 * LIST), (uint2*) more, (int*) (more + (size_t) t * (2 * LIST + 2))};
#define S(M) case M: \
        if (lists) { \
            iscore_tc_k<M, 1, 2><<<blocks(SAMPLE, 128), 256, 0, AT(s)>>>(q, tmp, ex, w, keys, score, stride, pos, t, li); \
            bound_k<<<t, 512, 0, AT(s)>>>(li.samp, li.lim, li.cnt, pos, k); \
            iscore_tc_k<M, P, 1><<<n, 256, 0, AT(s)>>>(nullptr, tmp, ex, w, keys, score, stride, pos, t, li); \
        } else iscore_tc_k<M, P, 0><<<n, 256, 0, AT(s)>>>(q, tmp, ex, w, keys, score, stride, pos, t, li); \
        break
    switch (m) { S(1); S(2); S(4); S(8); S(16); }
#undef S
    if (lists) select3_k<true><<<t, 1024, 0, AT(s)>>>(score, stride, sel, pos, k, li);
    else select3_k<false><<<t, 1024, 0, AT(s)>>>(score, stride, sel, pos, k, li);
    return (int) cudaGetLastError();
}
}
