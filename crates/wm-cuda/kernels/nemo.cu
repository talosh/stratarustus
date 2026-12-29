// NemoChonk (docs/NEMOCHONK.md): the blocks of its forward pass for T = 1..8 rows (one token, or a verify window). Checked against wm-ref/src/nemo.rs.
//
// Activations are f32 buffers whose values are rounded to BF16 where the model stores BF16 (`bf`), so the matvecs can stage them as 16-bit values without a change.
// Row layouts: activations [T][n]; the three residual streams [T][3][3072]. Heads are the card's own (nh of 24, or of 16): Householder index outermost, [3][nh][dim].
// Sums that cross blocks go through partial buffers in a fixed order, never through atomics: the same input gives the same bits.
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>
#include "cc.cuh"
#include "split.cuh"
#include "xwrite.cuh"
#include "in8.cuh"
#include "ex2.cuh"

// Kernels that make a product's inputs write them plain (y), packed for 8-bit matrices (p, in8.cuh; `t` rows in all), or both; a null pointer: not wanted.
namespace {
constexpr int H = 3072, S = 3, DK = 128, DV = 64, HH = 3, LAT = 768, NE = 512, TOP = 10, AD = 256, ID = 128, IH = 4, PART = AD + 2;
#define AT(s) (cudaStream_t) (s)

__device__ __forceinline__ float bf(float x) {
    const uint32_t b = __float_as_uint(x);
    return __uint_as_float((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
}
__device__ __forceinline__ uint32_t hi16(float x) { return __float_as_uint(x) >> 16; }
__device__ __forceinline__ float lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float up(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float relu2(float x, bool inner) {
    if (x <= 0.f) return 0.f;
    float c = 16.f * tanhf(x * 0.0625f);
    if (inner) c = bf(c);
    return bf(c * c);
}
// sum over a block of up to 8 warps, known to every thread
__device__ __forceinline__ float bsum(float v, float* sh) {
    v = wsum(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < (int) blockDim.x / 32; ++i) s += sh[i];
    __syncthreads();
    return s;
}

// x = bf(sum_r streams[r] w[r]); y = bf(x / rms(x) * norm)
__global__ void __launch_bounds__(256) read_k(const float* __restrict__ h, const float* __restrict__ w, const float* __restrict__ norm, float* __restrict__ y, uint32_t* p, int t, float eps) {
    __shared__ float sh[8];
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    const float4* a = (const float4*) (h + (size_t) blockIdx.x * S * H);
    float4 x[3];
    float q = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 256 * j;
        const float4 p = a[i], r = a[i + H / 4], t = a[i + H / 2];
        x[j].x = bf(fmaf(p.x, w0, fmaf(r.x, w1, t.x * w2)));
        x[j].y = bf(fmaf(p.y, w0, fmaf(r.y, w1, t.y * w2)));
        x[j].z = bf(fmaf(p.z, w0, fmaf(r.z, w1, t.z * w2)));
        x[j].w = bf(fmaf(p.w, w0, fmaf(r.w, w1, t.w * w2)));
        q += x[j].x * x[j].x + x[j].y * x[j].y + x[j].z * x[j].z + x[j].w * x[j].w;
    }
    const float inv = rsqrtf(bsum(q, sh) / H + eps);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + 256 * j;
        const float4 n = ((const float4*) norm)[i];
        const float v[4] = {bf(x[j].x * inv * n.x), bf(x[j].y * inv * n.y), bf(x[j].z * inv * n.z), bf(x[j].w * inv * n.w)};
        if (y) ((float4*) (y + (size_t) blockIdx.x * H))[i] = make_float4(v[0], v[1], v[2], v[3]);
        if (p) in8_put<4>(p, in8_sums(p, H, t), H, blockIdx.x, i / 8, v);
    }
}
// streams[r] = streams[r] keep[r] + write[r] (u + v); v may be null
__global__ void __launch_bounds__(256) write_k(float* __restrict__ h, const float* __restrict__ u, const float* __restrict__ v, const float* __restrict__ keep, const float* __restrict__ wr, int t, int round) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= t * H) return;
    const float a = v ? u[i] + v[i] : u[i], d = round ? bf(a) : a;
    float* p = h + (size_t) (i / H) * S * H + i % H;
#pragma unroll
    for (int r = 0; r < S; ++r) p[r * H] = fmaf(p[r * H], keep ? keep[r] : 1.f, wr[r] * d);
}
// y = x + z for the exchange of the two cards' halves (the same order on both cards), optionally rounded
__global__ void __launch_bounds__(256) sum_k(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int n, int round) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = round ? bf(a[i] + b[i]) : a[i] + b[i];
}
// root-mean-square norm of rows of n <= 768 * 4 values
__global__ void __launch_bounds__(256) rms_k(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, uint32_t* p, int n, int t, float eps) {
    __shared__ float sh[8];
    x += (size_t) blockIdx.x * n;
    float q = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) q += x[i] * x[i];
    const float inv = rsqrtf(bsum(q, sh) / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) {
        const float v = bf(x[i] * inv * w[i]);
        if (y) y[(size_t) blockIdx.x * n + i] = v;
        if (p) in8_put<1>(p, in8_sums(p, n, t), n, blockIdx.x, i / 32, &v);
    }
}
// row *at of x alone, to y
__global__ void __launch_bounds__(256) rms_row_k(const float* __restrict__ x, const int* __restrict__ at, const float* __restrict__ w, float* __restrict__ y, int n, float eps) {
    __shared__ float sh[8];
    x += (size_t) *at * n;
    float q = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) q += x[i] * x[i];
    const float inv = rsqrtf(bsum(q, sh) / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) y[i] = bf(x[i] * inv * w[i]);
}
__global__ void __launch_bounds__(256) layer_norm_k(const float* __restrict__ x, int ldx, const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ y, uint32_t* p, int n, int t, float eps) {
    __shared__ float sh[8];
    x += (size_t) blockIdx.x * ldx;
    float m = 0.f, v = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) m += x[i];
    m = bsum(m, sh) / n;
    for (int i = threadIdx.x; i < n; i += 256) v += (x[i] - m) * (x[i] - m);
    const float inv = rsqrtf(bsum(v, sh) / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) {
        const float v = bf((x[i] - m) * inv * w[i] + b[i]);
        if (y) y[(size_t) blockIdx.x * n + i] = v;
        if (p) in8_put<1>(p, in8_sums(p, n, t), n, blockIdx.x, i / 32, &v);
    }
}
__global__ void __launch_bounds__(256) relu2_k(float* x, uint32_t* p, int n, int k, int t) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (!p) {
        if (i < n) x[i] = relu2(x[i], false);
        return;
    }
    const float v = relu2(x[i], false);
    in8_put<1>(p, in8_sums(p, k, t), k, i / k, i % k / 32, &v);
}

// Matrices take 12 bits a weight: BF16 with the exponent as 4 bits above a base per group of 32 (15 = the group's largest; what is more than 15 below it becomes the
// smallest value there is: `pack` in src/nemo.rs, relative error of a matrix ~1e-8). A group is 12 words and belongs to one lane; word i holds field 2i as BF16 has it
// (sign 31, code 26..23, mantissa 22..16) and field 2i + 1 shifted right by 16; what is left, bits 30..27 and 14..11, holds the last eight fields in nibbles. The sum over
// a group is taken with exponents 112 + code and scaled by the group's base. A group's 32 weights are 8 runs of 4 columns, spread so that the lanes of a warp read
// neighbouring values of x at a time: 32 lanes that read the same bank of the shared memory would wait for each other.
__device__ __forceinline__ float w12(uint32_t w, uint32_t one) { return __uint_as_float((w & 0x87ff0000u) | one); }
__device__ __forceinline__ float w12(uint32_t a, uint32_t b, uint32_t c, uint32_t one) {   // code; sign and mantissa 6..4; mantissa 3..0
    return __uint_as_float(((a >> 4) & 0x07800000u) | ((c >> 11) & 0x000f0000u) | ((b & 0x40000000u) << 1) | ((b >> 7) & 0x00700000u) | one);
}
// y[t] = W x[t], W [rows][k], k a multiple of 32, x rounded values staged as BF16. One warp per row, 16 rows per block.
constexpr int MW = 16;
template <int T, int K>
__global__ void __launch_bounds__(MW * 32) mv_k(const uint4* __restrict__ w, const uint8_t* __restrict__ sc, const float* __restrict__ x, float* __restrict__ y, int rows, int k, int round) {
    __shared__ __align__(16) uint16_t xs[K * T];
    for (int i = threadIdx.x; i < k * T; i += MW * 32) xs[i] = (uint16_t) hi16(x[i]);
    __syncthreads();
    const int r = blockIdx.x * MW + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    const uint4* p = w + (size_t) r * (k / 32) * 3;
    const uint8_t* b = sc + (size_t) r * (k / 32);
    float a[T] = {};
    uint32_t one = 112u << 23;
    __asm__ volatile("" : "+r"(one));   // kept in a register: one instruction a field
    for (int g = lane; g < k / 32; g += 32) {
        const uint4 v0 = p[3 * g], v1 = p[3 * g + 1], v2 = p[3 * g + 2];
        const uint32_t q[12] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w};
        const float d = __uint_as_float((uint32_t) b[g] << 23);
        const int g0 = g - lane, n = min(32, k / 32 - g0);
        float f[T] = {};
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
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const uint2 u = *(const uint2*) &xs[t * k + 32 * g0 + 4 * (j * n + lane)];
                f[t] = fmaf(c[0], lo(u.x), fmaf(c[1], up(u.x), fmaf(c[2], lo(u.y), fmaf(c[3], up(u.y), f[t]))));
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) a[t] = fmaf(f[t], d, a[t]);
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = wsum(a[t]);
        if (lane == 0) y[(size_t) t * rows + r] = round ? bf(s) : s;
    }
}

// The 4-tap convolution in front of a chunk's recurrence and its SiLU, in place; u [T][ld]. bank [rows][3][c]: the three past inputs, oldest first. The chunk starts from what row
// step[2] of the last window left and leaves its last row's as row 0: a thread has read its own channel by then.
__global__ void __launch_bounds__(256) conv_k(float* __restrict__ u, int ld, const float* __restrict__ w, float* __restrict__ bank, const int* __restrict__ step, int c, int t) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= c) return;
    const float4 k = ((const float4*) w)[i];
    const float* st = bank + (size_t) step[2] * 3 * c;
    float a = st[i], b = st[c + i], d = st[2 * c + i];
    for (int r = 0; r < t; ++r) {
        const float x = u[(size_t) r * ld + i];
        const float y = fmaf(a, k.x, fmaf(b, k.y, fmaf(d, k.z, x * k.w)));
        u[(size_t) r * ld + i] = bf(y * sigm(y));
        a = b, b = d, d = x;
    }
    bank[i] = a, bank[c + i] = b, bank[2 * c + i] = d;
}
// Lane k gets the sum of all lanes' v[k]. Bounds known when compiling, or the values end up in memory.
template <int N>
__device__ __forceinline__ void halve(float (&v)[32], int lane) {
    const bool up = lane & N;
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = (up ? v[i + N] : v[i]) + __shfl_xor_sync(0xffffffffu, up ? v[i] : v[i + N], N);
}
__device__ __forceinline__ float deal(float (&v)[32], int lane) {
    halve<16>(v, lane), halve<8>(v, lane), halve<4>(v, lane), halve<2>(v, lane), halve<1>(v, lane);
    return v[0];
}
__device__ __forceinline__ float dot4(float4 a, float4 b) { return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w))); }
// The recurrence of a window with what stands around it, in one kernel (NM74): the 4-tap convolution with its SiLU, the recurrence, the output's gate and its norm per head.
// u [T][ld]: q [nh][128], k [3][nh][128], v [3][nh][64], then gate [nh][64], alpha [nh], beta [3][nh], which have pointers of their own. Banks hold what the next window may start
// from, after each row: cbank [rows][3][c] the convolution's three past inputs, oldest first, bank [rows][nh][64][128] the state. This one starts from what row step[2] of the last
// one left; a thread has read its part of that before it writes. A block is a head, a warp 8 of its 64 state rows, a lane 4 of the 128 columns. A token takes one round of sums over
// the columns, as in gdp_prep_k, whose unit vectors are here the plain ones with their lengths in the factors. Its first output row is row `first` of o or p (NM126).
__global__ void __launch_bounds__(256) gdp_k(const float* __restrict__ u, int ld, const float* __restrict__ taps, float* __restrict__ cbank, const float* __restrict__ al, const float* __restrict__ be,
                                             const float* __restrict__ aw, const float* __restrict__ dt, float* __restrict__ bank, const int* __restrict__ step, const float* __restrict__ gate,
                                             const float* __restrict__ norm, float* __restrict__ o, uint32_t* p, int nh, int first, int t, float eps) {
    constexpr int G = 4, VEC = 4 * DK;   // tokens at a time; a head's channels of q and k
    __shared__ float4 X[G][4][DK / 4], C[8][8];
    __shared__ float V[G][HH][DV], F[G][16], O[G][DV], Q[G][2];
    const int h = blockIdx.x, i0 = threadIdx.x, lane = i0 & 31, wid = i0 >> 5, from = step[2], c = nh * (VEC + HH * DV);
    const size_t size = (size_t) nh * DV * DK, at0 = (size_t) h * DV * DK + wid * 8 * DK + lane * 4;
    float4 m[8], w[3];
    float st[3][3];
    int at[3];
#pragma unroll
    for (int r = 0; r < 8; ++r) m[r] = *(const float4*) (bank + from * size + at0 + r * DK);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int ch = min(i0 + 256 * j, VEC + HH * DV - 1);
        at[j] = ch < VEC ? (ch / DK * nh + h) * DK + ch % DK : VEC * nh + ((ch - VEC) / DV * nh + h) * DV + ch % DV;
        w[j] = ((const float4*) taps)[at[j]];
#pragma unroll
        for (int k = 0; k < 3; ++k) st[j][k] = cbank[((size_t) from * 3 + k) * c + at[j]];
    }
    // the output: a warp has half a head's channels of one of the tokens
    const int mine = wid & 3, half = wid >> 2, oc = h * DV + half * 32 + lane;
    const float on = norm[oc];
    for (int i = 0; i < t; i += G) {
        const int n = min(G, t - i);
        float x[G][3], z = 0.f, q = 0.f;
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int j = 0; j < 3; ++j) x[g][j] = g < n ? u[(size_t) (i + g) * ld + at[j]] : 0.f;
        if (mine < n) z = gate[(size_t) (i + mine) * ld + oc];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g >= n) break;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                if (j == 2 && i0 >= HH * DV) break;
                const float y = fmaf(st[j][0], w[j].x, fmaf(st[j][1], w[j].y, fmaf(st[j][2], w[j].z, x[g][j] * w[j].w))), v = bf(y * sigm(y));
                const int ch = i0 + 256 * j;
                if (j < 2) ((float*) X[g][(ch / DK + 3) & 3])[ch % DK] = v;
                else V[g][i0 / DV][i0 % DV] = v;
                st[j][0] = st[j][1], st[j][1] = st[j][2], st[j][2] = x[g][j];
#pragma unroll
                for (int k = 0; k < 3; ++k) cbank[((size_t) (i + g) * 3 + k) * c + at[j]] = st[j][k];
            }
        }
        __syncthreads();
        if (mine < n) {
            const float4 a = X[mine][0][lane], b = X[mine][1][lane], d = X[mine][2][lane], e = X[mine][3][lane];
            const float s[5] = {half ? dot4(a, d) : dot4(a, a), half ? dot4(b, d) : dot4(b, b), half ? dot4(a, e) : dot4(d, d), half ? dot4(b, e) : dot4(e, e), half ? dot4(d, e) : dot4(a, b)};
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                const float v = wsum(s[j]);
                if (lane == 0) F[mine][half * 5 + j] = v;
            }
            if (half == 0 && lane < 4) {
                const size_t row = (size_t) (i + mine) * ld;
                const float v = lane ? be[row + (lane - 1) * nh + h] : al[row + h] + dt[h];
                F[mine][10 + lane] = lane ? sigm(v) : expf(aw[h] * (v > 0.f ? v + log1pf(__expf(-v)) : log1pf(__expf(v))));
            }
        }
        __syncthreads();
        for (int g = 0; g < n; ++g) {
            const float* f = F[g];
            const float n0 = rsqrtf(f[0] + 1e-6f), n1 = rsqrtf(f[1] + 1e-6f), n2 = rsqrtf(f[2] + 1e-6f), n3 = rsqrtf(f[3] + 1e-6f), keep = f[10];
            const float4 x0 = X[g][0][lane], x1 = X[g][1][lane], x2 = X[g][2][lane], x3 = X[g][3][lane];
            float s[32];
#pragma unroll
            for (int r = 0; r < 8; ++r) s[4 * r] = dot4(m[r], x0), s[4 * r + 1] = dot4(m[r], x1), s[4 * r + 2] = dot4(m[r], x2), s[4 * r + 3] = dot4(m[r], x3);
            // a row's four sums, then all four lanes know them
            const bool u2 = lane & 2, u1 = lane & 1;
            const float v = deal(s, lane) * keep * (u2 ? u1 ? n3 : n2 : u1 ? n1 : n0);
            const float v1 = __shfl_xor_sync(0xffffffffu, v, 1), lo = u1 ? v1 : v, hi = u1 ? v : v1;
            const float lo2 = __shfl_xor_sync(0xffffffffu, lo, 2), hi2 = __shfl_xor_sync(0xffffffffu, hi, 2);
            const float e0 = u2 ? lo2 : lo, e1 = u2 ? hi2 : hi, e2 = u2 ? lo : lo2, e3 = u2 ? hi : hi2;
            const int r0 = lane >> 2, row = wid * 8 + r0;
            const float c0 = (V[g][0][row] - e0) * f[11];
            const float c1 = (V[g][1][row] - fmaf(c0, f[4] * n0 * n1, e1)) * f[12];
            const float c2 = (V[g][2][row] - fmaf(c0, f[5] * n0 * n2, fmaf(c1, f[6] * n1 * n2, e2))) * f[13];
            if ((lane & 3) == 0) {
                O[g][row] = bf(fmaf(c0, f[7] * n0 * n3, fmaf(c1, f[8] * n1 * n3, fmaf(c2, f[9] * n2 * n3, e3))) * 0.08838834764831845f);
                C[wid][r0] = make_float4(c0 * n0, c1 * n1, c2 * n2, 0.f);
            }
            __syncwarp();
            float* to = bank + (i + g) * size + at0;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float4 k = C[wid][r], a = m[r];
                m[r] = make_float4(fmaf(k.x, x0.x, fmaf(k.y, x1.x, fmaf(k.z, x2.x, a.x * keep))), fmaf(k.x, x0.y, fmaf(k.y, x1.y, fmaf(k.z, x2.y, a.y * keep))),
                                   fmaf(k.x, x0.z, fmaf(k.y, x1.z, fmaf(k.z, x2.z, a.z * keep))), fmaf(k.x, x0.w, fmaf(k.y, x1.w, fmaf(k.z, x2.w, a.w * keep))));
                *(float4*) (to + r * DK) = m[r];
            }
        }
        __syncthreads();
        if (mine < n) {
            q = O[mine][half * 32 + lane] * (z * sigm(z));
            const float v = wsum(q * q);
            if (lane == 0) Q[mine][half] = v;
        }
        __syncthreads();
        if (mine < n) {
            const float v = bf(q * rsqrtf((Q[mine][0] + Q[mine][1]) / DV + eps) * on);
            if (p) in8_put<1>(p, in8_sums(p, nh * DV, first + t), nh * DV, first + i + mine, oc / 32, &v);
            else o[(size_t) (first + i + mine) * nh * DV + oc] = v;
        }
        __syncthreads();
    }
}
// The same for much data on a stream beside the computing. One block whose threads fill an SM, so that no block of another kernel can land there: it would wait behind these loads,
// and its kernel for it (NM86: a product took 9 times as long). Half of the threads load, which is enough for all of PCIe 2. n: 16-byte words.
__global__ void __launch_bounds__(1024) fetch_k(uint4* __restrict__ dst, const uint4* __restrict__ host, int n) {
    constexpr int T = 512;
    const int l = threadIdx.x;
    for (int i = l; l < T && i < n; i += 2 * T) {
        uint4 a, b;
        a = host[i];
        if (i + T < n) b = host[i + T];
        dst[i] = a;
        if (i + T < n) dst[i + T] = b;
    }
    __syncthreads();
}
__global__ void pull_k(int* __restrict__ dst, const int* __restrict__ host, int n) {
    for (int i = blockIdx.x * 1024 + threadIdx.x, e = min(n, (int) (blockIdx.x + 1) * 1024); i < e; i += 256) dst[i] = host[i];
}
// ---- the recurrence over a chunk. With unit keys x0, x1, x2 and unit query x3, a token does M = keep M, then M += (v_j - M x_j) b_j x_j' three times, then answers M x3.
// All of it follows from D = M (x0 x1 x2 x3) before the token and the products x_i . x_j, so a token needs one round of sums over the columns instead of four.
constexpr int AUX = 12;   // keep, b0 b1 b2, x0.x1, x0.x2, x1.x2, x0.x3, x1.x3, x2.x3, two unused
__global__ void __launch_bounds__(128) gdp_prep_k(float* __restrict__ u, int ld, const float* __restrict__ al, const float* __restrict__ be, const float* __restrict__ aw, const float* __restrict__ dt,
                                                  float* __restrict__ aux, int nh) {
    __shared__ float sh[4][10];
    const int h = blockIdx.x, i = blockIdx.y, d = threadIdx.x, lane = d & 31, wid = d >> 5;
    float* q = u + (size_t) i * ld;
    float *p[4] = {q + (nh + h) * DK + d, q + (2 * nh + h) * DK + d, q + (3 * nh + h) * DK + d, q + h * DK + d}, x[4], s[6];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = *p[j];
        const float v = wsum(x[j] * x[j]);
        if (lane == 0) sh[wid][j] = v;
    }
    s[0] = wsum(x[0] * x[1]), s[1] = wsum(x[0] * x[2]), s[2] = wsum(x[1] * x[2]), s[3] = wsum(x[0] * x[3]), s[4] = wsum(x[1] * x[3]), s[5] = wsum(x[2] * x[3]);
    if (lane == 0)
#pragma unroll
        for (int j = 0; j < 6; ++j) sh[wid][4 + j] = s[j];
    __syncthreads();
    float n[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        n[j] = rsqrtf(sh[0][j] + sh[1][j] + sh[2][j] + sh[3][j] + 1e-6f);
        *p[j] = x[j] * n[j];
    }
    if (d) return;
    float* o = aux + ((size_t) i * nh + h) * AUX;
    const float a = al[(size_t) i * ld + h] + dt[h];
    const float sp1 = a > 0.f ? a + log1pf(__expf(-a)) : log1pf(__expf(a));
    o[0] = expf(aw[h] * sp1);
#pragma unroll
    for (int j = 0; j < 3; ++j) o[1 + j] = sigm(be[(size_t) i * ld + j * nh + h]);
    const float nn[6] = {n[0] * n[1], n[0] * n[2], n[1] * n[2], n[0] * n[3], n[1] * n[3], n[2] * n[3]};
#pragma unroll
    for (int j = 0; j < 6; ++j) o[4 + j] = (sh[0][4 + j] + sh[1][4 + j] + sh[2][4 + j] + sh[3][4 + j]) * nn[j];
}
// A warp holds two of a head's 64 rows of M, a thread 8 neighbouring columns of one: a row's four sums need eight shuffles, and nothing leaves the warp.
// Of the bank only row 0 is written: the state after the last row.
__global__ void __launch_bounds__(32) gdp_seq_k(const float* __restrict__ u, int ld, const float* __restrict__ aux, float* __restrict__ bank, const int* __restrict__ step, float* __restrict__ o, int nh, int t) {
    const int h = blockIdx.x, lane = threadIdx.x, r = blockIdx.y * 2 + (lane >> 4), col = (lane & 15) * 8;
    const size_t at0 = (size_t) h * DV * DK + r * DK + col, size = (size_t) nh * DV * DK;
    const float4* sp = (const float4*) (bank + step[2] * size + at0);
    const float4 m0 = sp[0], m1 = sp[1];
    float m[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
    const float* q = u + h * DK + col;
    const float* v = u + 4 * nh * DK + h * DV + r;
    // a token's inputs are loaded two tokens ahead, into registers named by i % 4: no step waits for memory
    float4 X[4][4][2], A[4][3];
    float V[4][3];
    auto load = [&](int k, int i) {
        if (i >= t) return;
        const float* n = q + (size_t) i * ld;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4* c = (const float4*) (n + (j < 3 ? (j + 1) * nh * DK : 0));
            X[k][j][0] = c[0], X[k][j][1] = c[1];
        }
        const float4* a = (const float4*) (aux + ((size_t) i * nh + h) * AUX);
        A[k][0] = a[0], A[k][1] = a[1], A[k][2] = a[2];
        const float* p = v + (size_t) i * ld;
        V[k][0] = p[0], V[k][1] = p[nh * DV], V[k][2] = p[2 * nh * DV];
    };
    auto row = [&](int k, int i) {
        const float4 *a = A[k];
        float s[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 x = X[k][j][0], y = X[k][j][1];
            s[j] = fmaf(m[0], x.x, fmaf(m[1], x.y, fmaf(m[2], x.z, m[3] * x.w))) + fmaf(m[4], y.x, fmaf(m[5], y.y, fmaf(m[6], y.z, m[7] * y.w)));
        }
        // sums over the row's 16 lanes: each lane ends up with one of the four, then they are handed round
        const bool u2 = lane & 2, u1 = lane & 1;
        const float k0 = (u2 ? s[2] : s[0]) + __shfl_xor_sync(0xffffffffu, u2 ? s[0] : s[2], 2), k1 = (u2 ? s[3] : s[1]) + __shfl_xor_sync(0xffffffffu, u2 ? s[1] : s[3], 2);
        float w = (u1 ? k1 : k0) + __shfl_xor_sync(0xffffffffu, u1 ? k0 : k1, 1);
        w += __shfl_xor_sync(0xffffffffu, w, 4);
        w += __shfl_xor_sync(0xffffffffu, w, 8);
        w *= a[0].x;
        const float w1 = __shfl_xor_sync(0xffffffffu, w, 1), lo = u1 ? w1 : w, hi = u1 ? w : w1;
        const float lo2 = __shfl_xor_sync(0xffffffffu, lo, 2), hi2 = __shfl_xor_sync(0xffffffffu, hi, 2);
        const float e0 = u2 ? lo2 : lo, e1 = u2 ? hi2 : hi, e2 = u2 ? lo : lo2, e3 = u2 ? hi : hi2;
        const float c0 = (V[k][0] - e0) * a[0].y;
        const float c1 = (V[k][1] - fmaf(c0, a[1].x, e1)) * a[0].z;
        const float c2 = (V[k][2] - fmaf(c0, a[1].y, fmaf(c1, a[1].z, e2))) * a[0].w;
        if ((lane & 15) == 0) o[(size_t) i * nh * DV + h * DV + r] = bf(fmaf(c0, a[1].w, fmaf(c1, a[2].x, fmaf(c2, a[2].y, e3))) * 0.08838834764831845f);
        const float *x0 = (const float*) X[k][0], *x1 = (const float*) X[k][1], *x2 = (const float*) X[k][2];
#pragma unroll
        for (int c = 0; c < 8; ++c) m[c] = fmaf(c0, x0[c], fmaf(c1, x1[c], fmaf(c2, x2[c], m[c] * a[0].x)));
    };
    load(0, 0), load(1, 1);
    for (int i = 0; i < t; i += 4) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            load((k + 2) & 3, i + k + 2);
            if (i + k < t) row(k, i + k);
        }
    }
    float4* p = (float4*) (bank + at0);
    p[0] = make_float4(m[0], m[1], m[2], m[3]), p[1] = make_float4(m[4], m[5], m[6], m[7]);
}
#include "soft_gdp.cuh"
// o = o silu(gate), normalised per head
__global__ void __launch_bounds__(64) gdp_norm_k(float* __restrict__ o, const float* __restrict__ z, int ld, const float* __restrict__ w, int nh, int t, float eps) {
    __shared__ float sh[8];
    const int i = blockIdx.x * DV + threadIdx.x;
    const float v = z[(size_t) (blockIdx.x / nh) * ld + (blockIdx.x % nh) * DV + threadIdx.x], g = o[i] * (v * sigm(v));
    const float inv = rsqrtf(bsum(g * g, sh) / DV + eps);
    const int c = (blockIdx.x % nh) * DV + threadIdx.x;
    const float r = bf(g * inv * w[c]);
    o[i] = r;
}

// ---- sparse attention. Caches are BF16: keys, values [n][256], indexer keys [n][128]. Row t sees positions 0 .. pos + t; pos is read from the device, so that a captured graph
// serves a run of positions: its launches cover `bound` positions, blocks past the row's own do nothing.
__global__ void __launch_bounds__(256) put_k(const float* __restrict__ x, int ld, uint16_t* __restrict__ c, const int* __restrict__ at, int width, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) c[(size_t) *at * width + i] = (uint16_t) hi16(x[(size_t) (i / width) * ld + i % width]);
}
// What a window's attention needs between its first products and the choice of its keys, in one launch instead of six (NM110). A block a row and kind. 0: the row's own key and value go
// into the caches, its indexer key normalised into that one's: u [T][ld] holds keys [256], values [256], indexer keys [128]. For the choice, 1: the inputs of the indexer's queries,
// x [T][3072] normalised as in layer_norm_k; 2: hw [T][4], its heads' weights iw x, iw [3072][4] as BF16.
struct Enter {
    const float* u; int ld; uint16_t *keys, *vals, *ik; const float *kw, *kb;
    const float *x, *qw, *qb; const uint16_t* iw; float* y; uint32_t* p; float* hw; const int* at; int first;   // the row of y and p that row 0 goes to
};
__global__ void __launch_bounds__(256) enter_k(Enter e, int t, float eps) {
    __shared__ float sh[32];
    constexpr int N = 3072, PER = N / 256;
    const int r = blockIdx.x, i = threadIdx.x, wid = i >> 5;
    if (blockIdx.y == 0) {
        const size_t pos = (size_t) *e.at + r;
        const float* u = e.u + (size_t) r * e.ld;
        const bool in = i < 128;
        const float a = u[i], b = u[256 + i], v = in ? u[512 + i] : 0.f, w = in ? e.kw[i] : 0.f, c = in ? e.kb[i] : 0.f;
        e.keys[pos * 256 + i] = (uint16_t) hi16(a), e.vals[pos * 256 + i] = (uint16_t) hi16(b);
        const float d = in ? v - bsum(v, sh) / 128 : (bsum(v, sh), 0.f), inv = rsqrtf(bsum(d * d, sh) / 128 + eps);
        if (in) e.ik[pos * 128 + i] = (uint16_t) hi16(bf(d * inv * w + c));
        return;
    }
    const float* x = e.x + (size_t) r * N;
    float v[PER];
    if (blockIdx.y == 1) {
        float w[PER], b[PER], m = 0.f, q = 0.f;
#pragma unroll
        for (int j = 0; j < PER; ++j) v[j] = x[i + 256 * j], w[j] = e.qw[i + 256 * j], b[j] = e.qb[i + 256 * j];
#pragma unroll
        for (int j = 0; j < PER; ++j) m += v[j];
        m = bsum(m, sh) / N;
#pragma unroll
        for (int j = 0; j < PER; ++j) q += (v[j] - m) * (v[j] - m);
        const float inv = rsqrtf(bsum(q, sh) / N + eps);
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const float o = bf((v[j] - m) * inv * w[j] + b[j]);
            if (e.y) e.y[(size_t) (e.first + r) * N + i + 256 * j] = o;
            if (e.p) in8_put<1>(e.p, in8_sums(e.p, N, e.first + t), N, e.first + r, 8 * j + wid, &o);
        }
        return;
    }
    uint2 w[PER];
    float s[4] = {};
#pragma unroll
    for (int j = 0; j < PER; ++j) v[j] = x[i + 256 * j], w[j] = ((const uint2*) e.iw)[i + 256 * j];
#pragma unroll
    for (int j = 0; j < PER; ++j) s[0] = fmaf(v[j], lo(w[j].x), s[0]), s[1] = fmaf(v[j], up(w[j].x), s[1]), s[2] = fmaf(v[j], lo(w[j].y), s[2]), s[3] = fmaf(v[j], up(w[j].y), s[3]);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        s[h] = wsum(s[h]);
        if ((i & 31) == 0) sh[wid * 4 + h] = s[h];
    }
    __syncthreads();
    if (i < 4) {
        float q = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) q += sh[j * 4 + i];
        e.hw[r * 4 + i] = bf(q);
    }
}
// score [t][n] = sum_h w[h] / sqrt(512) max(0, q[h] . key)
__global__ void __launch_bounds__(256) iscore_k(const float* __restrict__ q, const float* __restrict__ w, const uint16_t* __restrict__ keys, float* __restrict__ score, int stride, const int* __restrict__ at) {
    const int pos = *at;
    __shared__ __align__(16) float qs[IH * ID];
    const int t = blockIdx.y, p = blockIdx.x * 32 + (threadIdx.x >> 3), l = threadIdx.x & 7;   // 32 keys a block, 8 threads a key
    for (int i = threadIdx.x; i < IH * ID; i += 256) qs[i] = q[(size_t) t * IH * ID + i];
    __syncthreads();
    if (p > pos + t) return;
    float a[IH] = {};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = (l + 8 * j) * 8;
        const uint4 v = *(const uint4*) (keys + (size_t) p * ID + i);
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            const float4 x = *(const float4*) &qs[h * ID + i], y = *(const float4*) &qs[h * ID + i + 4];
            a[h] += lo(v.x) * x.x + up(v.x) * x.y + lo(v.y) * x.z + up(v.y) * x.w + lo(v.z) * y.x + up(v.z) * y.y + lo(v.w) * y.z + up(v.w) * y.w;
        }
    }
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < IH; ++h) {
        float v = a[h];
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        s = fmaf(w[t * IH + h] * 0.044194173824159216f, fmaxf(v, 0.f), s);
    }
    if (l == 0) score[(size_t) t * stride + p] = s;
}
// a float's bits as an unsigned key in the same order (-0 counts as 0)
__device__ __forceinline__ uint32_t okey(float x) {
    const uint32_t b = __float_as_uint(x + 0.f);
    return b ^ ((uint32_t) ((int32_t) b >> 31) | 0x80000000u);
}
// the k best of row t's pos + t + 1 scores, ties to the lowest position; ascending positions
__global__ void __launch_bounds__(1024) select_k(const float* __restrict__ score, int stride, int* __restrict__ sel, const int* __restrict__ at, int k) {
    const int pos = *at;
    __shared__ uint32_t hist[256], pre, rem;
    __shared__ int cnt[1024];
    const int t = blockIdx.x, n = pos + t + 1, id = threadIdx.x;
    const float* s = score + (size_t) t * stride;
    if (n <= k) {
        for (int i = id; i < n; i += 1024) sel[(size_t) t * k + i] = i;
        return;
    }
    if (id == 0) pre = 0, rem = k;
    __syncthreads();
    for (int sh = 24; sh >= 0; sh -= 8) {
        if (id < 256) hist[id] = 0;
        __syncthreads();
        const uint32_t p = pre, mask = sh == 24 ? 0u : ~0u << (sh + 8);
        for (int i = id; i < n; i += 1024) {
            const uint32_t v = okey(s[i]);
            if ((v & mask) == p) atomicAdd(&hist[(v >> sh) & 255u], 1u);
        }
        __syncthreads();
        if (id == 0) {
            int b = 255;
            while (b > 0 && hist[b] < rem) rem -= hist[b--];
            pre = p | ((uint32_t) b << sh);
        }
        __syncthreads();
    }
    // above the threshold: all; at it: the first `rem`. Each thread takes one run of positions, so the output is in order.
    const uint32_t th = pre;
    const int run = (n + 1023) / 1024, a = min(n, id * run), z = min(n, a + run);
    auto scan = [&](int mine) {   // exclusive prefix sum over the block's threads
        cnt[id] = mine;
        __syncthreads();
        for (int o = 1; o < 1024; o <<= 1) {
            const int v = id >= o ? cnt[id - o] : 0;
            __syncthreads();
            cnt[id] += v;
            __syncthreads();
        }
        const int v = cnt[id] - mine;
        __syncthreads();
        return v;
    };
    int eq = 0, over = 0;
    for (int i = a; i < z; ++i) {
        const uint32_t v = okey(s[i]);
        over += v > th, eq += v == th;
    }
    const int eq0 = scan(eq), left = (int) rem;
    int o = scan(over + max(0, min(eq, left - eq0))), e = eq0;
    int* out = sel + (size_t) t * k;
    for (int i = a; i < z; ++i) {
        const uint32_t v = okey(s[i]);
        if (v > th || (v == th && e++ < left)) out[o++] = i;
    }
}
// a [t][nh][i] = q . key / 16 for the i-th position seen; 32 positions a block, a warp for 4 of them
__global__ void __launch_bounds__(256) ascore_k(const float* __restrict__ q, const uint16_t* __restrict__ keys, const int* __restrict__ sel, float* __restrict__ a, int nh, int stride, const int* __restrict__ at, int k) {
    const int pos = *at;
    const int t = blockIdx.y, i = blockIdx.x * 32 + (threadIdx.x >> 3), l = threadIdx.x & 7, n = sel ? min(k, pos + t + 1) : pos + t + 1;
    if (i >= n) return;
    const int p = sel ? sel[(size_t) t * k + i] : i;
    uint4 v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = *(const uint4*) (keys + (size_t) p * AD + (l + 8 * j) * 8);
    for (int h = 0; h < nh; ++h) {
        const float4* x = (const float4*) (q + ((size_t) t * nh + h) * AD);
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 y = x[2 * (l + 8 * j)], z = x[2 * (l + 8 * j) + 1];
            s += lo(v[j].x) * y.x + up(v[j].x) * y.y + lo(v[j].y) * y.z + up(v[j].y) * y.w + lo(v[j].z) * z.x + up(v[j].z) * z.y + lo(v[j].w) * z.z + up(v[j].w) * z.w;
        }
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (l == 0) a[((size_t) t * nh + h) * stride + i] = s * 0.0625f;
    }
}
// one of `parts` runs of positions: its largest score, the sum of exp(score - largest) and the values weighted by it
__global__ void __launch_bounds__(256) avalue_k(const float* __restrict__ a, const uint16_t* __restrict__ vals, const int* __restrict__ sel, float* __restrict__ part, int nh, int stride, const int* __restrict__ at, int k, int parts) {
    const int pos = *at;
    __shared__ float sh[8];
    const int c = blockIdx.x, h = blockIdx.y, t = h / nh, d = threadIdx.x, n = sel ? min(k, pos + t + 1) : pos + t + 1;
    const int run = (n + parts - 1) / parts, i0 = min(n, c * run), i1 = min(n, i0 + run);
    a += (size_t) h * stride;
    float m = -INFINITY;
    for (int i = i0 + d; i < i1; i += 256) m = fmaxf(m, a[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((d & 31) == 0) sh[d >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, sh[i]);
    float w = 0.f, s = 0.f;
    for (int i = i0; i < i1; ++i) {
        const float e = expf(a[i] - m);
        const int p = sel ? sel[(size_t) t * k + i] : i;
        w += e;
        s = fmaf(e, lo(vals[(size_t) p * AD + d]), s);
    }
    float* o = part + ((size_t) h * parts + c) * PART;
    o[d] = s;
    if (d == 0) o[AD] = m, o[AD + 1] = w;
}
__global__ void __launch_bounds__(256) amerge_k(const float* __restrict__ part, float* __restrict__ o, uint32_t* q, int parts, int nh, int first, int t) {
    const int h = blockIdx.x, d = threadIdx.x;
    const float* p = part + (size_t) h * parts * PART;
    float m = -INFINITY, s = 0.f, w = 0.f;
    for (int c = 0; c < parts; ++c) m = fmaxf(m, p[c * PART + AD]);
    for (int c = 0; c < parts; ++c) {
        const float n = p[c * PART + AD + 1];
        if (n <= 0.f) continue;
        const float e = expf(p[c * PART + AD] - m);
        s = fmaf(p[c * PART + d], e, s), w = fmaf(n, e, w);
    }
    const float v = bf(s / w);
    if (q) in8_put<1>(q, in8_sums(q, nh * AD, first + t), nh * AD, first + h / nh, (h % nh * AD + d) / 32, &v);
    else o[(size_t) (first * nh + h) * AD + d] = v;
}

// ---- experts. For job i of `jobs` whose expert's W1 is at ids[i] (0xffff: none here): the up to four jobs w1_k does there at once, a byte each (255: none), or ~0 if an earlier
// job's group has it.
__device__ __forceinline__ int groups(const int* ids, int i, int jobs) {
    const int id = ids[i];
    if (id == 0xffff) return -1;
    int before = 0, n = 0;
    for (int j = 0; j < i; ++j) before += ids[j] == id;
    if (before % 4) return -1;
    uint32_t of = ~0u;
    for (int j = i; j < jobs && n < 4; ++j)
        if (ids[j] == id) of = (of & ~(255u << (8 * n))) | (uint32_t) j << (8 * n), ++n;
    return (int) of;
}
// What a window's routing goes on with. slot [rows][10]: the experts' places from the layer's table, and behind them what w1_k has to do: `groups`, first those the CPU waits for,
// then the others, then -1. The host, if `told`: [rows][10] weight, expert and the window's number step[1] in one word (`TOLD`), so no fence has to wait for the busy memory; the
// input of rows that have an expert all of which the CPU must compute, and then *flag = step[1].
struct Follow {
    const int* table;
    const float* lat;
    const int* step;
    int* slot;
    unsigned long long* told;
    float* lat_h;
    int* flag;
};
constexpr int TOLD = 41;   // bits 0 .. 31 the weight, 32 .. 40 the expert, the rest the number
// ids [t][10] by sigmoid(logit) + bias, ties to the lowest id; w = sigmoid 3.16 / sum. A block has R rows. In each, ten of the 16 groups of 32 keys have one as large as the tenth
// largest of the groups' maxima, so only keys down to that one can be among the ten: a few dozen, which count how many are larger. (More than C: once more with the tenth of the
// first C.) It reads memory once and waits for no other block: beside a product, which keeps the memory busy, each such step takes several us, and in each layer the CPU and the
// experts wait for this kernel (NM67).
template <int R>
__global__ void __launch_bounds__(256) route_k(const float* __restrict__ lg, const float* __restrict__ bias, int* __restrict__ ids, float* __restrict__ w, int rows, Follow f) {
    constexpr int C = 64;
    __shared__ float most[R * 16], key[R][C], pr[R][C], bound[R];
    __shared__ int id[R][C], at[R][C], last[R], top[R][TOP], n[R], place[256], more, cold;
    const int r0 = blockIdx.x * R, t = min(R, rows - r0), l = threadIdx.x, lane = l & 31;
    float p[2 * R], k[2 * R];
    int s[2 * R];
    const int number = f.table ? f.step[1] : 0;
    lg += (size_t) r0 * NE;
#pragma unroll
    for (int i = 0; i < 2 * R; ++i) {
        const int g = 8 * i + (l >> 5), e = g % 16 * 32 + lane;
        p[i] = k[i] = 0.f, s[i] = -1;
        if (g < 16 * t) p[i] = lg[g * 32 + lane], k[i] = bias[e], s[i] = f.table ? f.table[e] : 0;
    }
#pragma unroll
    for (int i = 0; i < 2 * R; ++i) {
        p[i] = sigm(p[i]), k[i] += p[i];
        float m = k[i];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) most[8 * i + (l >> 5)] = m;
    }
    // for logits that are no numbers
    if (l < R * TOP) id[l / TOP][l % TOP] = top[l / TOP][l % TOP] = l % TOP, pr[l / TOP][l % TOP] = 0.f, at[l / TOP][l % TOP] = -1;
    if (l < R) bound[l] = INFINITY, last[l] = NE;
    if (l == 0) cold = 0;
    __syncthreads();
    if (l < 16 * R) {
        const float* m = most + l / 16 * 16;
        const int j = l % 16;
        int r = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) r += m[i] > m[j] || (m[i] == m[j] && i < j);
        if (r == TOP - 1) bound[l / 16] = m[j];
    }
    for (bool again = true; again;) {
        __syncthreads();
        if (l < R) n[l] = 0;
        if (l == 0) more = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2 * R; ++i) {
            const int g = 8 * i + (l >> 5), r = g / 16, e = g % 16 * 32 + lane;
            if (r < t && (k[i] > bound[r] || (k[i] == bound[r] && e <= last[r]))) {
                const int c = atomicAdd(&n[r], 1);
                if (c < C) key[r][c] = k[i], pr[r][c] = p[i], id[r][c] = e, at[r][c] = s[i];
            }
        }
        __syncthreads();
        for (int c = l; c < t * C; c += 256) {
            const int r = c / C, j = c % C, m = min(n[r], C);
            if (j >= m) continue;
            int q = 0;
            for (int i = 0; i < m && q < TOP; ++i) q += key[r][i] > key[r][j] || (key[r][i] == key[r][j] && id[r][i] < id[r][j]);
            if (q < TOP) top[r][q] = j;
            if (q == TOP - 1 && n[r] > C) bound[r] = key[r][j], last[r] = id[r][j], more = 1;
        }
        __syncthreads();
        again = more;
    }
    const int jobs = t * TOP;
    if (l < jobs) {
        const int r = l / TOP, j = top[r][l % TOP];
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < TOP; ++i) sum += pr[r][top[r][i]];
        const float v = pr[r][j] * (3.16f / sum);
        w[r0 * TOP + l] = v;
        if (ids) ids[r0 * TOP + l] = id[r][j];
        if (f.table) {
            f.slot[l] = place[l] = at[r][j];
            if (f.told) {
                const unsigned long long u = (unsigned long long) number << TOLD | (unsigned long long) id[r][j] << 32 | __float_as_uint(v);
                __asm__ volatile("st.volatile.global.u64 [%0], %1;" :: "l"(f.told + l), "l"(u) : "memory");
                if (at[r][j] == -1) atomicOr(&cold, 1 << r);
            }
        }
    }
    if (!f.table) return;
    __syncthreads();
    // the first of each group
    const int v = l < jobs ? place[l] : 0;
    if (l < jobs) id[l / C][l % C] = v & 0xffff;
    __syncthreads();
    const int of = l < jobs ? groups(&id[0][0], l, jobs) : -1, c = of == -1 ? 2 : v >= 0;
    __syncthreads();
    if (l < jobs) place[l] = c;
    __syncthreads();
    if (l < jobs) {
        int r = 0;
        for (int i = 0; i < jobs; ++i) r += place[i] < c || (place[i] == c && i < l);
        f.slot[jobs + r] = of;
    }
    if (!cold) return;
    for (int j = l; j < t * LAT; j += 256)
        if (cold >> (j / LAT) & 1) f.lat_h[j] = f.lat[j];
    __threadfence_system();
    __syncthreads();
    if (l == 0) *(volatile int*) f.flag = number;
}
// what changed in the table since the last window
struct Patch {
    int n, at[126], v[126];
};
__global__ void patch_k(int* table, Patch p) {
    if ((int) threadIdx.x < p.n) table[p.at[threadIdx.x]] = p.v[threadIdx.x];
}
// A card's half of an expert is in two places of the pool, W1 and W2, each of `half_bytes`; `slot` names both: W1's place in the low 16 bits, W2's in the high ones,
// 0xffff: not in VRAM. So slot < 0 means that the CPU has something to do (W2 is there only together with W1), and slot = -1 that it has all of it to do.
// W1: codes [ff][768] (4 bits), exponents [ff][24]. W2 by columns as the host keeps it (chonk-cpu/src/cols.rs): codes
// [ff][24 tiles][16], a tile = 32 rows, exponents [ff / 32][768]. 32 codes are 16 bytes as ggml has them: byte j holds code j (low) and code 16 + j (high).
// A code (sign, two exponent bits, one mantissa bit) is the top of a float: with the exponent field 0 .. 3 that float is the code's value times 2^-126, denormals
// included, and no conversion is needed. The other factor carries 2^96 (exact: only its exponent grows), the group's scale the remaining 2^30.
constexpr float UP96 = 0x1p96f;
constexpr uint32_t EM = 0x01c00000u, SG = 0x80000000u;
template <int AT>   // position of the code's lowest bit
__device__ __forceinline__ float code(uint32_t c) {
    const uint32_t a = AT <= 22 ? c << (AT <= 22 ? 22 - AT : 0) : c >> (AT > 22 ? AT - 22 : 0);
    return __uint_as_float((a & EM) | ((c << (28 - AT)) & SG));
}
__device__ __forceinline__ float scale30(uint32_t e) { return __uint_as_float((e + 30u) << 23); }
// Job j = expert j % 10 of row j / 10; slot[j] < 0: not on this card (its output is zero, the host adds it). An expert that several rows use is read once. a [jobs][ff]
template <int N>
__device__ __forceinline__ void w1_rows(const uint8_t* e, const uint16_t (*xs)[LAT], const int* to, float* a, int ff, float (*hs)[32]) {
    const int r = blockIdx.x * 32 + (threadIdx.x >> 3), l = threadIdx.x & 7;
    // a thread takes a word of each pair of blocks: the 8 threads of a row read 32 bytes side by side, and different banks of xs
    const uint32_t* w = (const uint32_t*) (e + (size_t) r * (LAT / 2)) + l;
    const uint2 ex = ((const uint2*) (e + (size_t) ff * (LAT / 2)))[r];
    float s[N] = {};
#pragma unroll 1
    for (int p = 0; p < LAT / 64; p += 6) {
        uint32_t v[6];
        // the distances of twelve blocks, from this thread's half of the first pair on
        const uint32_t d = (p ? ex.y : ex.x >> 8) >> 2 * (l >> 2);
#pragma unroll
        for (int i = 0; i < 6; ++i) v[i] = w[(p + i) * 8];
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const uint32_t c = v[i];
            const int at = (p + i) * 64 + (l >> 2) * 32 + (l & 3) * 4;
            const float c0 = code<0>(c), c1 = code<8>(c), c2 = code<16>(c), c3 = code<24>(c), c4 = code<4>(c), c5 = code<12>(c), c6 = code<20>(c), c7 = code<28>(c);
#pragma unroll
            for (int m = 0; m < N; ++m) {
                const uint2 x = *(const uint2*) &xs[m][at], y = *(const uint2*) &xs[m][at + 16];
                const float g = c0 * lo(x.x) + c1 * up(x.x) + c2 * lo(x.y) + c3 * up(x.y) + (c4 * lo(y.x) + c5 * up(y.x) + c6 * lo(y.y) + c7 * up(y.y));
                s[m] = fmaf(g, below(d >> 4 * i & 3u), s[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < N; ++m) {
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) s[m] += __shfl_xor_sync(0xffffffffu, s[m], o);
        if (l == 0) a[(size_t) to[m] * ff + r] = hs[m][r & 31] = relu2(s[m] * scale30(ex.x & 255u), true);
    }
}
// The inner values of an expert whose W2 the CPU does go to host memory packed, because six in seven are zero and PCIe is slow. 32 rows are a record of up to five packets
// of 16 bytes: a mask, the call's tag and 5 values; then the tag and 7 values each, only as many as needed (BF16, so 16 bits hold a value exactly). [jobs][2 cards][ff / 32]
// records. The CPU waits until a packet has the tag and none of its four words is ~0u any more, what it leaves behind (no word but a full mask can be that: values are not
// negative). So neither order nor a packet's arriving in one piece matters, and no fence is needed: one in each of the ~256 blocks took 75 us a call on this machine (NM34).
// `route_k` puts the experts the CPU waits for first: up to AHEAD of them have a launch of their own (`ahead`), which can go before all else on the card.
constexpr int AHEAD = 6;
__global__ void __launch_bounds__(256) w1_k(bool ahead, const uint8_t* __restrict__ pool, size_t half, const int* __restrict__ slot, const float* __restrict__ x, float* __restrict__ a, int ff, int jobs, const int* __restrict__ step, uint4* host, int card, int call) {
    __shared__ __align__(16) float hs[4][32];
    __shared__ uint4 rec[4][5];
    __shared__ __align__(16) uint16_t xs[4][LAT];
    const uint32_t of = (uint32_t) slot[jobs + blockIdx.y];   // see `Follow`
    if (of == ~0u) return;
    const int at = slot[of & 255u];
    if (ahead != (at < 0 && blockIdx.y < AHEAD)) return;
    int to[4], n = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if ((of >> (8 * i) & 255u) != 255u) to[n++] = of >> (8 * i) & 255u;
    for (int m = 0; m < n; ++m)
        for (int i = threadIdx.x; i < LAT; i += 256) xs[m][i] = (uint16_t) hi16(x[(size_t) (to[m] / TOP) * LAT + i] * UP96);
    __syncthreads();
    const uint8_t* e = pool + half * (at & 0xffff);
    if (n == 1) w1_rows<1>(e, xs, to, a, ff, hs);
    else if (n == 2) w1_rows<2>(e, xs, to, a, ff, hs);
    else if (n == 3) w1_rows<3>(e, xs, to, a, ff, hs);
    else w1_rows<4>(e, xs, to, a, ff, hs);
    if (at >= 0 || !host) return;
    __syncthreads();
    const int l = threadIdx.x;
    if (l >= n) return;
    for (int p = 0; p < 5; ++p) rec[l][p] = make_uint4(0, 0, 0, 0);
    uint16_t* v = (uint16_t*) rec[l];
    const uint16_t tag = (uint16_t) (step[1] * 64 + call);
    uint32_t mask = 0;
    int c = 0;
    for (int i = 0; i < 32; ++i)
        if (hs[l][i] != 0.f) mask |= 1u << i, v[c < 5 ? 3 + c : 9 + (c - 5) / 7 * 8 + (c - 5) % 7] = (uint16_t) hi16(hs[l][i]), ++c;
    *(uint32_t*) rec[l] = mask, v[2] = tag;
    uint4* o = host + ((size_t) (to[l] * 2 + card) * (ff / 32) + blockIdx.x) * 5;
    for (int p = 0; p <= (c + 1) / 7; ++p) {
        if (p) v[8 * p] = tag;
        xstore4((float*) (o + p), *(const float4*) &rec[l][p]);
    }
}
#include "soft1.cuh"
#include "soft_seen.cuh"
// part [jobs][W2P][768] = one of W2P runs of columns times the inner values. Four in five of those are zero, their columns are not read. A thread has 8 rows, a word a column. It asks for
// Q columns at once (NM105): a run's ~45 active ones then take four times the memory's latency; four of one group of 32 at a time took 16 times.
constexpr int W2P = 8;
__global__ void __launch_bounds__(96) w2_k(const uint8_t* __restrict__ pool, size_t half, const int* __restrict__ slot, const float* __restrict__ a, float* __restrict__ part, int ff, int* late) {
    constexpr int Q = 12;
    __shared__ float as[256];
    __shared__ uint32_t mask[8];
    __shared__ uint16_t dist[8][96];
    __shared__ uint8_t col[256];
    const int j = blockIdx.y, l = threadIdx.x, lane = l & 31, run = ff / W2P, G = run / 32, c0 = blockIdx.x * run;
    const float* mine = a + (size_t) j * ff + c0;
    const int at = slot[j];
    float in[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) in[i] = (l >> 5) + 3 * i < G ? mine[((l >> 5) + 3 * i) * 32 + lane] : 0.f;
    if (at < 0) return;
    const uint8_t* e = pool + half * (at >> 16);
    const uint32_t* w = (const uint32_t*) (e + (size_t) c0 * (LAT / 2)) + l;
    Steps ex(e + (size_t) ff * (LAT / 2), ff);
    ex.open(ff, late);
    const uint32_t odd = ex.odd(c0 / 32);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int g = (l >> 5) + 3 * i;
        if (g >= G) break;
        as[g * 32 + lane] = in[i];
        const uint32_t m = __ballot_sync(0xffffffffu, in[i] != 0.f);
        if (lane == 0) mask[g] = m;
    }
    {
        uint32_t d[8];
#pragma unroll
        for (int g = 0; g < 8; ++g) d[g] = g < G ? ex.step[(size_t) (c0 / 32 + g) * 96 + l] : 0u;
#pragma unroll
        for (int g = 0; g < 8; ++g) dist[g][l] = (uint16_t) d[g];
    }
    __syncthreads();
    int n = 0;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        if (g >= G) break;
        if (g % 3 == l >> 5 && (mask[g] >> lane & 1u)) col[n + __popc(mask[g] & ((1u << lane) - 1u))] = (uint8_t) (g * 32 + lane);
        n += __popc(mask[g]);
    }
    __syncthreads();
    const int r0 = l / 4 * 32 + l % 4 * 4;   // rows r0 .. r0 + 3 in the low nibbles, r0 + 16 .. in the high ones
    float s[8] = {}, f[8] = {};
    int g = -1;
    const auto fold = [&]() {
        if (g < 0) return;
        const uint32_t v = dist[g][l];
        uint32_t d[8];
#pragma unroll
        for (int b = 0; b < 8; ++b) d[b] = v >> 2 * b & 3u;
        if (odd >> g & 1u) ex.patch(c0 / 32 + g, l, d);
#pragma unroll
        for (int b = 0; b < 8; ++b) s[b] = fmaf(f[b], below(d[b]), s[b]), f[b] = 0.f;
    };
#pragma unroll 1
    for (int k = 0; k < n; k += Q) {
        int c[Q];
        uint32_t v[Q];
#pragma unroll
        for (int q = 0; q < Q; ++q) c[q] = k + q < n ? col[k + q] : 0, v[q] = k + q < n ? w[(size_t) c[q] * (LAT / 8)] : 0u;
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            if (k + q >= n) break;
            if (c[q] >> 5 != g) fold(), g = c[q] >> 5;
            const float x = as[c[q]] * UP96;
            f[0] = fmaf(code<0>(v[q]), x, f[0]), f[1] = fmaf(code<8>(v[q]), x, f[1]), f[2] = fmaf(code<16>(v[q]), x, f[2]), f[3] = fmaf(code<24>(v[q]), x, f[3]);
            f[4] = fmaf(code<4>(v[q]), x, f[4]), f[5] = fmaf(code<12>(v[q]), x, f[5]), f[6] = fmaf(code<20>(v[q]), x, f[6]), f[7] = fmaf(code<28>(v[q]), x, f[7]);
        }
    }
    fold();
    const uint32_t t0 = *(const uint32_t*) (ex.top + r0), t1 = *(const uint32_t*) (ex.top + r0 + 16);
    float* o = part + ((size_t) j * W2P + blockIdx.x) * LAT + r0;
#pragma unroll
    for (int b = 0; b < 4; ++b) o[b] = s[b] * scale30(t0 >> 8 * b & 255u), o[16 + b] = s[4 + b] * scale30(t1 >> 8 * b & 255u);
}
// y[t] = sum over the row's experts, in router order, of w part; with `tx` also to the other card, marked as `gather_k` says
__global__ void __launch_bounds__(256) wsum_k(const float* __restrict__ part, const int* __restrict__ slot, const float* __restrict__ w, float* __restrict__ y, int t, int4* tx, int mark,
                                              const int* marks) {
    const int i = blockIdx.x * 256 + threadIdx.x, r = i / LAT;
    if (r >= t) return;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < TOP; ++j) {
        if (slot[r * TOP + j] < 0) continue;
        const float* p = part + (size_t) (r * TOP + j) * W2P * LAT + i % LAT;
        float v[W2P], q = 0.f;
#pragma unroll
        for (int c = 0; c < W2P; ++c) v[c] = p[(size_t) c * LAT];
#pragma unroll
        for (int c = 0; c < W2P; ++c) q += v[c];
        s = fmaf(q, w[r * TOP + j], s);
    }
    y[i] = s;
    if (tx) xsend1(s, tx + i / 8, marks ? *marks >> r & 1 : mark);
}
// ---- what lets a whole token run as one graph per card: the cards meet inside kernels (xspin.cuh), the CPU follows through flags in host memory.
// The routed experts' sum of both cards and of the CPU (when a slot is missing: once *ready is the token's number), normalised. One block a row. Without `tx` this card's part is
// on its way already (`wsum_k`), and most likely the other's as well.
__global__ void __launch_bounds__(96) gather_k(const float* __restrict__ ye, int4* tx, const int4* rx, int* late, int mark, const int* marks, const int* __restrict__ slot,
                                               const int* __restrict__ step, const volatile int* ready, const float* miss, const float* __restrict__ norm, float* __restrict__ y, uint32_t* p,
                                               int t, float eps) {
    __shared__ float sh[3];
    __shared__ int cold;
    const int row = blockIdx.x, j = row * (LAT / 8) + threadIdx.x;
    if (marks) mark = *marks >> row & 1;
    const int4 mine = tx ? xsend(ye + 8 * j, tx + j, mark) : xpack(ye + 8 * j, mark);
    if (threadIdx.x == 0) {
        int c = 0;
        for (int i = 0; i < TOP; ++i) c |= slot[row * TOP + i] < 0;
        if (c) {
            const int want = step[1];
            long long since = 0;
            for (int n = 1; *ready != want; ++n)
                if (xover(n, since, late, 2)) break;
            __threadfence_system();
        }
        cold = c;
    }
    __syncthreads();
    float v[8], q = 0.f;
    xsums(mine, rx + j, mark, late, v, !tx);
    if (cold) {
        const int4 m = xload4(miss + 8 * j), n = xload4(miss + 8 * j + 4);
        v[0] += __int_as_float(m.x), v[1] += __int_as_float(m.y), v[2] += __int_as_float(m.z), v[3] += __int_as_float(m.w);
        v[4] += __int_as_float(n.x), v[5] += __int_as_float(n.y), v[6] += __int_as_float(n.z), v[7] += __int_as_float(n.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) q += v[i] * v[i];
    const float inv = rsqrtf(bsum(q, sh) / LAT + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = bf(v[i] * inv * norm[8 * threadIdx.x + i]);
        if (y) y[8 * j + i] = v[i];
    }
    if (p) in8_put<8>(p, in8_sums(p, LAT, t), LAT, row, threadIdx.x / 4, v);
}
// Within a graph a kernel that waits for one of another stream starts 8 to 15 us after that one's end; within a stream it is 2 (NM104). So the experts' branch says in the card's
// memory that its sums are ready (`open_k`), and the kernel that needs them, long started, looks there. What it reads then goes past the L1.
__global__ void open_k(int* gate, const int* step, int call) { *(volatile int*) gate = step[1] * 64 + call; }
// `xwrite_row`, a block a row
template <int N>
__global__ void __launch_bounds__(384) xwrite_k(float* __restrict__ h, const float* __restrict__ part, int4* tx, const int4* rx, int* late, int mark, const float* __restrict__ u,
                                                const float* __restrict__ keep, const float* __restrict__ wr, Next n0, Next n1, int t, float eps, Gate gate) {
    __shared__ float sh[12 * (N ? N : 1)];
    xwrite_row<N>(blockIdx.x, sh, h, part, nullptr, tx, rx, late, mark, u, keep, wr, n0, n1, t, eps, gate);
}
// The tokens' embeddings out of the host's table (BF16 [vocab][3072]), each `copies` times: y [t][copies][3072]
__global__ void __launch_bounds__(256) embed_k(const int* __restrict__ tok, const uint16_t* table, float* __restrict__ y, int copies) {
    const uint4* p = (const uint4*) (table + (size_t) tok[blockIdx.x] * H);
    y += (size_t) blockIdx.x * copies * H;
    for (int i = threadIdx.x; i < H / 8; i += 256) {
        const uint4 v = p[i];
        for (int c = 0; c < copies; ++c) {
            float4* o = (float4*) (y + (size_t) c * H + 8 * i);
            o[0] = make_float4(lo(v.x), up(v.x), lo(v.y), up(v.y)), o[1] = make_float4(lo(v.z), up(v.z), lo(v.w), up(v.w));
        }
    }
}
// The drafter's one stream: r = bf((first ? 0 : r) + bf(u + bf(both cards' addends))), u may be null
__global__ void __launch_bounds__(384) xadd_k(float* __restrict__ r, const float* __restrict__ part, int4* tx, const int4* rx, int* late, const int* marks, const float* __restrict__ u, int first, Gate gate) {
    const int j = blockIdx.x * 384 + threadIdx.x, mark = *marks >> blockIdx.x & 1;
    float d[8];
    xsums(xsend(part + 8 * j, tx + j, mark), rx + j, mark, late, d);
    through(gate, late);
    float4 a[2] = {};
    if (u) a[0] = gated(u + 8 * j), a[1] = gated(u + 8 * j + 4);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        d[i] = bf(d[i]);
        if (u) d[i] = bf(((const float*) &a[i / 4])[i % 4] + d[i]);
        r[8 * j + i] = first ? d[i] : bf(r[8 * j + i] + d[i]);
    }
}
// The best of each row's n values in runs of n / BP: part [t][BP] = value, index, sum of exp(v - value) over the run.
// `list` (for one row, in host memory, or null): each run's best value and the best one of another thread, their places in 16 bits each, `*tag`: 16 bytes that arrive at once
constexpr int BP = 64;
__device__ __forceinline__ bool better(float v, int i, float w, int j) { return v > w || (v == w && i < j); }
__global__ void __launch_bounds__(256) best_k(const float* __restrict__ y, int n, float4* __restrict__ part, float4* __restrict__ list, const int* __restrict__ tag) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int run = n / BP, l = threadIdx.x;
    const float* p = y + (size_t) blockIdx.y * n + (size_t) blockIdx.x * run;
    float v = -INFINITY;
    int at = 0x7fffffff;
    for (int i = l; i < run; i += 256)
        if (better(p[i], i, v, at)) v = p[i], at = i;
    const auto most = [&](float& v, int& at) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float w = __shfl_xor_sync(0xffffffffu, v, o);
            const int j = __shfl_xor_sync(0xffffffffu, at, o);
            if (better(w, j, v, at)) v = w, at = j;
        }
        if ((l & 31) == 0) sv[l >> 5] = v, si[l >> 5] = at;
        __syncthreads();
        v = sv[0], at = si[0];
        for (int i = 1; i < 8; ++i)
            if (better(sv[i], si[i], v, at)) v = sv[i], at = si[i];
        __syncthreads();
    };
    float v2 = v;
    int at2 = at;
    most(v, at);
    float z = 0.f;
    for (int i = l; i < run; i += 256) z += __expf(p[i] - v);
    z = bsum(z, sv);
    if (l == 0) part[blockIdx.y * BP + blockIdx.x] = make_float4(v, __int_as_float(blockIdx.x * run + at), z, 0.f);
    if (list) {
        __syncthreads();
        if (at2 == at) v2 = -INFINITY, at2 = 0x7fffffff;
        most(v2, at2);
        if (l == 0) xstore4((float*) (list + blockIdx.x), make_float4(v, v2, __int_as_float((blockIdx.x * run + at) | ((blockIdx.x * run + (at2 < run ? at2 : at)) << 16)), __int_as_float(*tag)));
    }
}
// ... then of both cards' halves of the vocabulary: tok[row] (unless null); out[row] and its probability among these n x 2 tokens, prob[row], in host memory (unless null)
__global__ void __launch_bounds__(BP) best_merge_k(const float4* __restrict__ part, const int* __restrict__ tokens, const int* __restrict__ names, int extra, float* tx, float* rx, int* late, int* tok, int* out, float* prob) {
    __shared__ float4 sh[BP];
    const int r = blockIdx.x;
    sh[threadIdx.x] = part[r * BP + threadIdx.x];
    __syncthreads();
    if (threadIdx.x) return;
    float v = sh[0].x, z = 0.f;
    int at = __float_as_int(sh[0].y);
    for (int i = 1; i < BP; ++i)
        if (better(sh[i].x, __float_as_int(sh[i].y), v, at)) v = sh[i].x, at = __float_as_int(sh[i].y);
    for (int i = 0; i < BP; ++i) z += sh[i].z * __expf(sh[i].x - v);
    // the tokens of the first `extra`, which change, and of the card's own rows
    at = at < extra ? names[at] : tokens[at - extra];
    xstore4(tx + 4 * r, make_float4(v, __int_as_float(at), z, 0.f));
    const float4 o = xrecv4(rx + 4 * r, late);
    const float top = fmaxf(v, o.x), p = 1.f / (z * __expf(v - top) + o.z * __expf(o.x - top));
    if (better(o.x, __float_as_int(o.y), v, at)) at = __float_as_int(o.y);
    if (tok) tok[r] = at;
    if (out) {
        // the host acts on the token as soon as it sees the probability
        out[r] = at;
        __threadfence_system();
        *(volatile float*) (prob + r) = p;
    }
}
inline int blocks(int n, int b) { return (n + b - 1) / b; }
}  // namespace

extern "C" {
int nemo_soft();   // nemo_chunk.cu
int nemo_trial();
int nemo_read(const float* h, const float* w, const float* norm, float* y, uint32_t* p, int t, float eps, void* s) {
    read_k<<<t, 256, 0, AT(s)>>>(h, w, norm, y, p, t, eps);
    return (int) cudaGetLastError();
}
int nemo_write(float* h, const float* u, const float* v, const float* keep, const float* wr, int t, int round, void* s) {
    write_k<<<t * H / 256, 256, 0, AT(s)>>>(h, u, v, keep, wr, t, round);
    return (int) cudaGetLastError();
}
int nemo_sum(const float* a, const float* b, float* y, int n, int round, void* s) {
    sum_k<<<blocks(n, 256), 256, 0, AT(s)>>>(a, b, y, n, round);
    return (int) cudaGetLastError();
}
int nemo_rms_row(const float* x, const int* at, const float* w, float* y, int n, float eps, void* s) {
    rms_row_k<<<1, 256, 0, AT(s)>>>(x, at, w, y, n, eps);
    return (int) cudaGetLastError();
}
int nemo_rms(const float* x, const float* w, float* y, uint32_t* p, int n, int t, float eps, void* s) {
    if (p && n % 256) return (int) cudaErrorInvalidValue;
    rms_k<<<t, 256, 0, AT(s)>>>(x, w, y, p, n, t, eps);
    return (int) cudaGetLastError();
}
int nemo_layer_norm(const float* x, int ldx, const float* w, const float* b, float* y, uint32_t* p, int n, int t, float eps, void* s) {
    if (p && n % 256) return (int) cudaErrorInvalidValue;
    layer_norm_k<<<t, 256, 0, AT(s)>>>(x, ldx, w, b, y, p, n, t, eps);
    return (int) cudaGetLastError();
}
// t rows of k values, in place or, with p, packed
int nemo_relu2(float* x, uint32_t* p, int k, int t, void* s) {
    if (p && k % 256) return (int) cudaErrorInvalidValue;
    relu2_k<<<blocks(k * t, 256), 256, 0, AT(s)>>>(x, p, k * t, k, t);
    return (int) cudaGetLastError();
}
int nemo_matvec(const uint32_t* w, const uint8_t* sc, const float* x, float* y, int rows, int k, int t, int round, void* s) {
    if (k % 32 || k > 6144) return (int) cudaErrorInvalidValue;
    const int g = blocks(rows, MW);
    for (int r = 0; r < t;) {
        const int n = min(4, t - r);
        const float* xr = x + (size_t) r * k;
        float* yr = y + (size_t) r * rows;
#define MV(T, K) mv_k<T, K><<<g, MW * 32, 0, AT(s)>>>((const uint4*) w, sc, xr, yr, rows, k, round)
        if (k > 4096) n == 1 ? MV(1, 6144) : n == 2 ? MV(2, 6144) : n == 3 ? MV(3, 6144) : MV(4, 6144);
        else n == 1 ? MV(1, 4096) : n == 2 ? MV(2, 4096) : n == 3 ? MV(3, 4096) : MV(4, 4096);
#undef MV
        r += n;
    }
    return (int) cudaGetLastError();
}
int nemo_gdp(float* u, int ld, const float* conv, float* cbank, const float* alpha, const float* beta, const float* a, const float* dt, float* sbank, const int* step, const float* gate,
             const float* norm, float* o, uint32_t* p, int nh, int first, int t, float eps, void* s) {
    if (p && first && first + t > 8) return (int) cudaErrorInvalidValue;   // `in8_sums` moves
    gdp_k<<<nh, 256, 0, AT(s)>>>(u, ld, conv, cbank, alpha, beta, a, dt, sbank, step, gate, norm, o, p, nh, first, t, eps);
    return (int) cudaGetLastError();
}
int nemo_gdp_norm(float* o, const float* gate, int ld, const float* norm, int nh, int t, float eps, void* s) {
    gdp_norm_k<<<nh * t, DV, 0, AT(s)>>>(o, gate, ld, norm, nh, t, eps);
    return (int) cudaGetLastError();
}
// `nemo_gdp` over a chunk; aux [t][nh][12]; the banks' row 0 gets the state after the last row
int nemo_gdp_chunk(float* u, int ld, const float* conv, float* cbank, const float* alpha, const float* beta, const float* a, const float* dt, float* sbank, const int* step, const float* gate,
                   const float* norm, float* aux, float* o, int nh, int t, float eps, void* s) {
    const int c = nh * (DK + HH * DK + HH * DV);
    conv_k<<<blocks(c, 256), 256, 0, AT(s)>>>(u, ld, conv, cbank, step, c, t);
    gdp_prep_k<<<dim3(nh, t), DK, 0, AT(s)>>>(u, ld, alpha, beta, a, dt, aux, nh);
    if (nemo_soft() && nemo_trial() != 1) gdp_seq4_k<<<dim3(nh, DV / 8), 128, 0, AT(s)>>>(u, ld, aux, sbank, step, o, nh, t);
    else gdp_seq_k<<<dim3(nh, DV / 2), 32, 0, AT(s)>>>(u, ld, aux, sbank, step, o, nh, t);
    return nemo_gdp_norm(o, gate, ld, norm, nh, t, eps, s);
}
// `n` words from page-locked host memory, read by the shader: a DMA copy would queue behind every expert copy already issued
int nemo_pull(int* dst, const int* host, int n, void* s) {
    pull_k<<<blocks(n, 1024), 256, 0, AT(s)>>>(dst, host, n);
    return (int) cudaGetLastError();
}
int nemo_fetch(float* dst, const float* host, int n, void* s) {
    if (n % 4) return (int) cudaErrorInvalidValue;
    fetch_k<<<1, 1024, 0, AT(s)>>>((uint4*) dst, (const uint4*) host, n / 4);
    return (int) cudaGetLastError();
}
int nemo_put(const float* x, int ld, uint16_t* cache, const int* pos, int width, int t, void* s) {
    put_k<<<blocks(width * t, 256), 256, 0, AT(s)>>>(x, ld, cache, pos, width, width * t);
    return (int) cudaGetLastError();
}
// `choose`: more positions than are chosen, so what the choice needs is made too
int nemo_enter(const float* u, int ld, uint16_t* keys, uint16_t* vals, uint16_t* ik, const float* kw, const float* kb, const float* x, const float* qw, const float* qb, const uint16_t* iw, float* y,
               uint32_t* p, float* hw, const int* pos, int first, int t, int choose, float eps, void* s) {
    if (p && first && first + t > 8) return (int) cudaErrorInvalidValue;
    enter_k<<<dim3(t, choose ? 3 : 1), 256, 0, AT(s)>>>(Enter{u, ld, keys, vals, ik, kw, kb, x, qw, qb, iw, y, p, hw, pos, first}, t, eps);
    return (int) cudaGetLastError();
}
// positions seen by rows pos .. pos + t - 1 (all of them while there are at most k); pos + t <= bound; score [t][stride], sel [t][k]
int nemo_select(const float* q, const float* w, const uint16_t* keys, float* score, int stride, int* sel, const int* pos, int bound, int t, int k, void* s) {
    if (bound < k || stride < bound) return (int) cudaErrorInvalidValue;
    if (nemo_soft() && stride % 4 == 0 && nemo_trial() != 1) {
        const int b = blocks(bound, 128);
        for (int i = 0; i < t; i += 4) switch (min(4, t - i)) {
            case 1: iscores_k<1><<<b, 256, 0, AT(s)>>>(q, w, keys, score, stride, pos, i); break;
            case 2: iscores_k<2><<<b, 256, 0, AT(s)>>>(q, w, keys, score, stride, pos, i); break;
            case 3: iscores_k<3><<<b, 256, 0, AT(s)>>>(q, w, keys, score, stride, pos, i); break;
            default: iscores_k<4><<<b, 256, 0, AT(s)>>>(q, w, keys, score, stride, pos, i);
        }
        select_wide_k<<<t, 1024, 0, AT(s)>>>(score, stride, sel, pos, k);
        return (int) cudaGetLastError();
    }
    iscore_k<<<dim3(blocks(bound, 32), t), 256, 0, AT(s)>>>(q, w, keys, score, stride, pos);
    select_k<<<t, 1024, 0, AT(s)>>>(score, stride, sel, pos, k);
    return (int) cudaGetLastError();
}
// sel null: every position up to the row's own. a [t][nh][stride], part [t nh][parts][258]
// the parts of `t` rows' heads put together: `amerge_k`
int nemo_amerge(const float* part, float* o, uint32_t* p, int parts, int nh, int first, int t, void* s) {
    if (p && first && first + t > 8) return (int) cudaErrorInvalidValue;
    amerge_k<<<nh * t, 256, 0, AT(s)>>>(part, o, p, parts, nh, first, t);
    return (int) cudaGetLastError();
}
int nemo_attn(const float* q, const uint16_t* keys, const uint16_t* vals, const int* sel, float* a, int stride, float* part, int parts, float* o, uint32_t* p, int nh, const int* pos, int bound,
              int first, int t, int k, void* s) {
    const int n = sel ? k : bound;
    if (stride < n) return (int) cudaErrorInvalidValue;
    ascore_k<<<dim3(blocks(n, 32), t), 256, 0, AT(s)>>>(q, keys, sel, a, nh, stride, pos, k);
    if (nemo_soft() && nh <= 16 && blocks(n, parts) <= 128 && nemo_trial() != 1) avalues_k<<<dim3(parts, t), 256, 0, AT(s)>>>(a, vals, sel, part, nh, stride, pos, k, parts);
    else avalue_k<<<dim3(parts, nh * t), 256, 0, AT(s)>>>(a, vals, sel, part, nh, stride, pos, k, parts);
    return nemo_amerge(part, o, p, parts, nh, first, t, s);
}
int nemo_route(const float* logits, const float* bias, int* ids, float* w, int t, void* s) {
    route_k<4><<<blocks(t, 4), 256, 0, AT(s)>>>(logits, bias, ids, w, t, Follow{});
    return (int) cudaGetLastError();
}
// a window's: `Follow`
int nemo_routes(const float* logits, const float* bias, float* w, int t, const float* lat, const int* step, const int* table, int* slot, void* told, float* lat_h, int* flag, void* s) {
    if (t < 1 || t > 16) return (int) cudaErrorInvalidValue;
    const Follow f = {table, lat, step, slot, (unsigned long long*) told, lat_h, flag};
    if (t <= 4) route_k<4><<<1, 256, 0, AT(s)>>>(logits, bias, nullptr, w, t, f);
    else route_k<16><<<1, 256, 0, AT(s)>>>(logits, bias, nullptr, w, t, f);
    return (int) cudaGetLastError();
}
// table[at[i]] = v[i]
int nemo_patch(int* table, const int* at, const int* v, int n, void* s) {
    for (int i = 0; i < n; i += 126) {
        Patch p;
        p.n = min(n - i, 126);
        for (int j = 0; j < p.n; ++j) p.at[j] = at[i + j], p.v[j] = v[i + j];
        patch_k<<<1, 128, 0, AT(s)>>>(table, p);
    }
    return (int) cudaGetLastError();
}
// part [t][10][8][768]
int nemo_experts(const uint8_t* pool, const int* slot, const float* x, float* a, float* part, int ff, int t, const int* step, void* host, int card, int call, int* late, void* s) {
    const size_t half = half_bytes(ff);
    if (ff % 1024 || ff > 2048 || t * TOP > 256) return (int) cudaErrorInvalidValue;
    if (nemo_soft()) w1_soft_k<<<dim3(ff / (32 * CH), TOP * t), 256, 0, AT(s)>>>(false, pool, half, slot, x, a, ff, TOP * t, step, (uint4*) host, card, call);
    else w1_k<<<dim3(ff / 32, TOP * t), 256, 0, AT(s)>>>(false, pool, half, slot, x, a, ff, TOP * t, step, (uint4*) host, card, call);
    w2_k<<<dim3(W2P, TOP * t), 96, 0, AT(s)>>>(pool, half, slot, a, part, ff, late);
    return (int) cudaGetLastError();
}
// ... and their sum; `mark`: the exchange's; or with `marks` (on the card) each row's own bit of that word
int nemo_weigh(const float* part, const int* slot, const float* w, float* y, int t, float* tx, int mark, const int* marks, void* s) {
    wsum_k<<<blocks(t * LAT, 256), 256, 0, AT(s)>>>(part, slot, w, y, t, (int4*) tx, mark, marks);
    return (int) cudaGetLastError();
}
// before nemo_experts or beside it: W1 of the experts the CPU waits for
int nemo_ahead(const uint8_t* pool, const int* slot, const float* x, float* a, int ff, int t, const int* step, void* host, int card, int call, void* s) {
    const size_t half = half_bytes(ff);
    if (ff % 1024 || ff > 4096 || t * TOP > 256) return (int) cudaErrorInvalidValue;
    if (nemo_soft()) w1_soft_k<<<dim3(ff / (32 * CH), AHEAD), 256, 0, AT(s)>>>(true, pool, half, slot, x, a, ff, TOP * t, step, (uint4*) host, card, call);
    else w1_k<<<dim3(ff / 32, AHEAD), 256, 0, AT(s)>>>(true, pool, half, slot, x, a, ff, TOP * t, step, (uint4*) host, card, call);
    return (int) cudaGetLastError();
}
int nemo_gather(const float* ye, float* tx, const float* rx, int* late, int mark, const int* marks, const int* slot, const int* step, const int* ready, const float* miss, const float* norm, float* y, uint32_t* p, int t, float eps, void* s) {
    gather_k<<<t, LAT / 8, beside(gather_k, LAT / 8, t), AT(s)>>>(ye, (int4*) tx, (const int4*) rx, late, mark, marks, slot, step, ready, miss, norm, y, p, t, eps);
    return (int) cudaGetLastError();
}
// `next`: the n <= 2 inputs that are read next
int nemo_xwrite(float* h, const float* part, float* tx, const float* rx, int* late, int mark, const float* u, const float* keep, const float* wr, const void* next, int n, int t, float eps, const int* gate, const int* step, int call,
                void* s) {
    if (n < 0 || n > 2) return (int) cudaErrorInvalidValue;
    const Next a = n > 0 ? ((const Next*) next)[0] : Next{}, b = n > 1 ? ((const Next*) next)[1] : Next{};
#define XW(N) xwrite_k<N><<<t, 384, beside(xwrite_k<N>, 384, t), AT(s)>>>(h, part, (int4*) tx, (const int4*) rx, late, mark, u, keep, wr, a, b, t, eps, Gate{gate, step, call})
    n == 0 ? XW(0) : n == 1 ? XW(1) : XW(2);
#undef XW
    return (int) cudaGetLastError();
}
int nemo_embed(const int* tok, const uint16_t* table, float* y, int copies, int t, void* s) {
    embed_k<<<t, 256, 0, AT(s)>>>(tok, table, y, copies);
    return (int) cudaGetLastError();
}
int nemo_open(int* gate, const int* step, int call, void* s) {
    open_k<<<1, 1, 0, AT(s)>>>(gate, step, call);
    return (int) cudaGetLastError();
}
int nemo_xadd(float* r, const float* part, float* tx, const float* rx, int* late, const int* marks, const float* u, int first, int t, const int* gate, const int* step, int call, void* s) {
    // a block a row, so that 16 rows leave SMs without one: a block of 1,024 threads finds no place beside a waiting one, and what is launched behind it does not start before it (NM151)
    xadd_k<<<t, 384, beside(xadd_k, 384, t), AT(s)>>>(r, part, (int4*) tx, (const int4*) rx, late, marks, u, first, Gate{gate, step, call});
    return (int) cudaGetLastError();
}
// y [t][n], the first n of a card's `half` rows of the head: tokens card * common .. for the first `common` of them, then 2 common + card * (half - common) .. ;
// part [t][64][4]
int nemo_best(const float* y, int n, const int* tokens, const int* names, int extra, float* part, float* tx, float* rx, int* late, int* tok, int* out, float* prob, float* list, const int* tag,
              int t, void* s) {
    if (n % BP || (list && (t > 1 || n > 65536))) return (int) cudaErrorInvalidValue;
    best_k<<<dim3(BP, t), 256, 0, AT(s)>>>(y, n, (float4*) part, (float4*) list, tag);
    best_merge_k<<<t, BP, beside(best_merge_k, BP, t), AT(s)>>>((const float4*) part, tokens, names, extra, tx, rx, late, tok, out, prob);
    return (int) cudaGetLastError();
}
}
