// The recurrence over a chunk on the tensor cores (NM85), eight tokens at a time. A token decays a head's state S [64 rows][128], moves its answers to three keys towards values and asks it
// a query. Over a group of eight tokens every row of S goes through the same matrices, which `gdp_in_k` and `gdp_sol_k` prepare for all groups at once: with
//     e = values - decayed answers of S before the group to its 24 keys,    S <- keep S + (e T) K,    answers to the queries = decayed answers of S to them + e W.
// The vectors are BF16 values, so f16 holds them exactly; S, e and T go in two f16 parts (22 bits), the sums are f32.
// A group's 32 vectors are numbered token * 4 + (key 0..2 or 3: the query). Per group and head: their products [32][32] (then T and W in their place), and
#include <cuda_fp16.h>
#include <cstdint>
#include "cc.cuh"
#include "in8.cuh"

namespace {
constexpr int DK = 128, DV = 64, HH = 3, GT = 8, GV = 4 * GT, SEG = 64;   // tokens and vectors of a group; tokens a block of `gdp_in_k` goes through
constexpr int G_AUX = GV * GV, G_FAC = G_AUX + GV, G_KEEP = G_FAC + GV, GRAM = G_KEEP + GV;   // keep and gates a token, then decays by vector; the vectors' factors; keep over all
constexpr float LOW = 1.f / 2048.f, ONE = 16384.f, SQ = 0.08838834764831845f;   // a low part's unit; what 1 is in T and W as f16; 1 / sqrt(DK)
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
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// c [16 rows][8 columns] += a [16][8] b [8][8]; lane 4 g + q: a = (g, 2 q ..), (g + 8, 2 q ..); b = (2 q .., g); c = (g, 2 q), (g, 2 q + 1), (g + 8, 2 q), (g + 8, 2 q + 1)
__device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
#if TC
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
#endif
}
// The rows of `u` before each segment, as they are before `gdp_in_k` writes over them, into save [segment][3][c]; the bank's row 0 gets the last three of all.
__global__ void __launch_bounds__(256) gdp_save_k(const float* __restrict__ u, int ld, float* bank, const int* __restrict__ step, float* __restrict__ save, int c, int t) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= c) return;
    const float* st = bank + (size_t) step[2] * 3 * c;
    const float was[3] = {st[i], st[c + i], st[2 * c + i]};
#pragma unroll
    for (int j = 0; j < 3; ++j) save[(size_t) j * c + i] = was[j];
    for (int s = 1; s * SEG < t; ++s)
#pragma unroll
        for (int j = 0; j < 3; ++j) save[(size_t) (3 * s + j) * c + i] = u[(size_t) (s * SEG - 3 + j) * ld + i];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int r = t - 3 + j;
        bank[j * c + i] = r < 0 ? was[3 + r] : u[(size_t) r * ld + i];
    }
}
// One head, SEG tokens: convolution, SiLU, the vectors as f16 in both orders the products want, and their products among themselves. The vectors take the place of the head's queries and keys
// in `u` (rounded up to whole groups), 128 words each: [part of 32 columns][q][4] pairs of columns, then the group's pairs of vectors [column][q][4].
// Warps 0-3 hold the query and the three keys of the tokens (a lane four of their 128 values), warps 4 and 5 the values and the gates.
__global__ void __launch_bounds__(192) gdp_in_k(float* __restrict__ u, int ld, const float* __restrict__ w, const float* __restrict__ save, const float* __restrict__ al, const float* __restrict__ be,
                                                const float* __restrict__ aw, const float* __restrict__ dt, float* __restrict__ gram, int nh, int t) {
    __shared__ uint32_t sh[GV][64];   // [vector][part][q][4]
    __shared__ float fac[GV];
    const int h = blockIdx.x, s = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31, c = nh * (DK + HH * DK + HH * DV);
    const int wide = threadIdx.x - 128;   // of the values' 48 lanes of four
    const bool value = wid >= 4, idle = value && wide >= 48;
    const int col = value ? 4 * nh * DK + (wide / 16) * nh * DV + h * DV + (wide % 16) * 4 : (wid * nh + h) * DK + lane * 4;
    const int j = value ? 0 : (wid + 3) & 3;   // the query comes after the keys
    float4 k[4], p[3];
    if (!idle) {
        const float4* q = (const float4*) (w + 4 * (size_t) col);
#pragma unroll
        for (int i = 0; i < 4; ++i) k[i] = q[i];
#pragma unroll
        for (int i = 0; i < 3; ++i) p[i] = *(const float4*) (save + (size_t) (3 * s + i) * c + col);
    }
    // where a lane's two pairs of columns go: [part][q][4]
    const int w0 = 2 * lane, at0 = (w0 & 48) + (w0 & 3) * 4 + ((w0 >> 2) & 3), at1 = at0 + 4;
    for (int g = 0; g < SEG / GT; ++g) {
        const int r0 = s * SEG + g * GT, n = min(GT, t - r0);
        if (n <= 0) break;
        float* out = gram + ((size_t) (r0 / GT) * nh + h) * GRAM;
        uint32_t* vec = (uint32_t*) u + (size_t) r0 * ld + h * DK;   // vector f: row f / 4, block (f + 1) % 4 of nh * DK words
        if (!idle) {
            float4 x[GT], raw[GT];
#pragma unroll
            for (int i = 0; i < GT; ++i) raw[i] = *(const float4*) (u + (size_t) (r0 + min(i, n - 1)) * ld + col);
#pragma unroll
            for (int i = 0; i < GT; ++i) {
                float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
                if (i < n) {
                    const float4 v = raw[i];
                    const float a[4] = {fmaf(p[0].x, k[0].x, fmaf(p[1].x, k[0].y, fmaf(p[2].x, k[0].z, v.x * k[0].w))), fmaf(p[0].y, k[1].x, fmaf(p[1].y, k[1].y, fmaf(p[2].y, k[1].z, v.y * k[1].w))),
                                        fmaf(p[0].z, k[2].x, fmaf(p[1].z, k[2].y, fmaf(p[2].z, k[2].z, v.z * k[2].w))), fmaf(p[0].w, k[3].x, fmaf(p[1].w, k[3].y, fmaf(p[2].w, k[3].z, v.w * k[3].w)))};
                    y = make_float4(bf(a[0] * sigm(a[0])), bf(a[1] * sigm(a[1])), bf(a[2] * sigm(a[2])), bf(a[3] * sigm(a[3])));
                    p[0] = p[1], p[1] = p[2], p[2] = v;
                }
                x[i] = y;
            }
#pragma unroll
            for (int i = 0; i < GT; ++i) {
                if (value) {
                    if (i < n) *(float4*) (u + (size_t) (r0 + i) * ld + col) = x[i];
                    continue;
                }
                const float q = wsum(x[i].x * x[i].x + x[i].y * x[i].y + x[i].z * x[i].z + x[i].w * x[i].w) + 1e-6f;
                const float up = pow2(14 - (((int) (__float_as_uint(q) >> 23) - 127) >> 1));   // no value is above sqrt(q), so none above 2^15 now
                const uint32_t a = two(x[i].x * up, x[i].y * up), b = two(x[i].z * up, x[i].w * up);
                const int f = 4 * i + j;
                sh[f][at0] = a, sh[f][at1] = b;
                uint32_t* o = vec + (size_t) i * ld + wid * nh * DK;   // over the lane's own warp's inputs: nobody else has yet to read them
                o[at0] = a, o[at1] = b;
                if (lane == 0) fac[f] = rsqrtf(q) * pow2(((((int) (__float_as_uint(q) >> 23) - 127) >> 1)) - 14);
            }
        } else if (wide - 48 < GT) {
            const int i = wide - 48;
            float4 o = make_float4(1.f, 0.f, 0.f, 0.f);
            if (i < n) {
                const float* b = be + (size_t) (r0 + i) * ld + h;
                const float a = al[(size_t) (r0 + i) * ld + h] + dt[h], sp = a > 0.f ? a + log1pf(__expf(-a)) : log1pf(__expf(a));
                o = make_float4(expf(aw[h] * sp), sigm(b[0]), sigm(b[nh]), sigm(b[2 * nh]));
            }
            ((float4*) (out + G_AUX))[i] = o;
        }
        __syncthreads();
        if (wid < 4) {
            const int gg = lane >> 2, q = lane & 3;
            // products of vectors 16 a + (0..15) and 8 b + (0..7), two b a warp
            const int a = 16 * (wid & 1) + gg, b = 16 * (wid >> 1) + gg;
            float m0[4] = {}, m1[4] = {};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint4 a0 = *(const uint4*) &sh[a][16 * e + 4 * q], a1 = *(const uint4*) &sh[a + 8][16 * e + 4 * q], b0 = *(const uint4*) &sh[b][16 * e + 4 * q], b1 = *(const uint4*) &sh[b + 8][16 * e + 4 * q];
                mma(m0, a0.x, a1.x, b0.x), mma(m0, a0.y, a1.y, b0.y), mma(m0, a0.z, a1.z, b0.z), mma(m0, a0.w, a1.w, b0.w);
                mma(m1, a0.x, a1.x, b1.x), mma(m1, a0.y, a1.y, b1.y), mma(m1, a0.z, a1.z, b1.z), mma(m1, a0.w, a1.w, b1.w);
            }
            const int at = 16 * (wid >> 1) + 2 * q;
            const float fa = fac[a], fb = fac[a + 8], c0 = fac[at], c1 = fac[at + 1], d0 = fac[at + 8], d1 = fac[at + 9];
            *(float2*) (out + a * GV + at) = make_float2(m0[0] * fa * c0, m0[1] * fa * c1), *(float2*) (out + (a + 8) * GV + at) = make_float2(m0[2] * fb * c0, m0[3] * fb * c1);
            *(float2*) (out + a * GV + at + 8) = make_float2(m1[0] * fa * d0, m1[1] * fa * d1), *(float2*) (out + (a + 8) * GV + at + 8) = make_float2(m1[2] * fb * d0, m1[3] * fb * d1);
            if (wid == 0) out[G_FAC + lane] = fac[lane];
            // pairs of vectors by column: pair 4 e + warp of columns 4 lane .. 4 lane + 3
            uint32_t r[4][4];
            const int w1 = 2 * lane, p0 = (w1 & 48) + (w1 & 3) * 4 + ((w1 >> 2) & 3);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int f = 8 * e + 2 * wid;
                const uint32_t x0 = sh[f][p0], x1 = sh[f][p0 + 4], y0 = sh[f + 1][p0], y1 = sh[f + 1][p0 + 4];
                r[0][e] = (x0 & 0xffffu) | (y0 << 16), r[1][e] = (x0 >> 16) | (y0 & 0xffff0000u), r[2][e] = (x1 & 0xffffu) | (y1 << 16), r[3][e] = (x1 >> 16) | (y1 & 0xffff0000u);
            }
            // column -> [column / 4]: vector slot, in its second half [column % 4][q][4]
            uint32_t* o = vec + (size_t) (lane / 4) * ld + (lane % 4) * nh * DK + 64;
#pragma unroll
            for (int i = 0; i < 4; ++i) *(uint4*) (o + 16 * i + 4 * wid) = make_uint4(r[i][0], r[i][1], r[i][2], r[i][3]);
        }
        __syncthreads();
    }
}
// T and W of a group in place of its products: a lane follows one vector's e = 1 through the group (queries have none). Entries are at most 1: a token's updates only ever shorten a row.
// [32 vectors out][q][high, low][4]: pairs (8 p + 2 q, + 1) of e. Then decays times factors by vector, the keys' factors, and the group's keep.
__global__ void __launch_bounds__(32) gdp_sol_k(float* __restrict__ gram, int nh) {
    float* g = gram + ((size_t) blockIdx.y * nh + blockIdx.x) * GRAM;
    const int l = threadIdx.x;
    const float fac = g[G_FAC + l];
    float c[GT][3], o[GV], dec[GT], keep = 1.f;
#pragma unroll
    for (int i = 0; i < GT; ++i) {
        const float4 z = ((const float4*) (g + G_AUX))[i];
        const float b[3] = {z.y, z.z, z.w};
        dec[i] = keep = keep * z.x;
#pragma unroll
        for (int k = 0; k < i; ++k) c[k][0] *= z.x, c[k][1] *= z.x, c[k][2] *= z.x;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4* r = (const float4*) (g + (4 * i + j) * GV);
            float v = 0.f;
#pragma unroll
            for (int k = 0; k <= i; ++k) {
                if (k == i && j == 0) break;
                const float4 y = r[k];
                if (k < i || j > 0) v = fmaf(c[k][0], y.x, v);
                if (k < i || j > 1) v = fmaf(c[k][1], y.y, v);
                if (k < i || j > 2) v = fmaf(c[k][2], y.z, v);
            }
            if (j < 3) c[i][j] = ((l == 4 * i + j ? 1.f : 0.f) - v) * b[j];
            else o[4 * i + 3] = v;
        }
    }
#pragma unroll
    for (int i = 0; i < GT; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j) o[4 * i + j] = c[i][j];
    __syncthreads();
    // lanes 2 k and 2 k + 1 make a word; the even one writes the high parts, the odd one the low
    const bool on = (l & 3) != 3;
#pragma unroll
    for (int f = 0; f < GV; ++f) {
        const float v = on ? o[f] * ONE : 0.f;
        const __half a = __float2half_rn(v), b = __float2half_rn((v - __half2float(a)) / LOW);
        const uint32_t mine = (uint32_t) __half_as_ushort(a) | (uint32_t) __half_as_ushort(b) << 16, other = __shfl_xor_sync(0xffffffffu, mine, 1);
        const uint32_t word = l & 1 ? (other >> 16) | (mine & 0xffff0000u) : (mine & 0xffffu) | (other << 16);
        ((uint32_t*) g)[f * GV + ((l >> 1) & 3) * 8 + (l & 1) * 4 + (l >> 3)] = word;
    }
    float d = 0.f;
#pragma unroll
    for (int i = 0; i < GT; ++i) if ((l >> 2) == i) d = dec[i];
    g[G_AUX + l] = d * fac, g[G_FAC + l] = on ? fac : 0.f;
    if (l == 0) g[G_KEEP] = keep;
}
// largest magnitude in a warp as an exponent: values times 2^(14 - e) are below 2^15
__device__ __forceinline__ int top(uint32_t m) {
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, i));
    return m ? max((int) (m >> 23) - 127, -100) : 14;
}
// tiles [16 rows][8] as left operands in two parts; what a sum over them has to be multiplied with
__device__ __forceinline__ float parts(const float (&s)[4][4], uint32_t (&hi)[4][2], uint32_t (&low)[4][2]) {
    uint32_t m = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) m = max(m, __float_as_uint(s[i / 4][i % 4]) & 0x7fffffffu);
    const int e = top(m);
    const float p = pow2(14 - e);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float x = s[i][2 * j] * p, y = s[i][2 * j + 1] * p;
            const __half a = __float2half_rn(x), b = __float2half_rn(y);
            hi[i][j] = (uint32_t) __half_as_ushort(a) | (uint32_t) __half_as_ushort(b) << 16;
            low[i][j] = two((x - __half2float(a)) / LOW, (y - __half2float(b)) / LOW);
        }
    return pow2(e - 14);
}
// A head's state, 16 rows a block, a warp 32 of their 128 columns as four tiles [16 rows][8 columns]
__global__ void __launch_bounds__(128) gdp_run_k(const float* __restrict__ u, int ld, const float* __restrict__ gram, float* __restrict__ bank, const int* __restrict__ step, float* __restrict__ o, int nh, int t) {
    __shared__ float4 part[4][4][32], es[4][32];
    const int h = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, q = l & 3, row = 16 * blockIdx.y + g;
    const size_t at0 = (size_t) h * DV * DK, size = (size_t) nh * DV * DK;
    float s[4][4];   // (row, 2 q), (row, 2 q + 1), (row + 8, 2 q), (row + 8, 2 q + 1)
    {
        const float* p = bank + step[2] * size + at0 + 32 * w + 2 * q;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float2 a = *(const float2*) (p + row * DK + 8 * c), b = *(const float2*) (p + (row + 8) * DK + 8 * c);
            s[c][0] = a.x, s[c][1] = a.y, s[c][2] = b.x, s[c][3] = b.y;
        }
    }
    const int f0 = 8 * w + 2 * q;   // the lane's two vectors out
    const bool asks = q & 1;        // the second is a query
    struct Group { uint4 ans[4], upd[4], hi, low; float2 dec, fac; float keep, v[4]; };
    const uint32_t* vec = (const uint32_t*) u + h * DK;
    const float* val = u + 4 * nh * DK + h * DV + row;
    auto fetch = [&](int r0, Group& a) {
        const uint32_t* x = vec + (size_t) r0 * ld;
        const float* gr = gram + ((size_t) (r0 / GT) * nh + h) * GRAM;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int f = 8 * i + g, c = 32 * w + 8 * i + g;
            a.ans[i] = *(const uint4*) (x + (size_t) (f / 4) * ld + ((f + 1) % 4) * nh * DK + 16 * w + 4 * q);
            a.upd[i] = *(const uint4*) (x + (size_t) (c / 16) * ld + (c / 4 % 4) * nh * DK + 64 + 16 * (c % 4) + 4 * q);
        }
        const uint32_t* tw = (const uint32_t*) gr + (8 * w + g) * GV + 8 * q;
        a.hi = *(const uint4*) tw, a.low = *(const uint4*) (tw + 4);
        a.dec = *(const float2*) (gr + G_AUX + f0), a.fac = *(const float2*) (gr + G_FAC + f0), a.keep = gr[G_KEEP];
        const int r = r0 + f0 / 4;
        const float* v = val + (size_t) min(r, t - 1) * ld + (f0 % 4) * nh * DV;
        const bool on = r < t;
        a.v[0] = on ? v[0] : 0.f, a.v[2] = on ? v[8] : 0.f;
        a.v[1] = on && !asks ? v[asks ? 0 : nh * DV] : 0.f, a.v[3] = on && !asks ? v[asks ? 8 : nh * DV + 8] : 0.f;
    };
    Group a, b;
    fetch(0, a);
    for (int r0 = 0; r0 < t; r0 += GT) {
        if (r0 + GT < t) fetch(r0 + GT, b);
        uint32_t hi[4][2], low[4][2];
        float back = parts(s, hi, low);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float x[4] = {}, y[4] = {};
            const uint32_t v[4] = {a.ans[i].x, a.ans[i].y, a.ans[i].z, a.ans[i].w};
#pragma unroll
            for (int c = 0; c < 4; ++c) mma(x, hi[c][0], hi[c][1], v[c]), mma(y, low[c][0], low[c][1], v[c]);
            part[i][w][l] = make_float4(fmaf(y[0], LOW, x[0]) * back, fmaf(y[1], LOW, x[1]) * back, fmaf(y[2], LOW, x[2]) * back, fmaf(y[3], LOW, x[3]) * back);
        }
        __syncthreads();
        const float4 p0 = part[w][0][l], p1 = part[w][1][l], p2 = part[w][2][l], p3 = part[w][3][l];
        const float own[4] = {(p0.x + p1.x + (p2.x + p3.x)) * a.dec.x, (p0.y + p1.y + (p2.y + p3.y)) * a.dec.y, (p0.z + p1.z + (p2.z + p3.z)) * a.dec.x, (p0.w + p1.w + (p2.w + p3.w)) * a.dec.y};
        es[w][l] = make_float4(a.v[0] - own[0], asks ? 0.f : a.v[1] - own[1], a.v[2] - own[2], asks ? 0.f : a.v[3] - own[3]);
        __syncthreads();
        float e[4][4];
        auto all = [&]() {
#pragma unroll
            for (int i = 0; i < 4; ++i) { const float4 v = es[i][l]; e[i][0] = v.x, e[i][1] = v.y, e[i][2] = v.z, e[i][3] = v.w; }
        };
        all();
        back = parts(e, hi, low) / ONE;
        float x[4] = {}, y[4] = {};
        const uint32_t th[4] = {a.hi.x, a.hi.y, a.hi.z, a.hi.w}, tl[4] = {a.low.x, a.low.y, a.low.z, a.low.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) mma(x, hi[i][0], hi[i][1], th[i]), mma(y, low[i][0], low[i][1], th[i]), mma(y, hi[i][0], hi[i][1], tl[i]);
        const float c[4] = {fmaf(y[0], LOW, x[0]) * back, fmaf(y[1], LOW, x[1]) * back, fmaf(y[2], LOW, x[2]) * back, fmaf(y[3], LOW, x[3]) * back};
        __syncthreads();
        es[w][l] = make_float4(c[0] * a.fac.x, c[1] * a.fac.y, c[2] * a.fac.x, c[3] * a.fac.y);
        if (asks && r0 + f0 / 4 < t) {
            float* z = o + (size_t) (r0 + f0 / 4) * nh * DV + h * DV + row;
            z[0] = bf((own[1] + c[1]) * SQ), z[8] = bf((own[3] + c[3]) * SQ);
        }
        __syncthreads();
        all();
        back = parts(e, hi, low);
        const float into = a.keep / back;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float y[4] = {};
            const uint32_t v[4] = {a.upd[i].x, a.upd[i].y, a.upd[i].z, a.upd[i].w};
#pragma unroll
            for (int c = 0; c < 4; ++c) mma(y, low[c][0], low[c][1], v[c]);
#pragma unroll
            for (int j = 0; j < 4; ++j) y[j] = fmaf(s[i][j], into, y[j] * LOW);
#pragma unroll
            for (int c = 0; c < 4; ++c) mma(y, hi[c][0], hi[c][1], v[c]);
#pragma unroll
            for (int j = 0; j < 4; ++j) s[i][j] = y[j] * back;
        }
        a = b;
        __syncthreads();
    }
    float* p = bank + at0 + 32 * w + 2 * q;
#pragma unroll
    for (int c = 0; c < 4; ++c) *(float2*) (p + row * DK + 8 * c) = make_float2(s[c][0], s[c][1]), *(float2*) (p + (row + 8) * DK + 8 * c) = make_float2(s[c][2], s[c][3]);
}
int blocks(int n, int per) { return (n + per - 1) / per; }
}  // namespace

extern "C" {
int nemo_gdp_norm(float* o, const float* gate, int ld, const float* norm, int nh, int t, float eps, void* s);   // nemo.cu
// As `nemo_gdp_chunk`, for cards with tensor cores. `u` has room for whole groups of eight rows; tmp: `GdpTmp` in src/nemo.rs.
int nemo_gdp_tc(float* u, int ld, const float* conv, float* cbank, const float* alpha, const float* beta, const float* a, const float* dt, float* sbank, const int* step, const float* gate,
                const float* norm, float* tmp, float* o, int nh, int t, float eps, void* s) {
    const int c = nh * (DK + HH * DK + HH * DV), n = blocks(t, GT);
    float* save = tmp + (size_t) n * nh * GRAM;
    gdp_save_k<<<blocks(c, 256), 256, 0, AT(s)>>>(u, ld, cbank, step, save, c, t);
    gdp_in_k<<<dim3(nh, blocks(t, SEG)), 192, 0, AT(s)>>>(u, ld, conv, save, alpha, beta, a, dt, tmp, nh, t);
    gdp_sol_k<<<dim3(nh, n), 32, 0, AT(s)>>>(tmp, nh);
    gdp_run_k<<<dim3(nh, DV / 16), 128, 0, AT(s)>>>(u, ld, tmp, sbank, step, o, nh, t);
    return nemo_gdp_norm(o, gate, ld, norm, nh, t, eps, s);
}
}
