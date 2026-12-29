// DSA's choice of keys on the tensor cores (NM93): for every row its K best of all keys up to its own, by a weighted sum of the positive parts of IH products.
//
// No score is kept. SAMPLE of a row's, spread evenly, give two bounds (`bound_k`): 5 standard deviations either way, the K-th best lies between them. `seen_k` goes through all keys: those above the
// upper bound are chosen and take a bit each, those between go to the row's list with their score. `pick_k` counts the bits, takes what is missing from the list and writes the positions in order.
// Where the bounds fail or the list is full `redo_k` does the row by itself. Equal scores: the earlier position first.
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>
#include "cc.cuh"

namespace {
#define AT(s) (cudaStream_t) (s)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
#define TC 1
#else
#define TC 0
#endif
constexpr int IH = 4, ID = 128, K = 2048;
__host__ __device__ inline int blocks(int n, int b) { return (n + b - 1) / b; }
__device__ __forceinline__ float pow2(int e) { return __uint_as_float((uint32_t) (e + 127) << 23); }
// c [16 queries][8 keys] += a [16][8] b [8][8]; lane 4 g + q: a = (g, 2 q ..), (g + 8, 2 q ..); b = (2 q .., g); c = (g, 2 q), (g, 2 q + 1), (g + 8, 2 q), (g + 8, 2 q + 1)
__device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
#if TC
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
#endif
}
// two BF16 values to f16 times 2^KS; below 2^-(14 + KS) they become 0; the caller vouches for |v| < 2^(16 - KS)
constexpr int KS = 11;
__device__ __forceinline__ uint32_t keys2(uint32_t w) {
    constexpr uint32_t H = 0x80008000u, B = (uint32_t) (127 - 15 - KS) << 7;
    const uint32_t r = (w | H) - (B | B << 16), g = r & H;
    return ((r & (g - (g >> 15))) << 3) | (w & H);
}
// a float's bits as an unsigned key in the same order (-0 counts as 0)
__device__ __forceinline__ uint32_t okey(float x) {
    const uint32_t b = __float_as_uint(x + 0.f);
    return b ^ ((uint32_t) ((int32_t) b >> 31) | 0x80000000u);
}
// Keys and queries hold BF16 values, which fit f16 once scaled: the sums are of exact products. A product does not care about the order of its columns: lane 4 g + q takes columns
// 32 q .. 32 q + 31, two of them a step, so it reads whole uint4s. Eight rows (g) with two of their queries are the 16 queries of a product, so a lane gets the parts of its row's scores for its keys.
// q [rows][IH][128] to f16, each query by its power of two: o[row / 8][queries 0, 1 or 2, 3][two steps][lane], for both steps the two queries' columns 32 q + 2 step, + 1
__global__ void __launch_bounds__(128) queries_k(const float* __restrict__ q, uint32_t* __restrict__ o, int* __restrict__ ex) {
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
    const int s = (l & 31) >> 1;
    o[(((size_t) (r / IH >> 3) * 16 + (r % IH >> 1) * 8 + (s >> 1)) * 32 + (r / IH & 7) * 4 + (l >> 5)) * 4 + 2 * (s & 1) + (r & 1)] = h;
    if (l == 0) ex[r] = e - 14;
}
// What the choice of t rows leaves behind on the way
struct Way {
    float4* lim;      // [rows]: chosen above x, looked at above y; the list's classes are (score - z) w
    int *cnt, *ok;    // [rows]: entries of the list, whether the row is done
    uint4* bits;      // [set][panels][8 rows]: a panel is 16 keys; word 2 b + j, bit 4 g + q: row g takes key 8 b + 2 q + j
    float* samp;      // [rows][sample]
    uint2* list;      // [rows][cap]: position, score; where the sample was
    int panels, sample, cap;
    uint32_t* flat;   // instead of `bits`, from `seen_soft_k`: [rows][blocks of 128 keys][4], a bit a key; else null
};
// All keys, 16 a warp at a time, against a set of 8 P rows. SAMPLES: only the sample's, whose scores it keeps. The grid's y is the set; a block goes through `turns` panels a warp.
template <int P, bool SAMPLES>
__global__ void __launch_bounds__(512, 1) seen_k(const uint4* __restrict__ q, const int* __restrict__ ex, const float* __restrict__ w, const uint16_t* __restrict__ keys, Way v, const int* __restrict__ at, int t, int turns) {
#if TC
    __shared__ uint4 qs[2 * P][8][32];
    __shared__ float4 ws[8 * P];   // a row's factors
    __shared__ float2 ls[8 * P];   // and bounds
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, g = lane >> 2, c4 = lane & 3, r0 = blockIdx.y * 8 * P, pos = *at + r0, n = SAMPLES ? v.sample : pos + min(t - r0, 8 * P);
    if (blockIdx.x * turns * 256 >= n) return;
    q += (size_t) blockIdx.y * (2 * P * 256);
    for (int i = id; i < 2 * P * 256; i += 512) ((uint4*) qs)[i] = q[i];
    if (id < 8 * P) {
        const int r = r0 + id;
        const float f = 0.044194173824159216f;
        auto by = [&](int h) { return r < t ? w[r * IH + h] * f * pow2(ex[r * IH + h] - KS) : 0.f; };
        ws[id] = make_float4(by(0), by(1), by(2), by(3)), ls[id] = SAMPLES || r >= t ? make_float2(INFINITY, INFINITY) : make_float2(v.lim[r].x, v.lim[r].y);
    }
    __syncthreads();
    auto where = [&](int i) { return SAMPLES ? (int) ((2u * i + 1) * (uint32_t) (pos + 1) / (2u * v.sample)) : i; };
    int panel = blockIdx.x * turns * 16 + wid;
    uint4 u[2][4];
    auto fetch = [&](int panel) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const uint4* a = (const uint4*) (keys + (size_t) where(panel * 16 + 8 * b + g) * ID + c4 * 32);
#pragma unroll
            for (int s = 0; s < 4; ++s) u[b][s] = a[s];
        }
    };
    if (panel * 16 >= n) return;
    fetch(panel);
    const uint32_t under[4] = {(1u << c4) - 1, (16u << c4) - 1, (256u << c4) - 1, (4096u << c4) - 1};
#pragma unroll 1
    for (int turn = 0; turn < turns; ++turn) {
        const int k0 = panel * 16;
        float c[2 * P][2][4] = {};
#pragma unroll
        for (int s = 0; s < 8; ++s) {   // two steps
            const uint4 a = u[0][s >> 1], b = u[1][s >> 1];
            const uint32_t y[2][2] = {{keys2(s & 1 ? a.z : a.x), keys2(s & 1 ? a.w : a.y)}, {keys2(s & 1 ? b.z : b.x), keys2(s & 1 ? b.w : b.y)}};
#pragma unroll
            for (int m = 0; m < 2 * P; ++m) {
                const uint4 x = qs[m][s][lane];
                mma(c[m][0], x.x, x.y, y[0][0]), mma(c[m][1], x.x, x.y, y[1][0]), mma(c[m][0], x.z, x.w, y[0][1]), mma(c[m][1], x.z, x.w, y[1][1]);
            }
        }
        float x[P][2][2];   // rows 8 p + g, keys k0 + 8 b + 2 q + j
#pragma unroll
        for (int p = 0; p < P; ++p) {
            const float4 f = ws[8 * p + g];
#pragma unroll
            for (int b = 0; b < 2; ++b)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float d = f.x * fmaxf(c[2 * p][b][j], 0.f) + f.y * fmaxf(c[2 * p][b][2 + j], 0.f), e = f.z * fmaxf(c[2 * p + 1][b][j], 0.f) + f.w * fmaxf(c[2 * p + 1][b][2 + j], 0.f);
                    x[p][b][j] = d + e;
                }
        }
        const bool more = turn + 1 < turns && k0 + 256 < n;
        if (more) fetch(panel + 16);
        if (SAMPLES) {
#pragma unroll
            for (int p = 0; p < P; ++p)
                if (r0 + 8 * p + g < t) {
                    float* o = v.samp + (size_t) (r0 + 8 * p + g) * v.sample + k0 + 2 * c4;
                    *(float2*) o = make_float2(x[p][0][0], x[p][0][1]), *(float2*) (o + 8) = make_float2(x[p][1][0], x[p][1][1]);
                }
        } else {
            if (k0 + 16 > pos)   // not every row sees all these keys
#pragma unroll
                for (int i = 0; i < 4 * P; ++i)
                    if (k0 + 4 * (i & 2) + 2 * c4 + (i & 1) > pos + 8 * (i >> 2) + g) x[i >> 2][i >> 1 & 1][i & 1] = -INFINITY;
            uint32_t mine[P];   // of row 8 p + g: a bit for each key between the bounds
            uint4* to = v.bits + ((size_t) blockIdx.y * v.panels + panel) * P;
#pragma unroll
            for (int p = 0; p < P; ++p) {
                const float2 l = ls[8 * p + g];
                uint32_t in[4], part[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float s = x[p][i >> 1][i & 1];
                    const bool is = s > l.x;
                    in[i] = __ballot_sync(0xffffffffu, is), part[i] = __ballot_sync(0xffffffffu, s > l.y && !is);
                }
                if (lane == 0) to[p] = make_uint4(in[0], in[1], in[2], in[3]);
                mine[p] = (part[0] >> 4 * g & 15u) | (part[1] >> 4 * g & 15u) << 4 | (part[2] >> 4 * g & 15u) << 8 | (part[3] >> 4 * g & 15u) << 12;
            }
            // one atomic a row, the panel's 8 P rows at once
            int o = 0;
            if (c4 < P) {
                const int k = __popc(c4 == 0 ? mine[0] : c4 == 1 ? mine[1 % P] : c4 == 2 ? mine[2 % P] : mine[3 % P]);
                if (k) o = atomicAdd(v.cnt + r0 + 8 * c4 + g, k);
            }
#pragma unroll
            for (int p = 0; p < P; ++p) {
                const int first = __shfl_sync(0xffffffffu, o, (lane & ~3) + p);
                if (first + __popc(mine[p]) > v.cap) continue;
                uint2* list = v.list + (size_t) (r0 + 8 * p + g) * v.cap + first;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    if (mine[p] >> (4 * i + c4) & 1u) list[__popc(mine[p] & under[i])] = make_uint2(k0 + 4 * (i & 2) + 2 * c4 + (i & 1), __float_as_uint(x[p][i >> 1][i & 1]));
            }
        }
        if (!more) break;
        panel += 16;
    }
#endif
}
// `seen_k` in f32 for cards without tensor cores (UR5K-51): a warp has four rows, its lanes four of 128 keys each. Keys and queries come 16 columns at a time, so all lanes read a query's
// at one address and every load feeds 16 multiply-adds; the next ones are asked for while these are multiplied. The grid's y: sets of 32 rows; a block goes through `turns` times 128 keys.
__device__ __forceinline__ float upper(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ float lower(uint32_t w) { return __uint_as_float(w << 16); }
template <bool SAMPLES>
__global__ void __launch_bounds__(256, 2) seen_soft_k(const float* __restrict__ q, const float* __restrict__ w, const uint16_t* __restrict__ keys, Way v, const int* __restrict__ at, int t, int turns) {
    __shared__ float4 qs[2][128][4], ks[2][4][4][32];   // [turn][query][4 columns]; [turn][32 keys][4 columns][lane]
    __shared__ float4 ws[32];
    __shared__ float2 ls[32];
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, r0 = blockIdx.y * 32, pos = *at + r0, n = SAMPLES ? v.sample : pos + min(t - r0, 32), first = blockIdx.x * turns * 128;
    if (first >= n) return;
    if (id < 32) {
        const int r = r0 + id;
        const float f = 0.044194173824159216f;
        ws[id] = r < t ? make_float4(w[r * IH] * f, w[r * IH + 1] * f, w[r * IH + 2] * f, w[r * IH + 3] * f) : make_float4(0.f, 0.f, 0.f, 0.f);
        ls[id] = SAMPLES || r >= t ? make_float2(INFINITY, INFINITY) : make_float2(v.lim[r].x, v.lim[r].y);
    }
    auto where = [&](int i) { return SAMPLES ? (int) ((2u * i + 1) * (uint32_t) (pos + 1) / (2u * v.sample)) : i; };
    const int c128 = id & 127, half = id >> 7, steps = min(turns, blocks(n - first, 128)) * 8;
    const bool row = r0 + (c128 >> 2) < t;
    const float4* qp = (const float4*) (q + ((size_t) r0 * IH + c128) * ID) + 2 * half;
    uint4 kv;
    float4 qv[2];
    auto ask = [&](int s) {
        const int i = first + (s >> 3) * 128 + c128;
        kv = i < n ? *(const uint4*) (keys + (size_t) where(i) * ID + 16 * (s & 7) + 8 * half) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int i = 0; i < 2; ++i) qv[i] = row ? qp[4 * (s & 7) + i] : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    auto give = [&](int b) {
        ks[b][c128 >> 5][2 * half][lane] = make_float4(lower(kv.x), upper(kv.x), lower(kv.y), upper(kv.y));
        ks[b][c128 >> 5][2 * half + 1][lane] = make_float4(lower(kv.z), upper(kv.z), lower(kv.w), upper(kv.w));
        qs[b][c128][2 * half] = qv[0], qs[b][c128][2 * half + 1] = qv[1];
    };
    float c[4][16] = {};   // [key][query]
    ask(0), give(0);
    __syncthreads();
    for (int s = 0; s < steps; ++s) {
        const int b = s & 1;
        if (s + 1 < steps) ask(s + 1);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float4 k[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) k[j] = ks[b][j][e][lane];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float4 x = qs[b][16 * wid + i][e];
#pragma unroll
                for (int j = 0; j < 4; ++j) c[j][i] = fmaf(k[j].x, x.x, c[j][i]);
#pragma unroll
                for (int j = 0; j < 4; ++j) c[j][i] = fmaf(k[j].y, x.y, c[j][i]);
#pragma unroll
                for (int j = 0; j < 4; ++j) c[j][i] = fmaf(k[j].z, x.z, c[j][i]);
#pragma unroll
                for (int j = 0; j < 4; ++j) c[j][i] = fmaf(k[j].w, x.w, c[j][i]);
            }
        }
        if ((s & 7) == 7) {
            const int k0 = first + (s >> 3) * 128;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = 4 * wid + p;
                const float4 f = ws[r];
                float x[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    x[j] = f.x * fmaxf(c[j][4 * p], 0.f) + f.y * fmaxf(c[j][4 * p + 1], 0.f) + (f.z * fmaxf(c[j][4 * p + 2], 0.f) + f.w * fmaxf(c[j][4 * p + 3], 0.f));
#pragma unroll
                    for (int h = 0; h < 4; ++h) c[j][4 * p + h] = 0.f;
                }
                if (r0 + r >= t) continue;
                if (SAMPLES) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) v.samp[(size_t) (r0 + r) * v.sample + k0 + 32 * j + lane] = x[j];
                    continue;
                }
                const float2 l = ls[r];
                uint32_t in[4], part[4];
                int m = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const bool sees = k0 + 32 * j + lane <= pos + r, is = sees && x[j] > l.x;
                    in[j] = __ballot_sync(0xffffffffu, is), part[j] = __ballot_sync(0xffffffffu, sees && !is && x[j] > l.y), m += __popc(part[j]);
                }
                if (lane == 0) ((uint4*) v.flat)[(size_t) (r0 + r) * blocks(v.panels, 8) + k0 / 128] = make_uint4(in[0], in[1], in[2], in[3]);
                int o = lane == 0 && m ? atomicAdd(v.cnt + r0 + r, m) : 0;
                o = __shfl_sync(0xffffffffu, o, 0);
                if (o + m > v.cap) continue;
                uint2* list = v.list + (size_t) (r0 + r) * v.cap;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (part[j] >> lane & 1u) list[o + __popc(part[j] & ((1u << lane) - 1))] = make_uint2(k0 + 32 * j + lane, __float_as_uint(x[j]));
                    o += __popc(part[j]);
                }
            }
        }
        if (s + 1 < steps) give(b ^ 1);
        __syncthreads();
    }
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
// Row blockIdx.x's bounds, from the ranks 5 standard deviations before and behind the place where the K-th best of all is to be expected in the sample
constexpr int SC = 4096;
__global__ void __launch_bounds__(512, 1) bound_k(Way v, const int* __restrict__ at) {
    __shared__ uint32_t hist[SC], sum[32];
    __shared__ float lo[16], hi[16];
    const int t = blockIdx.x, id = threadIdx.x, lane = id & 31, wid = id >> 5, n = *at + t + 1, S = v.sample;
    const float* s = v.samp + (size_t) t * S;
    if (n <= K) { if (id == 0) v.lim[t] = make_float4(INFINITY, INFINITY, 0.f, 0.f), v.cnt[t] = 0, v.ok[t] = 1; return; }
    float a = INFINITY, z = -INFINITY;
    for (int i = id; i < S; i += 512) a = fminf(a, s[i]), z = fmaxf(z, s[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fminf(a, __shfl_xor_sync(0xffffffffu, a, o)), z = fmaxf(z, __shfl_xor_sync(0xffffffffu, z, o));
    if (lane == 0) lo[wid] = a, hi[wid] = z;
#pragma unroll
    for (int i = 0; i < SC / 512; ++i) hist[id + 512 * i] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 16; ++i) a = fminf(a, lo[i]), z = fmaxf(z, hi[i]);
    const float f = z > a ? (SC - 1) / (z - a) : 0.f;
    for (int i = id; i < S; i += 512) atomicAdd(&hist[min((int) ((s[i] - a) * f), SC - 1)], 1u);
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
    if (wid < 2) {   // warp 0: the lower bound, warp 1: the upper one
        const float share = (float) K / n, e = S * share, d = 5.f * sqrtf(e * (1.f - share)) + 3.f;
        int r = wid ? (int) (e - d) : (int) (e + d) + 1;
        const bool open = wid ? r < 1 : r > S;
        r = min(max(r, 1), S);
        const int k = reach(sum, 1, r), c = k * 128 + reach(hist + k * 128, 4, r);
        const float b = f > 0.f ? a + (c + wid) / f : a;
        if (lane == 0) lo[wid] = open ? (wid ? INFINITY : -INFINITY) : wid ? b : b - fabsf(b) * 1e-6f - 1e-30f;
    }
    __syncthreads();
    if (id == 0) {
        const float x = lo[1], y = lo[0], from = y > a ? y : a, to = x < z ? x : z;
        v.lim[t] = make_float4(x, y, from, to > from ? 1022.f / (to - from) : 0.f), v.cnt[t] = 0, v.ok[t] = 0;
    }
}
// The positions whose bits are set, in order, by a block of 256 threads
__device__ __forceinline__ void in_order(const uint32_t* has, int* cnt, int words, int* __restrict__ out) {
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5;
    // a run of positions a warp
    const int run = (words + 255) / 256 * 32, a = min(words, wid * run), z = min(words, a + run);
    int mine = 0;
    for (int i = a + lane; i < z; i += 32) mine += __popc(has[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mine += __shfl_xor_sync(0xffffffffu, mine, o);
    __syncthreads();
    if (lane == 0) cnt[wid] = mine;
    __syncthreads();
    int o = 0;
#pragma unroll
    for (int i = 0; i < 7; ++i) o += i < wid ? cnt[i] : 0;
    for (int i = a; i < z; i += 32) {
        uint32_t w = i + lane < z ? has[i + lane] : 0u;
        const int p = __popc(w);
        int q = p;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, q, d);
            if (lane >= d) q += u;
        }
        for (int j = o + q - p; w; w &= w - 1) out[j++] = (i + lane) * 32 + __ffs(w) - 1;
        o += __shfl_sync(0xffffffffu, q, 31);
    }
}
// Row blockIdx.x's choice from its bits and its list. WORDS * 32: more positions than it sees
template <int WORDS>
__global__ void __launch_bounds__(256) pick_k(Way v, int P, int* __restrict__ sel, const int* __restrict__ at) {
    constexpr int HC = 1024;   // classes of the list's scores, from below 0 to above
    __shared__ uint32_t has[WORDS], hist[HC];   // later the scores and positions of the class that is split
    __shared__ int cnt[8], some, cut, left;
    const int t = blockIdx.x, n = *at + t + 1, id = threadIdx.x, lane = id & 31, wid = id >> 5, words = (n + 31) / 32, panels = (n + 15) / 16;
    int* out = sel + (size_t) t * K;
    if (n <= K) {
        for (int i = id; i < n; i += 256) out[i] = i;
        return;
    }
    const float4 lim = v.lim[t];
    const int m = v.cnt[t];
    const uint2* list = v.list + (size_t) t * v.cap;
    {
        const uint4* b = v.bits + (size_t) (t / (8 * P)) * v.panels * P + (t % (8 * P) >> 3);
        const uint32_t* flat = v.flat + (size_t) t * blocks(v.panels, 8) * 4;
        const int sh = 4 * (t & 7);
        auto keys = [&](int panel) {   // bit k: the panel's key k
            const uint4 x = b[(size_t) panel * P];
            auto wide = [](uint32_t x) { x = (x | x << 2) & 0x3333u; return (x | x << 1) & 0x5555u; };
            return wide((x.x >> sh & 15u) | (x.z >> sh & 15u) << 8) | wide((x.y >> sh & 15u) | (x.w >> sh & 15u) << 8) << 1;
        };
        int c = 0;
        for (int i = id; i < words; i += 256) {
            const uint32_t x = v.flat ? flat[i] : keys(2 * i) | (2 * i + 1 < panels ? keys(2 * i + 1) << 16 : 0u);
            has[i] = x, c += __popc(x);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
        if (lane == 0) cnt[wid] = c;
        if (id == 0) some = 0;
#pragma unroll
        for (int i = 0; i < HC / 256; ++i) hist[id + 256 * i] = 0;
    }
    __syncthreads();
    int r = K;
#pragma unroll
    for (int i = 0; i < 8; ++i) r -= cnt[i];
    if (r < 0 || r > m || m > v.cap) return;   // `redo_k`
    auto cls = [&](uint32_t s) { return min(max((int) ((__uint_as_float(s) - lim.z) * lim.w) + 1, 0), HC - 1); };
    if (r > 0) {
        for (int i = id; i < m; i += 256) atomicAdd(&hist[cls(list[i].y)], 1u);
        __syncthreads();
        if (wid == 0) {
            int q = r;
            const int c = reach(hist, HC / 32, q);
            if (lane == 0) cut = c, left = q;
        }
        __syncthreads();
        const int c = cut, q = left;
        uint2* mem = (uint2*) hist;
        for (int i = id; i < m; i += 256) {
            const uint2 e = list[i];
            const int k = cls(e.y);
            if (k > c) atomicOr(&has[e.x >> 5], 1u << (e.x & 31));
            else if (k == c) { const int o = atomicAdd(&some, 1); if (o < HC / 2) mem[o] = e; }
        }
        __syncthreads();
        const int own = some;
        if (own > HC / 2) return;
        for (int j = id; j < own; j += 256) {
            const uint2 e = mem[j];
            const uint32_t a = okey(__uint_as_float(e.y));
            int before = 0;
            for (int i = 0; i < own; ++i) {
                const uint32_t b = okey(__uint_as_float(mem[i].y));
                before += b > a || (b == a && mem[i].x < e.x);
            }
            if (before < q) atomicOr(&has[e.x >> 5], 1u << (e.x & 31));
        }
        __syncthreads();
    }
    if (id == 0) v.ok[t] = 1;
    in_order(has, cnt, words, out);
}
// Rows that `pick_k` gave up: the K-th best score digit by digit, all scores anew for each; then those above it and the first of those equal to it
template <bool SOFT>
__global__ void __launch_bounds__(512, 1) redo_k(const uint4* __restrict__ q, const int* __restrict__ ex, const float* __restrict__ w, const uint16_t* __restrict__ keys, Way v, int* __restrict__ sel, const int* __restrict__ at, const float* __restrict__ qf) {
#if !TC
    if (!SOFT) return;
#endif
    __shared__ uint32_t hist[SC];
    __shared__ int over[16], same[16], left;
    __shared__ uint32_t pre;
    const int t = blockIdx.x, n = *at + t + 1, id = threadIdx.x, lane = id & 31, wid = id >> 5, g = lane >> 2, c4 = lane & 3, panels = (n + 15) / 16;
    if (n <= K || v.ok[t]) return;
    __shared__ uint4 qs[2][8][32];
    // SOFT: the row's queries as they are
    if (SOFT) ((float*) qs)[id] = qf[(size_t) t * 512 + id];
    else ((uint4*) qs)[id] = q[(size_t) (t >> 3) * 512 + id];
    const float* wt = w + t * IH;
    const int* et = ex + t * IH;
    float f[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) f[h] = wt[h] * 0.044194173824159216f * (SOFT ? 1.f : pow2(et[h] - KS));
    __syncthreads();
    const bool one = g == (t & 7);
    // scores as numbers, 0: not seen, of positions 16 p + 8 b + 2 q + j in the lanes `one`
    auto scores = [&](int p) {
        const int k0 = p * 16;
        if (SOFT) {   // a lane multiplies half the columns of key lane / 2
            const uint4* a = (const uint4*) (keys + (size_t) (k0 + (lane >> 1)) * ID + 64 * (lane & 1));
            float c[4] = {};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint4 y = a[i];
                const float4 u = make_float4(lower(y.x), upper(y.x), lower(y.y), upper(y.y)), z = make_float4(lower(y.z), upper(y.z), lower(y.w), upper(y.w));
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float4 *x = (const float4*) qs + h * 32 + 16 * (lane & 1) + 2 * i, m = x[0], n = x[1];
                    c[h] = fmaf(u.x, m.x, fmaf(u.y, m.y, fmaf(u.z, m.z, fmaf(u.w, m.w, fmaf(z.x, n.x, fmaf(z.y, n.y, fmaf(z.z, n.z, fmaf(z.w, n.w, c[h]))))))));
                }
            }
#pragma unroll
            for (int h = 0; h < 4; ++h) c[h] += __shfl_xor_sync(0xffffffffu, c[h], 1);
            const uint32_t mine = okey(f[0] * fmaxf(c[0], 0.f) + f[1] * fmaxf(c[1], 0.f) + (f[2] * fmaxf(c[2], 0.f) + f[3] * fmaxf(c[3], 0.f)));
            uint32_t o[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k = 8 * (i >> 1) + 2 * c4 + (i & 1);
                const uint32_t x = __shfl_sync(0xffffffffu, mine, 2 * k);
                o[i] = one && k0 + k < n ? x : 0u;
            }
            return make_uint4(o[0], o[1], o[2], o[3]);
        }
        const uint4 *a0 = (const uint4*) (keys + (size_t) (k0 + g) * ID + c4 * 32), *a1 = (const uint4*) (keys + (size_t) (k0 + g + 8) * ID + c4 * 32);
        float c[2][2][4] = {};
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint4 a = a0[s >> 1], b = a1[s >> 1];
            const uint32_t y[2][2] = {{keys2(s & 1 ? a.z : a.x), keys2(s & 1 ? a.w : a.y)}, {keys2(s & 1 ? b.z : b.x), keys2(s & 1 ? b.w : b.y)}};
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const uint4 x = qs[m][s][lane];
                mma(c[m][0], x.x, x.y, y[0][0]), mma(c[m][1], x.x, x.y, y[1][0]), mma(c[m][0], x.z, x.w, y[0][1]), mma(c[m][1], x.z, x.w, y[1][1]);
            }
        }
        uint32_t o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int b = i >> 1, j = i & 1;
            const float d = f[0] * fmaxf(c[0][b][j], 0.f) + f[1] * fmaxf(c[0][b][2 + j], 0.f), e = f[2] * fmaxf(c[1][b][j], 0.f) + f[3] * fmaxf(c[1][b][2 + j], 0.f);
            o[i] = one && k0 + 8 * b + 2 * c4 + j < n ? okey(d + e) : 0u;
        }
        return make_uint4(o[0], o[1], o[2], o[3]);
    };
    auto of = [](const uint4& s, int i) { return i == 0 ? s.x : i == 1 ? s.y : i == 2 ? s.z : s.w; };
    uint32_t th = 0;
    int r = K;
    for (int d = 0; d < 4; ++d) {   // 12, 8, 8 and 4 bits
        const int sh = d == 0 ? 20 : d == 1 ? 12 : d == 2 ? 4 : 0, size = d == 0 ? 4096 : d == 3 ? 16 : 256;
        const uint32_t up = d == 0 ? 0u : d == 1 ? ~0u << 20 : d == 2 ? ~0u << 12 : ~0u << 4;
        for (int i = id; i < size; i += 512) hist[i] = 0;
        __syncthreads();
        for (int p = wid; p < panels; p += 16) {
            const uint4 s = scores(p);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (of(s, i) && (of(s, i) & up) == th) atomicAdd(&hist[of(s, i) >> sh & (size - 1)], 1u);
        }
        __syncthreads();
        if (id == 0) {
            int b = size - 1;
            while (b > 0 && (int) hist[b] < r) r -= hist[b--];
            pre = th | (uint32_t) b << sh, left = r;
        }
        __syncthreads();
        th = pre, r = left;
        __syncthreads();
    }
    const int run = blocks(panels, 16), a = wid * run, z = min(panels, a + run);
    int o = 0, e = 0;
    for (int p = a; p < z; ++p) {
        const uint4 s = scores(p);
        o += (s.x > th) + (s.y > th) + (s.z > th) + (s.w > th), e += (s.x == th) + (s.y == th) + (s.z == th) + (s.w == th);
    }
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) o += __shfl_xor_sync(0xffffffffu, o, i), e += __shfl_xor_sync(0xffffffffu, e, i);
    if (lane == 0) over[wid] = o, same[wid] = e;
    __syncthreads();
    o = e = 0;
    for (int i = 0; i < wid; ++i) o += over[i], e += same[i];
    for (int p = a; p < z; ++p) {
        const uint4 s = scores(p);
#pragma unroll
        for (int b = 0; b < 2; ++b) {   // eight keys: 2 q + j
            uint32_t more = 0, like = 0;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t k = of(s, 2 * b + j), m = __ballot_sync(0xffffffffu, k > th) >> 4 * (t & 7) & 15u, l = __ballot_sync(0xffffffffu, k == th) >> 4 * (t & 7) & 15u;
                auto wide = [](uint32_t x) { x = (x | x << 2) & 0x33u; return (x | x << 1) & 0x55u; };
                more |= wide(m) << j, like |= wide(l) << j;
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t k = of(s, 2 * b + j), below = (1u << (2 * c4 + j)) - 1;
                const int f = e + __popc(like & below);
                if (one && (k > th || (k == th && f < r))) sel[(size_t) t * K + o + __popc(more & below) + min(f, r)] = 16 * p + 8 * b + 2 * c4 + j;
            }
            o += __popc(more), e += __popc(like);
        }
    }
}
#include "soft_pick.cuh"
}   // namespace
extern "C" {
int nemo_soft();
int nemo_trial();
// Sizes for t rows of at most `bound` keys: eights of rows a set, sets, the sample, the lists' length by how many scores lie between the bounds
static void pick_sizes(int bound, int t, int* p, int* sets, int* sample, int* cap) {
    *p = t <= 8 && !nemo_soft() ? 1 : t <= 16 && !nemo_soft() ? 2 : 4, *sets = blocks(t, 8 * *p);
    *sample = bound >= 12288 ? 4096 : bound >= 6144 ? 2048 : 1024;
    const float share = min(1.f, (float) K / bound), e = *sample * share, d = 10.f * sqrtf(e * (1.f - share)) + 8.f;
    *cap = min(max((int) (1.5f * d / *sample * bound) + 255, 1024) / 256 * 256, 8192);
}
// `soft_pick.cuh`: where everything lies in the scratch, and how many words that takes
constexpr int DEEPEST = 196608;
static size_t byte_way(uint32_t* tmp, int bound, int t, Way* v, Bytes* y, int* sets) {
    int p;
    pick_sizes(bound, t, &p, sets, &v->sample, &v->cap);
    v->cap = min(v->cap + bound / 16384 * 256 + 256, 8192);   // those next to the bounds too
    size_t at = 0;
    auto take = [&](size_t words) { const size_t o = at; at += (words + 3) / 4 * 4; return tmp + o; };
    y->keys = (uint4*) take((size_t) bound * 32), y->q = (uint4*) take((size_t) t * 128), y->rows = (Row4*) take((size_t) t * 8), v->lim = (float4*) take((size_t) t * 4);
    v->flat = take((size_t) t * blocks(bound, 128) * 4), y->tally = (unsigned long long*) take((size_t) t * 2), v->list = (uint2*) take((size_t) t * max(v->sample, 2 * v->cap)), v->samp = (float*) v->list;
    y->one = (float*) take(bound), v->cnt = (int*) take(t), v->ok = (int*) take(t), y->most = (int*) take(1), v->panels = blocks(bound, 16), v->bits = nullptr;
    return at;
}
// words of scratch that `nemo_pick` needs; quick: for the way of `soft_pick.cuh`, of which it takes what `words` allows
size_t nemo_pick_words(int bound, int t, int quick) {
    int p, sets, S, cap;
    pick_sizes(bound, t, &p, &sets, &S, &cap);
    Way v;
    Bytes y;
    const size_t w = (size_t) sets * p * 2048 + (size_t) t * (IH + 4 + 2) + 32 + (size_t) sets * p * (blocks(bound, 16) + (nemo_soft() ? 8 : 0)) * 4 + (size_t) t * max(S, 2 * cap);
    return !quick ? w : nemo_soft() && bound <= DEEPEST ? max(w, byte_way(nullptr, bound, t, &v, &y, &sets)) : ~(size_t) 0;
}
static Way pick_way(uint32_t* tmp, int bound, int t, int most, int* p, int* sets, int** ex) {
    Way v;
    pick_sizes(bound, t, p, sets, &v.sample, &v.cap);
    uint32_t* at = tmp + (size_t) *sets * *p * 2048;
    v.lim = (float4*) at, at += 4 * t, *ex = (int*) at, at += IH * t, v.cnt = (int*) at, at += t, v.ok = (int*) at, at += t;
    v.list = (uint2*) (((uintptr_t) at + 63) & ~(uintptr_t) 63), v.samp = (float*) v.list, v.bits = (uint4*) ((uint32_t*) v.list + (size_t) t * max(v.sample, 2 * v.cap)), v.panels = blocks(bound, 16), v.flat = nemo_soft() ? (uint32_t*) v.bits : nullptr;
    if (most) v.cap = min(most, v.cap);
    return v;
}
// sel [t][K]: the choice of rows pos[0] .. in the order of positions, only the first ones of a row that sees no more than K. q [t][IH][ID], w [t][IH], keys [bound][ID] BF16, bound: rows seen by the last
// row. `most`: 0, or a limit for the lists (tests).
int nemo_pick(const float* q, const float* w, const uint16_t* keys, int* sel, const int* pos, int bound, int t, int most, uint32_t* tmp, size_t words, void* s) {
    if (bound <= K || t < 1 || bound > 262144 || nemo_pick_words(bound, t, 0) > words) return (int) cudaErrorInvalidValue;
    if (nemo_pick_words(bound, t, 1) <= words && nemo_trial() != 1 && !(nemo_trial() & 16)) {
        Way v;
        Bytes y;
        int sets;
        byte_way(tmp, bound, t, &v, &y, &sets);
        if (most) v.cap = min(most, v.cap);
        constexpr int TURNS = 8, FEW = 4;   // times 128 keys that a block takes
        cudaMemsetAsync(y.most, 0, 4, (cudaStream_t) s);
        key_bytes_k<<<blocks(bound, 16), 256, 0, AT(s)>>>((const uint4*) keys, y, bound);
        query_bytes_k<<<t, 64, 0, AT(s)>>>(q, w, y);
        seen4_k<true><<<dim3(blocks(v.sample, 128 * FEW), sets), 256, 0, AT(s)>>>(y, v, pos, t, FEW);
        bound_k<<<t, 512, 0, AT(s)>>>(v, pos);
        seen4_k<false><<<dim3(blocks(bound, 128 * TURNS), sets), 256, 0, AT(s)>>>(y, v, pos, t, TURNS);
        if (bound <= 32768) choose_k<1024><<<t, 256, 0, AT(s)>>>(q, w, keys, y, v, sel, pos);
        else if (bound <= 65536) choose_k<2048><<<t, 256, 0, AT(s)>>>(q, w, keys, y, v, sel, pos);
        else if (bound <= 131072) choose_k<4096><<<t, 256, 0, AT(s)>>>(q, w, keys, y, v, sel, pos);
        else choose_k<DEEPEST / 32><<<t, 256, 0, AT(s)>>>(q, w, keys, y, v, sel, pos);
        redo_k<true><<<t, 512, 0, AT(s)>>>(nullptr, nullptr, w, keys, v, sel, pos, q);
        return (int) cudaGetLastError();
    }
    int p, sets, *ex;
    const Way v = pick_way(tmp, bound, t, most, &p, &sets, &ex);
    const uint4* qh = (const uint4*) tmp;
    const int sms = wm_sms(), turns = max(1, min(8, (int) ((size_t) sets * v.panels / (16 * 6 * sms))));
    if (v.flat) {
        const int turns = max(1, min(8, (int) ((size_t) sets * blocks(bound, 128) / (4 * sms))));
        seen_soft_k<true><<<dim3(blocks(v.sample, 128), sets), 256, 0, AT(s)>>>(q, w, keys, v, pos, t, 1);
        bound_k<<<t, 512, 0, AT(s)>>>(v, pos);
        seen_soft_k<false><<<dim3(blocks(bound, 128 * turns), sets), 256, 0, AT(s)>>>(q, w, keys, v, pos, t, turns);
        p = 0;
    } else queries_k<<<t * IH, 128, 0, AT(s)>>>(q, tmp, ex);
#define P(N) case N: \
        seen_k<N, true><<<dim3(blocks(v.sample, 256), sets), 512, 0, AT(s)>>>(qh, ex, w, keys, v, pos, t, 1); \
        bound_k<<<t, 512, 0, AT(s)>>>(v, pos); \
        seen_k<N, false><<<dim3(blocks(v.panels, 16 * turns), sets), 512, 0, AT(s)>>>(qh, ex, w, keys, v, pos, t, turns); \
        break
    switch (p) { P(1); P(2); P(4); }
#undef P
    p = max(p, 1);
    if (bound <= 32768) pick_k<1024><<<t, 256, 0, AT(s)>>>(v, p, sel, pos);
    else if (bound <= 65536) pick_k<2048><<<t, 256, 0, AT(s)>>>(v, p, sel, pos);
    else if (bound <= 131072) pick_k<4096><<<t, 256, 0, AT(s)>>>(v, p, sel, pos);
    else pick_k<8192><<<t, 256, 0, AT(s)>>>(v, p, sel, pos);
    if (v.flat) redo_k<true><<<t, 512, 0, AT(s)>>>(qh, ex, w, keys, v, sel, pos, q);
    else redo_k<false><<<t, 512, 0, AT(s)>>>(qh, ex, w, keys, v, sel, pos, q);
    return (int) cudaGetLastError();
}
}
