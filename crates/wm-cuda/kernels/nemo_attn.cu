// Attention over the chosen keys for a run of a prompt chunk on the tensor cores (NM89). Neighbouring rows choose mostly the same keys, so a block takes four of them with their 8 heads, 32
// queries, over the union of their choices (`attn_list_k`), 64 keys at a time, in two products: scores = keys x queries, sums = values x weights. Keys and values go from the caches straight into
// registers, each for all 32 queries; queries and weights lie in shared memory. What a row did not choose has weight 0.
//
// The weights are exp(score - ref) with a reference that follows a query's largest score so far: when one is larger by more than 1, the sums are scaled down to it. A weight is two f16
// (22 bits), so the sums are as good as f32's.
#include <cuda_fp16.h>
#include <cstdint>
#include "cc.cuh"
#include "in8.cuh"

namespace {
#define AT(s) (cudaStream_t) (s)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
#define TC 1
#else
#define TC 0
#endif
constexpr int AD = 256, NH = 8, ROW = NH * AD;   // width of a key, heads, a row's results
constexpr int ROWS = 4, K = 2048, KEYS = 64;     // rows of a block, keys a row chooses, keys at a time
__device__ __forceinline__ float bf(float x) {
    const uint32_t b = __float_as_uint(x);
    return __uint_as_float((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
}
__device__ __forceinline__ uint32_t two(float a, float b) { return (uint32_t) __half_as_ushort(__float2half_rn(a)) | (uint32_t) __half_as_ushort(__float2half_rn(b)) << 16; }
// where a product's rows keep columns c, c + 1 of row t (nemo_chunk.cu)
__device__ __forceinline__ size_t xat(int t, int c, int k) { return (((size_t) (t / 8) * (k / 32) + c / 32) * 32 + t % 8 * 4 + c % 8 / 2) * 4 + c % 32 / 8; }
// c [16 rows][8 columns] += a [16][8] b [8][8]; lane 4 g + q: a = (g, 2 q ..), (g + 8, 2 q ..); b = (2 q .., g); c = (g, 2 q), (g, 2 q + 1), (g + 8, 2 q), (g + 8, 2 q + 1)
__device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
#if TC
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
#endif
}
// two BF16 values as f16 times 2^s, b = (127 - 15 - s) << 7 in both halves; what is too small for f16 becomes 0
__device__ __forceinline__ uint32_t bf2h(uint32_t w, uint32_t b) {
    constexpr uint32_t H = 0x80008000u;
    const uint32_t r = (w | H) - b, g = r & H;
    return ((r & (g - (g >> 15))) << 3) | (w & H);
}
__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// The positions that a block's rows chose, in order: list [t / 4][4 K], position | rows << 24, nu of them. sel [t][K]: a row's choice in any order; a row that sees no more than K positions has all.
constexpr int SPAN = 32768;   // positions at a time, four bits each
__global__ void __launch_bounds__(256) attn_list_k(const int* __restrict__ sel, uint32_t* __restrict__ list, int* __restrict__ nu, int pos, int t) {
    __shared__ uint32_t has[SPAN / 8];
    __shared__ int cnt[8];
    constexpr int W = SPAN / 8 / 256;
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, row0 = blockIdx.x * ROWS, last = pos + min(t, row0 + ROWS);
    int p[ROWS][K / 256];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int n = row0 + r < t ? pos + row0 + r + 1 : 0;
#pragma unroll
        for (int i = 0; i < K / 256; ++i) {
            const int j = i * 256 + id;
            p[r][i] = j >= n ? -1 : n <= K ? j : sel[(size_t) (row0 + r) * K + j];
        }
    }
    auto some = [](uint32_t w) { return (w | w >> 1 | w >> 2 | w >> 3) & 0x11111111u; };
    uint32_t* out = list + (size_t) blockIdx.x * ROWS * K;
    int base = 0;
    for (int lo = 0; lo < last; lo += SPAN) {
        for (int i = id; i < SPAN / 8; i += 256) has[i] = 0;
        __syncthreads();
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int i = 0; i < K / 256; ++i) {
                const uint32_t x = (uint32_t) (p[r][i] - lo);
                if (x < SPAN) atomicOr(&has[x >> 3], 1u << (4 * (x & 7) + r));
            }
        __syncthreads();
        uint32_t w[W];
        int c = 0;
#pragma unroll
        for (int i = 0; i < W; ++i) w[i] = has[id * W + i], c += __popc(some(w[i]));
        int o = c;
#pragma unroll
        for (int l = 1; l < 32; l <<= 1) { const int v = __shfl_up_sync(0xffffffffu, o, l); if (lane >= l) o += v; }
        if (lane == 31) cnt[wid] = o;
        __syncthreads();
        o += base - c;
#pragma unroll
        for (int i = 0; i < 8; ++i) { if (i < wid) o += cnt[i]; base += cnt[i]; }
#pragma unroll
        for (int i = 0; i < W; ++i)
            for (uint32_t u = some(w[i]); u; u &= u - 1) {
                const int b = __ffs(u) - 1;
                out[o++] = (uint32_t) (lo + (id * W + i) * 8 + (b >> 2)) | (w[i] >> b & 15) << 24;
            }
        __syncthreads();
    }
    if (id == 0) nu[blockIdx.x] = base;
}
// q [t][8][256]; keys, vals [position][256] BF16; o, oex: rows of 2048 values as `rows_k` leaves them, up to a multiple of 8.
__global__ void __launch_bounds__(128) attn_run_k(const float* __restrict__ q, const uint16_t* __restrict__ keys, const uint16_t* __restrict__ vals, const uint32_t* __restrict__ list, const int* __restrict__ nu,
                                                  uint32_t* __restrict__ o, int* __restrict__ oex, int t, uint32_t kb, uint32_t vb, float ks) {
#if TC
    __shared__ uint4 qs[32][32];          // queries: [step][lane], a component a row
    __shared__ uint4 ws[2][KEYS / 8][32]; // weights, upper and lower parts: [8 keys][lane], a component a row
    __shared__ uint32_t at[2][KEYS];      // the batch's keys
    __shared__ float qe[32], mx[4][32];
    constexpr int KG = KEYS / 32;         // keys of a lane group in a batch: g + 8 k of the warp's
    const int id = threadIdx.x, wid = id >> 5, lane = id & 31, g = lane >> 2, c4 = lane & 3, row0 = blockIdx.x * ROWS;
    const uint32_t* own = list + (size_t) blockIdx.x * ROWS * K;
    const int n = nu[blockIdx.x], batches = (n + KEYS - 1) / KEYS;
    // Row `wid`, query g. Step i of the scores multiplies dimensions 32 (i / 4) + 8 c4 + 2 (i % 4) and the one behind: so four lanes read 64 bytes of a key together.
    {
        float4 v[16] = {};
        float m = 0.f;
        if (row0 + wid < t) {
            const float4* x = (const float4*) (q + (size_t) (row0 + wid) * ROW + g * AD + 8 * c4);
#pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = x[i / 2 * 8 + i % 2];
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) m = fmaxf(m, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1)), m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        const int e = m > 0.f ? (int) (__float_as_uint(m) >> 23) - 127 : 0;
        const float f = pow2(14 - e);
#pragma unroll
        for (int i = 0; i < 16; ++i) ((uint32_t*) &qs[2 * i][lane])[wid] = two(v[i].x * f, v[i].y * f), ((uint32_t*) &qs[2 * i + 1][lane])[wid] = two(v[i].z * f, v[i].w * f);
        if (c4 == 0) qe[8 * wid + g] = pow2(e - 14) * ks;
    }
    auto place = [&](int b) {
        if (id < KEYS) at[b & 1][id] = b * KEYS + id < n ? own[b * KEYS + id] : 0;
    };
    place(0);
    __syncthreads();
    float d[4][4][4] = {};   // [two dimensions 64 wid + 8 g + 2 i ..][row]: dimension by queries 2 c4 and 2 c4 + 1
    float ref[4][2], sum[4][2] = {}, qf[4][2];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int i = 0; i < 2; ++i) ref[r][i] = -INFINITY, qf[r][i] = qe[8 * r + 2 * c4 + i];
    for (int b = 0; b < batches; ++b) {
        // scores of keys 8 (KG wid + k) + g with all queries
        float s[KG / 2][4][4] = {};
        uint32_t who[KG];
        const uint4* p[KG];
#pragma unroll
        for (int k = 0; k < KG; ++k) who[k] = at[b & 1][8 * (KG * wid + k) + g], p[k] = (const uint4*) (keys + (size_t) (who[k] & 0xffffffu) * AD) + c4;
        uint4 x[KG], y[KG];
#pragma unroll
        for (int k = 0; k < KG; ++k) x[k] = p[k][0];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < 7)
#pragma unroll
                for (int k = 0; k < KG; ++k) y[k] = p[k][4 * (j + 1)];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint4 qq = qs[4 * j + m][lane];
#pragma unroll
                for (int k = 0; k < KG; k += 2) {
                    const uint32_t a0 = bf2h(word(x[k], m), kb), a1 = bf2h(word(x[k + 1], m), kb);
#pragma unroll
                    for (int r = 0; r < 4; ++r) mma(s[k >> 1][r], a0, a1, word(qq, r));
                }
            }
#pragma unroll
            for (int k = 0; k < KG; ++k) x[k] = y[k];
        }
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float m = -INFINITY;
#pragma unroll
                for (int k = 0; k < KG; ++k) {
                    float& v = s[k >> 1][r][2 * (k & 1) + i];
                    v = who[k] >> (24 + r) & 1 ? v * qf[r][i] : -INFINITY, m = fmaxf(m, v);
                }
#pragma unroll
                for (int l = 16; l > 2; l >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, l));
                if (g == 0) mx[wid][8 * r + 2 * c4 + i] = m;
            }
        __syncthreads();
        place(b + 1);   // no warp is at the sums of the batch before any more, which used this place
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float m = mx[0][8 * r + 2 * c4 + i];
#pragma unroll
                for (int w = 1; w < 4; ++w) m = fmaxf(m, mx[w][8 * r + 2 * c4 + i]);
                if (m > ref[r][i] + 1.f) {
                    const float f = expf(ref[r][i] - m);
#pragma unroll
                    for (int k = 0; k < 4; ++k) d[k][r][i] *= f, d[k][r][2 + i] *= f;
                    sum[r][i] *= f, ref[r][i] = m;
                }
                // weights as f16 times 2^14 and what that leaves, where the lanes that take them find them: query by lane, two keys
#pragma unroll
                for (int k = 0; k < KG; ++k) {
                    const float v = s[k >> 1][r][2 * (k & 1) + i], w = v > -INFINITY ? expf(v - ref[r][i]) * 16384.f : 0.f;
                    const __half hi = __float2half_rn(w);
                    sum[r][i] += w;
                    const int key = 8 * (KG * wid + k) + g, to = ((key >> 3) * 32 + 4 * (2 * c4 + i) + (key & 7) / 2) * 8 + 2 * r + (key & 1);
                    ((uint16_t*) ws[0])[to] = __half_as_ushort(hi);
                    ((uint16_t*) ws[1])[to] = __half_as_ushort(__float2half_rn(w - __half2float(hi)));
                }
            }
        __syncthreads();
        // sums: dimensions 64 wid + 8 g .. + 7 of keys 2 c4, 2 c4 + 1 of each eight
        auto ask = [&](int i, uint4 (&z)[2]) {
#pragma unroll
            for (int k = 0; k < 2; ++k) z[k] = ((const uint4*) (vals + (size_t) (at[b & 1][8 * i + 2 * c4 + k] & 0xffffffu) * AD + 64 * wid))[g];
        };
        uint4 z[2], z1[2];
        ask(0, z);
#pragma unroll 4
        for (int i = 0; i < KEYS / 8; ++i) {
            if (i + 1 < KEYS / 8) ask(i + 1, z1);
            const uint4 w[2] = {ws[0][i][lane], ws[1][i][lane]};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t a = word(z[0], k), c = word(z[1], k), a0 = bf2h(__byte_perm(a, c, 0x5410), vb), a1 = bf2h(__byte_perm(a, c, 0x7632), vb);
#pragma unroll
                for (int l = 0; l < 2; ++l)
#pragma unroll
                    for (int r = 0; r < 4; ++r) mma(d[k][r], a0, a1, word(w[l], r));
            }
            z[0] = z1[0], z[1] = z1[1];
        }
    }
    // the weights' sums over all keys, then BF16 results with a row's exponent
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int l = 16; l > 2; l >>= 1) sum[r][i] += __shfl_xor_sync(0xffffffffu, sum[r][i], l);
        }
    __syncthreads();
    if (g == 0)
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int i = 0; i < 2; ++i) mx[wid][8 * r + 2 * c4 + i] = sum[r][i];
    __syncthreads();
    uint32_t top[4] = {};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float w = 0.f;
#pragma unroll
            for (int l = 0; l < 4; ++l) w += mx[l][8 * r + 2 * c4 + i];
            const float f = w > 0.f ? 1.f / w : 0.f;   // the scale of the values is a power of two: it goes into the row's exponent
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                d[k][r][i] = bf(d[k][r][i] * f), d[k][r][2 + i] = bf(d[k][r][2 + i] * f);
                top[r] = max(top[r], max(__float_as_uint(d[k][r][i]) & 0x7fffffffu, __float_as_uint(d[k][r][2 + i]) & 0x7fffffffu));
            }
        }
#pragma unroll
        for (int l = 16; l > 0; l >>= 1) top[r] = max(top[r], __shfl_xor_sync(0xffffffffu, top[r], l));
    }
    __syncthreads();
    if (lane < 4) ((uint32_t*) mx[wid])[lane] = lane == 0 ? top[0] : lane == 1 ? top[1] : lane == 2 ? top[2] : top[3];
    __syncthreads();
    const int ve = 112 - (int) (vb >> 23);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t m = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) m = max(m, ((const uint32_t*) mx[l])[r]);
        const int e = m ? (int) (m >> 23) - 127 : 14;
        const float f = pow2(14 - e);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int k = 0; k < 4; ++k) o[xat(row0 + r, (2 * c4 + i) * AD + 64 * wid + 8 * g + 2 * k, ROW)] = two(d[k][r][i] * f, d[k][r][2 + i] * f);
        if (id == 0) oex[row0 + r] = m ? e - 14 - ve : 0;
    }
#endif
}
// `attn_run_k` in f32 for cards without tensor cores (UR5K-52): a block has two of the four rows of a list, 16 queries, and takes 256 of its keys at a time. A warp has the 8 queries of one row, for
// the scores 64 keys, for the sums half of the keys and half of the columns; queries and weights are read by all its lanes at one address, 8 or 16 multiply-adds a load.
// WHOLE (UR5K-68): the two are the halves of one row's 16 heads, q [t][16][256], the list its own choice `sel`: nothing is read or multiplied for another row. o, oex: first all rows' lower halves.
constexpr int SK = 256, SR = 2;   // keys at a time, rows
__device__ __forceinline__ float upper(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ float lower(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float4 four(uint32_t a, uint32_t b) { return make_float4(lower(a), upper(a), lower(b), upper(b)); }
template <bool WHOLE>
__global__ void __launch_bounds__(256, 2) attn_soft_k(const float* __restrict__ q, const uint16_t* __restrict__ keys, const uint16_t* __restrict__ vals, const uint32_t* __restrict__ list,
                                                      const int* __restrict__ nu, uint32_t* __restrict__ o, int* __restrict__ oex, int pos, int t) {
    __shared__ float4 qs[SR * NH][AD / 4], ws[SR * NH][SK / 4];   // queries; weights
    __shared__ uint32_t at[SK];
    __shared__ float mx[4][SR * NH];
    __shared__ uint32_t top[8][SR];
    const int id = threadIdx.x, wid = id >> 5, lane = id & 31, qh = wid & 1, row0 = blockIdx.x * SR, bit = 24 + (WHOLE ? 0 : row0 & (ROWS - 1)) + qh;
    const int whole = blockIdx.x, seen = whole < t ? pos + whole + 1 : 0, n = WHOLE ? min(seen, K) : nu[row0 / ROWS];
    const uint32_t* own = list + (size_t) (WHOLE ? whole : row0 / ROWS * ROWS) * K;
    auto entry = [&](int i) { return i >= n ? 0u : WHOLE ? (seen <= K ? (uint32_t) i : own[i]) | 3u << 24 : own[i]; };
#pragma unroll
    for (int i = 0; i < SR * NH * AD / 4 / 256; ++i) {
        const int j = 256 * i + id, r = row0 + j / (ROW / 4);
        ((float4*) qs)[j] = r < (WHOLE ? 2 * t : t) ? ((const float4*) q)[(size_t) row0 * (ROW / 4) + j] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    at[id] = entry(id);
    __syncthreads();
    float d[NH][4] = {}, ref[NH], sum[NH] = {};   // sums of columns 128 (wid / 2 % 2) + 4 lane ..
#pragma unroll
    for (int i = 0; i < NH; ++i) ref[i] = -INFINITY;
    for (int b = 0; b < n; b += SK) {
        float s[2][NH] = {};
        uint32_t who[2];
        const uint4* p[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) who[j] = at[64 * (wid >> 1) + 32 * j + lane], p[j] = (const uint4*) (keys + (size_t) (who[j] & 0xffffffu) * AD);
        uint4 x[2] = {p[0][0], p[1][0]}, y[2];
#pragma unroll 4
        for (int e = 0; e < AD / 8; ++e) {
            if (e + 1 < AD / 8) y[0] = p[0][e + 1], y[1] = p[1][e + 1];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float4 k[2] = {h ? four(x[0].z, x[0].w) : four(x[0].x, x[0].y), h ? four(x[1].z, x[1].w) : four(x[1].x, x[1].y)};
#pragma unroll
                for (int i = 0; i < NH; ++i) {
                    const float4 v = qs[qh * NH + i][2 * e + h];
#pragma unroll
                    for (int j = 0; j < 2; ++j) s[j][i] = fmaf(k[j].x, v.x, fmaf(k[j].y, v.y, fmaf(k[j].z, v.z, fmaf(k[j].w, v.w, s[j][i]))));
                }
            }
            x[0] = y[0], x[1] = y[1];
        }
#pragma unroll
        for (int i = 0; i < NH; ++i) {
            float m = -INFINITY;
#pragma unroll
            for (int j = 0; j < 2; ++j) s[j][i] = who[j] >> bit & 1 ? s[j][i] * 0.0625f : -INFINITY, m = fmaxf(m, s[j][i]);
#pragma unroll
            for (int l = 16; l > 0; l >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, l));
            if (lane == i) mx[wid >> 1][qh * NH + i] = m;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < NH; ++i) {
            const float m = fmaxf(fmaxf(mx[0][qh * NH + i], mx[1][qh * NH + i]), fmaxf(mx[2][qh * NH + i], mx[3][qh * NH + i]));
            if (m > ref[i] + 1.f) {
                const float f = expf(ref[i] - m);
#pragma unroll
                for (int j = 0; j < 4; ++j) d[i][j] *= f;
                sum[i] *= f, ref[i] = m;
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float w = s[j][i] > -INFINITY ? expf(s[j][i] - ref[i]) : 0.f;
                sum[i] += w, ((float*) ws[qh * NH + i])[64 * (wid >> 1) + 32 * j + lane] = w;
            }
        }
        __syncthreads();
        // keys 128 (wid / 4) .. of the batch
        const int k0 = 128 * (wid >> 2), here = min(n - b - k0, 128);
        auto value = [&](int k) { return *(const uint2*) (vals + (size_t) (at[k0 + k] & 0xffffffu) * AD + 128 * (wid >> 1 & 1) + 4 * lane); };
#pragma unroll 2
        for (int k = 0; k < 128; k += 4) {
            if (k >= here) break;
            uint2 u[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) u[j] = value(k + j);
            const float4 v[4] = {four(u[0].x, u[0].y), four(u[1].x, u[1].y), four(u[2].x, u[2].y), four(u[3].x, u[3].y)};
#pragma unroll
            for (int i = 0; i < NH; ++i) {
                const float4 w = ws[qh * NH + i][(k0 + k) / 4];
                const float f[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) d[i][0] = fmaf(v[j].x, f[j], d[i][0]), d[i][1] = fmaf(v[j].y, f[j], d[i][1]), d[i][2] = fmaf(v[j].z, f[j], d[i][2]), d[i][3] = fmaf(v[j].w, f[j], d[i][3]);
            }
        }
        __syncthreads();
        at[id] = entry(b + SK + id);
        __syncthreads();
    }
    // both halves of the keys together, and the weights' sums over all of them
#pragma unroll
    for (int i = 0; i < NH; ++i) {
#pragma unroll
        for (int l = 16; l > 0; l >>= 1) sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], l);
        if (lane == i) mx[wid >> 1][qh * NH + i] = sum[i];
        if (wid >= 4) ws[qh * NH + i][32 * (wid >> 1 & 1) + lane] = make_float4(d[i][0], d[i][1], d[i][2], d[i][3]);
    }
    __syncthreads();
    uint32_t m = 0;
    if (wid < 4)
#pragma unroll
        for (int i = 0; i < NH; ++i) {
            const int j = qh * NH + i;
            const float w = mx[0][j] + mx[1][j] + mx[2][j] + mx[3][j], f = w > 0.f ? 1.f / w : 0.f;
            const float4 v = ws[j][32 * (wid >> 1) + lane];
            d[i][0] = bf((d[i][0] + v.x) * f), d[i][1] = bf((d[i][1] + v.y) * f), d[i][2] = bf((d[i][2] + v.z) * f), d[i][3] = bf((d[i][3] + v.w) * f);
#pragma unroll
            for (int l = 0; l < 4; ++l) m = max(m, __float_as_uint(d[i][l]) & 0x7fffffffu);
        }
#pragma unroll
    for (int l = 16; l > 0; l >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, l));
    if (lane == 0) top[wid >> 1][qh] = m;
    __syncthreads();
    if (wid >= 4) return;
    m = max(top[0][qh], top[1][qh]);
    const int e = m ? (int) (m >> 23) - 127 : 14, row = WHOLE ? whole : row0 + qh;
    const float f = pow2(14 - e);
    if (WHOLE && qh) o += (size_t) (t + 7) / 8 * 8 * (ROW / 2), oex += (t + 7) / 8 * 8;
#pragma unroll
    for (int i = 0; i < NH; ++i)
#pragma unroll
        for (int l = 0; l < 2; ++l) o[xat(row, i * AD + 128 * (wid >> 1) + 4 * lane + 2 * l, ROW)] = two(d[i][2 * l] * f, d[i][2 * l + 1] * f);
    if (lane == 0 && wid < 2) oex[row] = m ? e - 14 : 0;
}
int blocks(int n, int per) { return (n + per - 1) / per; }
}  // namespace

extern "C" {
int nemo_soft();
// Rows at positions pos ..: list [t rounded up to 8][K], nu [the same / 4]: working memory.
int nemo_attn_run(const float* q, const uint16_t* keys, const uint16_t* vals, const int* sel, uint32_t* list, int* nu, uint32_t* o, int* oex, int pos, int t, int k, int ke, int ve, void* s) {
    if (t < 1 || pos < 0 || pos + t > 1 << 24 || k != K || ke < -30 || ke > 60 || ve < -30 || ve > 60) return (int) cudaErrorInvalidValue;
    auto both = [](int e) { return (uint32_t) (127 - 15 - e) << 7 | (uint32_t) (127 - 15 - e) << 23; };
    const int n = blocks(t, 8) * 8 / ROWS;
    attn_list_k<<<n, 256, 0, AT(s)>>>(sel, list, nu, pos, t);
    if (nemo_soft()) attn_soft_k<false><<<n * (ROWS / SR), 256, 0, AT(s)>>>(q, keys, vals, list, nu, o, oex, pos, t);
    else attn_run_k<<<n, 128, 0, AT(s)>>>(q, keys, vals, list, nu, o, oex, t, both(ke), both(ve), ldexpf(0.0625f, -ke));
    return (int) cudaGetLastError();
}
// all 16 heads of rows at positions pos ..; only without tensor cores
int nemo_attn_rows(const float* q, const uint16_t* keys, const uint16_t* vals, const int* sel, uint32_t* o, int* oex, int pos, int t, void* s) {
    if (t < 1 || pos < 0 || pos + t > 1 << 24) return (int) cudaErrorInvalidValue;
    attn_soft_k<true><<<blocks(t, 8) * 8, 256, 0, AT(s)>>>(q, keys, vals, (const uint32_t*) sel, nullptr, o, oex, pos, t);
    return (int) cudaGetLastError();
}
}
