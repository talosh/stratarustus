// UR5K-56: `w1_k` for cards without tensor cores. It was not the products that took the time but waiting for memory: every 32 rows a block read and prepared the same inputs again and asked
// for the weights only then. Here a block has CH times 32 rows, asks for the first weights before its inputs and for the next ones before it multiplies those it has.
// Codes are bytes and inputs 16-bit integers (codes4.cuh); half of 2^-14 of a row's largest input is the most one can be off.
#pragma once
#include "codes4.cuh"
constexpr int CH = 4;
template <int N, class F>
__device__ __forceinline__ void w1_soft_rows(const uint8_t* e, const uint4 (*xs)[LAT / 8], const float* one, const int* to, float* a, int ff, float (*hs)[CH * 32], F convert) {
    const int r0 = blockIdx.x * (32 * CH) + (threadIdx.x >> 3), l = threadIdx.x & 7;
    const uint32_t* w = (const uint32_t*) (e + (size_t) r0 * (LAT / 2)) + l;
    const uint2* ep = (const uint2*) (e + (size_t) ff * (LAT / 2)) + r0;
    uint32_t v[6];
    uint2 next = ep[0];
    auto ask = [&](int u) {   // half of rows 32 (u / 2) ..; a thread takes a word of each pair of blocks, as in `w1_rows`
#pragma unroll
        for (int i = 0; i < 6; ++i) v[i] = w[(u >> 1) * 32 * (LAT / 8) + ((u & 1) * 6 + i) * 8];
        if (!(u & 1)) next = ep[(u >> 1) * 32];
    };
    ask(0);
    convert();
    for (int c = 0; c < CH; ++c) {
        int s[N] = {};
        const uint2 ex = next;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t q[6];
#pragma unroll
            for (int i = 0; i < 6; ++i) q[i] = v[i];
            const uint32_t d = (h ? ex.y : ex.x >> 8) >> 2 * (l >> 2);
            if (2 * c + h + 1 < 2 * CH) ask(2 * c + h + 1);
#pragma unroll
            for (int i = 0; i < 6; ++i) {
                const Tab4 t = tab4(d >> 4 * i & 3u);
                const uint32_t b0 = bytes4(t, q[i]), b1 = bytes4(t, q[i] >> 16);
#pragma unroll
                for (int m = 0; m < N; ++m) {
                    const uint4 z = xs[m][(6 * h + i) * 8 + l];
                    s[m] = dp2hi(z.w, b1, dp2lo(z.z, b1, dp2hi(z.y, b0, dp2lo(z.x, b0, s[m]))));
                }
            }
        }
#pragma unroll
        for (int m = 0; m < N; ++m) {
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s[m] += __shfl_xor_sync(0xffffffffu, s[m], o);
            if (l == 0) a[(size_t) to[m] * ff + r0 + 32 * c] = hs[m][32 * c + (r0 & 31)] = relu2((float) s[m] * one[m] * pow2((int) (ex.x & 255u) - 131), true);
        }
    }
}
__global__ void __launch_bounds__(256) w1_soft_k(bool ahead, const uint8_t* __restrict__ pool, size_t half, const int* __restrict__ slot, const float* __restrict__ x, float* __restrict__ a, int ff, int jobs, const int* __restrict__ step,
                                                 uint4* __restrict__ host, int card, uint32_t call) {
    __shared__ __align__(16) float hs[4][32 * CH];
    __shared__ uint4 xs[4][LAT / 8];   // [row][16 columns of 32][..]: pairs of columns b, b + 16, as a byte of codes has them
    __shared__ float most[4][8];
    const uint32_t of = (uint32_t) slot[jobs + blockIdx.y];   // see `Follow`
    if (of == ~0u) return;
    const int at = slot[of & 255u];
    if (ahead != (at < 0 && blockIdx.y < AHEAD)) return;
    int to[4], n = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if ((of >> (8 * i) & 255u) != 255u) to[n++] = of >> (8 * i) & 255u;
    const int id = threadIdx.x;
    float one[4];
    auto convert = [&]() {
        float v[4][3];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= n) break;
            float big = 0.f;
#pragma unroll
            for (int i = 0; i < 3; ++i) v[m][i] = x[(size_t) (to[m] / TOP) * LAT + id + 256 * i], big = fmaxf(big, fabsf(v[m][i]));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) big = fmaxf(big, __shfl_xor_sync(0xffffffffu, big, o));
            if ((id & 31) == 0) most[m][id >> 5] = big;
        }
        __syncthreads();
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m >= n) break;
            float big = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) big = fmaxf(big, most[m][i]);
            const float f = big > 0.f ? 16383.f / big : 0.f;   // 768 products with at most 96 stay below 2^31
            one[m] = big * (1.f / 16383.f);
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const int c = id + 256 * i;
                ((int16_t*) xs[m])[(c / 32 * 16 + c % 16) * 2 + c / 16 % 2] = (int16_t) __float2int_rn(v[m][i] * f);
            }
        }
        __syncthreads();
    };
    const uint8_t* e = pool + half * (at & 0xffff);
    if (n == 1) w1_soft_rows<1>(e, xs, one, to, a, ff, hs, convert);
    else if (n == 2) w1_soft_rows<2>(e, xs, one, to, a, ff, hs, convert);
    else if (n == 3) w1_soft_rows<3>(e, xs, one, to, a, ff, hs, convert);
    else w1_soft_rows<4>(e, xs, one, to, a, ff, hs, convert);
    if (at >= 0 || !host) return;
    __syncthreads();
    // `w1_k`'s records; the inputs are done with
    uint4(*rec)[5] = (uint4(*)[5]) xs;
    const int l = id / CH, k = id % CH;
    if (l >= n) return;
    for (int p = 0; p < 5; ++p) rec[id][p] = make_uint4(0, 0, 0, 0);
    uint16_t* v = (uint16_t*) rec[id];
    const uint16_t tag = (uint16_t) (step[1] * 64 + call);
    uint32_t mask = 0;
    int c = 0;
    for (int i = 0; i < 32; ++i)
        if (hs[l][32 * k + i] != 0.f) mask |= 1u << i, v[c < 5 ? 3 + c : 9 + (c - 5) / 7 * 8 + (c - 5) % 7] = (uint16_t) hi16(hs[l][32 * k + i]), ++c;
    *(uint32_t*) rec[id] = mask, v[2] = tag;
    uint4* o = host + ((size_t) (to[l] * 2 + card) * (ff / 32) + blockIdx.x * CH + k) * 5;
    for (int p = 0; p <= (c + 1) / 7; ++p) {
        if (p) v[8 * p] = tag;
        xstore4((float*) (o + p), *(const float4*) &rec[id][p]);
    }
}
