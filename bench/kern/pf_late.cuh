// T094 (docs/rtx6000/EXPERIMENTS.md), P5000 candidate: moe_q6pf_k<true, NT> with the sub-block loop outside the pair loop.
// Decoded weights of sub-block r are dead once its pairs are done, so the next K block, requested at r = FS instead of before
// the barrier, finds free registers. Each output keeps its float sequence (r = 0..3 of every block, in order): bitwise.
#pragma once
template <int NT, int FS>
__global__ void __launch_bounds__(256, 2) moe_q6pl_k(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const int* __restrict__ offs,
                                                     const int* __restrict__ perm, const int2* __restrict__ tiles, const int* __restrict__ ntiles,
                                                     const int8_t* __restrict__ xq1, const int8_t* __restrict__ xq2, const float* __restrict__ xd2,
                                                     float* __restrict__ out, int m, int k) {
    if ((int) blockIdx.y >= *ntiles) return;
    const int2 tl = tiles[blockIdx.y];
    const int e = tl.x, base = tl.y, n = min(NT, offs[e + 1] - base);
    __shared__ __align__(16) int x1s[NT][64], x2s[NT][64];
    __shared__ __align__(16) float d2s[NT][8];
    __shared__ int xr[NT], pr[NT];
    const int tid = threadIdx.x, slot = tid >> 2, q = tid & 3, h = q >> 1, l0 = (q & 1) * 16;
    if (tid < NT) {
        const int p = tid < n ? perm[base + tid] : -1;
        pr[tid] = p;
        xr[tid] = p < 0 ? -1 : p >> 3;
    }
    const int nb = k / QKK, row0 = blockIdx.x * 64 + slot;
    const size_t gw = ((size_t) e * m + row0) * nb;
    const bool ok = row0 < m;
    Q6Raw R[2];
    auto wfetch = [&](int kb) {
#pragma unroll
        for (int a = 0; a < 2; ++a)
            if (ok) q6r_fetch(R[a], a ? w2 : w1, gw + kb, h, l0);
            else R[a].A = R[a].B = R[a].H = make_int4(0, 0, 0, 0), R[a].S = make_uint2(0, 0), R[a].D = 0;
    };
    wfetch(0);
    __syncthreads();  // xr
    XPre<NT, true> X;
    X.fetch(xr, xq1, xq2, xd2, k, 0, tid);
    float acc[2][NT];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[a][j] = 0.f;
    for (int kb = 0; kb < nb; ++kb) {
        __syncthreads();
        X.store(x1s, x2s, d2s, tid);
        int W[2][4][4];
        float ws[2][4];
#pragma unroll
        for (int a = 0; a < 2; ++a) q6r_decode(R[a], l0, W[a], ws[a]);
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r == FS && kb + 1 < nb) wfetch(kb + 1), X.fetch(xr, xq1, xq2, xd2, k, kb + 1, tid);
            const int xo = 16 * r + 8 * h + (l0 >> 2);
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                if (j >= n) break;
                const int4 x1 = *(const int4*) &x1s[j][xo], x2 = *(const int4*) &x2s[j][xo];
                const float s2 = d2s[j][4 * h + r];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    const int i1 = __dp4a(W[a][r][3], x1.w, __dp4a(W[a][r][2], x1.z, __dp4a(W[a][r][1], x1.y, __dp4a(W[a][r][0], x1.x, 0))));
                    const int ii = __dp4a(W[a][r][3], x2.w, __dp4a(W[a][r][2], x2.z, __dp4a(W[a][r][1], x2.y, __dp4a(W[a][r][0], x2.x, i1 << 8))));
                    acc[a][j] = fmaf(ws[a][r] * s2, (float) ii, acc[a][j]);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        float v[2];
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            v[a] = acc[a][j];
            v[a] += __shfl_xor_sync(0xffffffffu, v[a], 1);
            v[a] += __shfl_xor_sync(0xffffffffu, v[a], 2);
        }
        if (q == 0 && j < n && ok) out[(size_t) pr[j] * m + row0] = silu(v[0]) * v[1];
    }
}
