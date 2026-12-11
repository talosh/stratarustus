// Q6F-A1 candidates for the routed-expert prefill GEMM. Included by moe_bench.cu after the production kernels.
#pragma once
#include <vector>
#include <cstdio>
#include "diag.cuh"

template <typename T> static std::vector<T> down(const T* d, size_t n);
static double maxrel(const std::vector<float>& a, const std::vector<float>& b, size_t* nbit);
struct Timer;

// Stage breakdown of the production path (same launches as wm_moe_gate_up_dp / wm_moe_down_dp).
template <typename TM>
static void cand_run(int t, int ff, int dim, const uint8_t* g, const uint8_t* u, const uint8_t* dn, const int* offs, const int* perm,
                     const float* x, const float* w, float* act, float* yp, float* y, TM& tm) {
    const int nt = t * 8 / 256 >= 12 ? 16 : 8;
    const size_t mt = (size_t) t * 8 / nt + 256;
    DpScratch& d = g_dp[0];
    const int n32x = t * dim / 32, n32a = t * 8 * ff / 32;
    auto tiles = [&] { moe_tiles_k<<<1, 256>>>(offs, nt, d.tiles, d.nt); };
    auto qx = [&] { quant2_k<<<(n32x + 7) / 8, 256>>>(x, n32x, d.q1, d.q2, d.d1, d.d2, 1); };
    auto qa = [&] { quant2_k<<<(n32a + 7) / 8, 256>>>(act, n32a, d.q1, d.q2, d.d1, d.d2, 1); };
    auto kg = [&] {
        if (nt == 8) moe_dp4a_k<true, 8, false, true><<<dim3(ff / 64, mt), 256>>>(g, u, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, act, ff, dim);
        else moe_dp4a_k<true, 16, false, true><<<dim3(ff / 64, mt), 256>>>(g, u, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, act, ff, dim);
    };
    auto kd = [&] {
        if (nt == 8) moe_dp4a_k<false, 8, false, true><<<dim3(dim / 128, mt), 256>>>(dn, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, yp, dim, ff);
        else moe_dp4a_k<false, 16, false, true><<<dim3(dim / 128, mt), 256>>>(dn, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, yp, dim, ff);
    };
    tiles();
    int ntiles = 0;
    cudaMemcpy(&ntiles, d.nt, 4, cudaMemcpyDeviceToHost);
    qx();
    const float t_tiles = tm.ms(tiles), t_qx = tm.ms(qx), t_kg = tm.ms(kg);
    qa();
    const float t_qa = tm.ms(qa), t_kd = tm.ms(kd);
    auto dg = [&](int mode) {
        auto f = [&] {
            if (mode == 1) diag_k<true, 16, false, true, 1><<<dim3(ff / 64, mt), 256>>>(g, u, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, act, ff, dim);
            if (mode == 2) diag_k<true, 16, false, true, 2><<<dim3(ff / 64, mt), 256>>>(g, u, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, act, ff, dim);
            if (mode == 5) diag_k<true, 16, false, true, 5><<<dim3(ff / 64, mt), 256>>>(g, u, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, act, ff, dim);
            if (mode == 6) diag_k<true, 16, false, true, 6><<<dim3(ff / 64, mt), 256>>>(g, u, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, act, ff, dim);
            if (mode == 4) diag_k<true, 16, false, true, 4><<<dim3(ff / 64, mt), 256>>>(g, u, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, act, ff, dim);
            if (mode == 3) diag_k<true, 16, false, true, 3><<<dim3(ff / 64, mt), 256>>>(g, u, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, act, ff, dim);
        };
        return tm.ms(f);
    };
    if (nt == 16) {
        qx();
        printf("        gate_up diag (NT 16): no compute %.3f  no weight loads %.3f  no x staging %.3f  neither %.3f  +no LDS %.3f  +no I2F %.3f ms\n", dg(1), dg(2), dg(3), dg(4), dg(5), dg(6));
    }
    {   // dense f32 SGEMM rate at an expert-like shape: rows 512 (gate+up), k = dim, t = pairs / 16 (one big expert)
        static float *wf = nullptr, *xf = nullptr, *yf = nullptr;
        const int R = 512, K = dim, T = 1024;
        if (!wf) { cudaMalloc(&wf, (size_t) R * K * 4); cudaMalloc(&xf, (size_t) T * K * 4); cudaMalloc(&yf, (size_t) T * R * 4);
                   cudaMemset(wf, 0, (size_t) R * K * 4); cudaMemset(xf, 0, (size_t) T * K * 4); }
        const float ms = tm.ms([&] { wm_sgemm_f32(wf, xf, yf, R, K, T, nullptr); });
        static bool once = false;
        if (!once) printf("        dense sgemm2 512x2048 x 1024 rows: %.3f ms = %.2f T FMA/s\n", ms, (double) R * K * T / (ms * 1e-3) / 1e12);
        once = true;
    }
    printf("        stages: tiles %.3f  quant x %.3f  gate_up kernel %.3f  quant act %.3f  down kernel %.3f ms; NT %d, %d tiles (launched %zu)\n",
           t_tiles, t_qx, t_kg, t_qa, t_kd, nt, ntiles, mt);
}

// ---- Q6F-A2 candidate r4: four weight rows per thread share each shared-memory x load (production: two).
// Same thread -> k-slice mapping and the same per-(row, pair) float sequence as moe_dp4a_k<FUSED> (r 0..3 within a
// block, blocks in order, then the xor-1 / xor-2 shuffles), so the output is bitwise the production kernel's.
// GATE: rows row0 and row0 + 64 (gate and up each), CR = 128; DOWN: rows row0 + 64 i, CR = 256.
template <bool GATE, int NT>
__global__ void __launch_bounds__(256, 2) r4_k(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const int* __restrict__ offs,
                                               const int* __restrict__ perm, const int2* __restrict__ tiles, const int* __restrict__ ntiles,
                                               const int8_t* __restrict__ xq1, const int8_t* __restrict__ xq2, const float* __restrict__ xd2,
                                               float* __restrict__ out, int m, int k) {
    constexpr int NW = 4, CR = GATE ? 128 : 256;
    if ((int) blockIdx.y >= *ntiles) return;
    const int2 tl = tiles[blockIdx.y];
    const int e = tl.x, base = tl.y, n = min(NT, offs[e + 1] - base);
    __shared__ __align__(16) int x1s[NT][64], x2s[NT][64];
    __shared__ float d2s[NT][8];
    __shared__ int xr[NT], pr[NT];
    const int tid = threadIdx.x, slot = tid >> 2, q = tid & 3, h = q >> 1, l0 = (q & 1) * 16;
    if (tid < NT) {
        const int p = tid < n ? perm[base + tid] : -1;
        pr[tid] = p;
        xr[tid] = p < 0 ? -1 : (GATE ? p >> 3 : p);
    }
    const int nb = k / QKK;
    const int row0 = blockIdx.x * CR + slot;
    const uint8_t* wb[NW];
    size_t gw[NW];
    bool ok[NW];
#pragma unroll
    for (int a = 0; a < NW; ++a) {
        const int row = GATE ? row0 + 64 * (a >> 1) : row0 + 64 * a;
        wb[a] = GATE ? ((a & 1) ? w2 : w1) : w1;
        gw[a] = ((size_t) e * m + row) * nb;
        ok[a] = row < m;
    }
    float acc[NW][NT];
#pragma unroll
    for (int a = 0; a < NW; ++a)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[a][j] = 0.f;
    for (int kb = 0; kb < nb; ++kb) {
        __syncthreads();
        for (int i = tid; i < NT * 64; i += 256) {
            const int j = i >> 6, w = i & 63, r = xr[j];
            int v1 = 0, v2 = 0;
            if (r >= 0) {
                v1 = __ldg((const int*) (xq1 + (size_t) r * k + kb * QKK) + w);
                v2 = __ldg((const int*) (xq2 + (size_t) r * k + kb * QKK) + w);
            }
            x1s[j][w] = v1;
            x2s[j][w] = v2;
        }
        if (tid < NT * 8) {
            const int j = tid >> 3, b = tid & 7, r = xr[j];
            d2s[j][b] = r >= 0 ? xd2[(size_t) r * (k / 32) + kb * 8 + b] : 0.f;
        }
        uint32_t A[NW][4], B[NW][4], H[NW][4];
        float d[NW], wsa[NW][4];
        const uint8_t* blk[NW];
#pragma unroll
        for (int a = 0; a < NW; ++a) {
            blk[a] = q6s_blk(wb[a], gw[a] + kb);
            d[a] = ok[a] ? q6s_d(wb[a], gw[a] + kb) : 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) wsa[a][r] = ok[a] ? d[a] * (float) (int8_t) __ldg(blk[a] + 192 + 8 * h + (l0 >> 4) + 2 * r) : 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                A[a][c] = ok[a] ? ld32u(blk[a] + 64 * h + l0 + 4 * c) : 0u;
                B[a][c] = ok[a] ? ld32u(blk[a] + 64 * h + 32 + l0 + 4 * c) : 0u;
                H[a][c] = ok[a] ? ld32u(blk[a] + 128 + 32 * h + l0 + 4 * c) : 0u;
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int W[NW][4];
            float ws[NW];
#pragma unroll
            for (int a = 0; a < NW; ++a) {
                ws[a] = wsa[a][r];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t L = (r & 1) ? B[a][c] : A[a][c];
                    const uint32_t lo = (r & 2) ? (L >> 4) & 0x0F0F0F0Fu : L & 0x0F0F0F0Fu;
                    const uint32_t hi = (r == 0 ? H[a][c] << 4 : r == 1 ? H[a][c] << 2 : r == 2 ? H[a][c] : H[a][c] >> 2) & 0x30303030u;
                    W[a][c] = (int) __vsub4(lo | hi, 0x20202020u);
                }
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                if (j >= n) break;
                const int xo = 32 * h + 8 * r + (l0 >> 2);
                const int4 x1 = *(const int4*) &x1s[j][xo], x2 = *(const int4*) &x2s[j][xo];
                const float s2 = d2s[j][4 * h + r];
#pragma unroll
                for (int a = 0; a < NW; ++a) {
                    const int i1 = __dp4a(W[a][3], x1.w, __dp4a(W[a][2], x1.z, __dp4a(W[a][1], x1.y, __dp4a(W[a][0], x1.x, 0))));
                    const int ii = __dp4a(W[a][3], x2.w, __dp4a(W[a][2], x2.z, __dp4a(W[a][1], x2.y, __dp4a(W[a][0], x2.x, i1 << 8))));
                    acc[a][j] = fmaf(ws[a] * s2, (float) ii, acc[a][j]);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        float v[NW];
#pragma unroll
        for (int a = 0; a < NW; ++a) {
            v[a] = acc[a][j];
            v[a] += __shfl_xor_sync(0xffffffffu, v[a], 1);
            v[a] += __shfl_xor_sync(0xffffffffu, v[a], 2);
        }
        if (q == 0 && j < n) {
            if constexpr (GATE) {
                if (ok[0]) out[(size_t) pr[j] * m + row0] = silu(v[0]) * v[1];
                if (ok[2]) out[(size_t) pr[j] * m + row0 + 64] = silu(v[2]) * v[3];
            } else {
#pragma unroll
                for (int a = 0; a < NW; ++a)
                    if (ok[a]) out[(size_t) pr[j] * m + row0 + 64 * a] = v[a];
            }
        }
    }
}

static int2* g_t8 = nullptr;
static int* g_n8 = nullptr;
template <typename TM>
static void cand_r4(int t, int ff, int dim, const uint8_t* g, const uint8_t* u, const uint8_t* dn, const int* offs, const int* perm,
                    const float* x, float* act, float* yp, TM& tm) {
    const int nt = t * 8 / 256 >= 12 ? 16 : 8;
    const size_t mt = (size_t) t * 8 / nt + 256;
    DpScratch& d = g_dp[0];
    const int n32x = t * dim / 32, n32a = t * 8 * ff / 32;
    moe_tiles_k<<<1, 256>>>(offs, nt, d.tiles, d.nt);
    // reference outputs from the production kernels
    quant2_k<<<(n32x + 7) / 8, 256>>>(x, n32x, d.q1, d.q2, d.d1, d.d2, 1);
    if (nt == 8) moe_dp4a_k<true, 8, false, true><<<dim3(ff / 64, mt), 256>>>(g, u, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, act, ff, dim);
    else moe_dp4a_k<true, 16, false, true><<<dim3(ff / 64, mt), 256>>>(g, u, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, act, ff, dim);
    auto ra = down(act, (size_t) t * 8 * ff);
    if (!g_t8) { cudaMalloc(&g_t8, 16384 * sizeof(int2)); cudaMalloc(&g_n8, 4); }
    const size_t m8 = (size_t) t * 8 / 8 + 256;
    moe_tiles_k<<<1, 256>>>(offs, 8, g_t8, g_n8);
    auto kg = [&] { r4_k<true, 8><<<dim3(ff / 128, m8), 256>>>(g, u, offs, perm, g_t8, g_n8, d.q1, d.q2, d.d2, act, ff, dim); };
    cudaMemset(act, 0, (size_t) t * 8 * ff * 4);
    kg();
    size_t nb1;
    auto ca = down(act, (size_t) t * 8 * ff);
    const double e1 = maxrel(ca, ra, &nb1);
    const float t_kg = tm.ms(kg);
    // down
    quant2_k<<<(n32a + 7) / 8, 256>>>(act, n32a, d.q1, d.q2, d.d1, d.d2, 1);
    if (nt == 8) moe_dp4a_k<false, 8, false, true><<<dim3(dim / 128, mt), 256>>>(dn, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, yp, dim, ff);
    else moe_dp4a_k<false, 16, false, true><<<dim3(dim / 128, mt), 256>>>(dn, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, yp, dim, ff);
    auto ry = down(yp, (size_t) t * 8 * dim);
    auto kd = [&] { r4_k<false, 8><<<dim3(dim / 256, m8), 256>>>(dn, nullptr, offs, perm, g_t8, g_n8, d.q1, d.q2, d.d2, yp, dim, ff); };
    cudaMemset(yp, 0, (size_t) t * 8 * dim * 4);
    kd();
    size_t nb2;
    auto cy = down(yp, (size_t) t * 8 * dim);
    const double e2 = maxrel(cy, ry, &nb2);
    const float t_kd = tm.ms(kd);
    printf("        r4: gate_up kernel %.3f ms (%zu differ, rel %.2g)  down kernel %.3f ms (%zu differ, rel %.2g)\n", t_kg, nb1, e1, t_kd, nb2, e2);
}

// ---- Q6F-A2 candidate g8: four weight rows per thread over half the k-slice (8 threads per row instead of 4), so each
// shared x load serves 4 rows at production's register budget (2 CTAs/SM). Summation order differs from production
// (two r-pairs per thread, 3 xor shuffles): category 2, numerically equivalent.
template <bool GATE, int NT>
__global__ void __launch_bounds__(256, 2) g8_k(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const int* __restrict__ offs,
                                               const int* __restrict__ perm, const int2* __restrict__ tiles, const int* __restrict__ ntiles,
                                               const int8_t* __restrict__ xq1, const int8_t* __restrict__ xq2, const float* __restrict__ xd2,
                                               float* __restrict__ out, int m, int k) {
    constexpr int NW = 4, CR = GATE ? 64 : 128;
    if ((int) blockIdx.y >= *ntiles) return;
    const int2 tl = tiles[blockIdx.y];
    const int e = tl.x, base = tl.y, n = min(NT, offs[e + 1] - base);
    __shared__ __align__(16) int x1s[NT][64], x2s[NT][64];
    __shared__ float d2s[NT][8];
    __shared__ int xr[NT], pr[NT];
    const int tid = threadIdx.x, slot = tid >> 3, sub = tid & 7, h = sub >> 2, p = (sub >> 1) & 1, l0 = (sub & 1) * 16;
    if (tid < NT) {
        const int pp = tid < n ? perm[base + tid] : -1;
        pr[tid] = pp;
        xr[tid] = pp < 0 ? -1 : (GATE ? pp >> 3 : pp);
    }
    const int nb = k / QKK;
    const int row0 = blockIdx.x * CR + slot;
    const uint8_t* wb[NW];
    size_t gw[NW];
    bool ok[NW];
#pragma unroll
    for (int a = 0; a < NW; ++a) {
        const int row = GATE ? row0 + 32 * (a >> 1) : row0 + 32 * a;
        wb[a] = GATE ? ((a & 1) ? w2 : w1) : w1;
        gw[a] = ((size_t) e * m + row) * nb;
        ok[a] = row < m;
    }
    float acc[NW][NT];
#pragma unroll
    for (int a = 0; a < NW; ++a)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[a][j] = 0.f;
    for (int kb = 0; kb < nb; ++kb) {
        __syncthreads();
        for (int i = tid; i < NT * 64; i += 256) {
            const int j = i >> 6, w = i & 63, r = xr[j];
            int v1 = 0, v2 = 0;
            if (r >= 0) {
                v1 = __ldg((const int*) (xq1 + (size_t) r * k + kb * QKK) + w);
                v2 = __ldg((const int*) (xq2 + (size_t) r * k + kb * QKK) + w);
            }
            x1s[j][w] = v1;
            x2s[j][w] = v2;
        }
        if (tid < NT * 8) {
            const int j = tid >> 3, b = tid & 7, r = xr[j];
            d2s[j][b] = r >= 0 ? xd2[(size_t) r * (k / 32) + kb * 8 + b] : 0.f;
        }
        int W[NW][2][4];
        float ws[NW][2];
#pragma unroll
        for (int a = 0; a < NW; ++a) {
            if (!ok[a]) {
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    ws[a][rr] = 0.f;
#pragma unroll
                    for (int c = 0; c < 4; ++c) W[a][rr][c] = 0;
                }
                continue;
            }
            const uint8_t* blk = q6s_blk(wb[a], gw[a] + kb);
            const float d = q6s_d(wb[a], gw[a] + kb);
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) ws[a][rr] = d * (float) (int8_t) __ldg(blk + 192 + 8 * h + (l0 >> 4) + 2 * (2 * p + rr));
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t A = ld32u(blk + 64 * h + l0 + 4 * c), B = ld32u(blk + 64 * h + 32 + l0 + 4 * c);
                const uint32_t H = ld32u(blk + 128 + 32 * h + l0 + 4 * c);
                // r = 2p: A (p = 0 low nibbles, H << 4; p = 1 high nibbles, H); r = 2p + 1: B (H << 2 / H >> 2)
                const uint32_t lo0 = p ? (A >> 4) & 0x0F0F0F0Fu : A & 0x0F0F0F0Fu, lo1 = p ? (B >> 4) & 0x0F0F0F0Fu : B & 0x0F0F0F0Fu;
                const uint32_t h0 = (p ? H : H << 4) & 0x30303030u, h1 = (p ? H >> 2 : H << 2) & 0x30303030u;
                W[a][0][c] = (int) __vsub4(lo0 | h0, 0x20202020u);
                W[a][1][c] = (int) __vsub4(lo1 | h1, 0x20202020u);
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            if (j >= n) break;
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r = 2 * p + rr;
                const int xo = 32 * h + 8 * r + (l0 >> 2);
                const int4 x1 = *(const int4*) &x1s[j][xo], x2 = *(const int4*) &x2s[j][xo];
                const float s2 = d2s[j][4 * h + r];
#pragma unroll
                for (int a = 0; a < NW; ++a) {
                    const int i1 = __dp4a(W[a][rr][3], x1.w, __dp4a(W[a][rr][2], x1.z, __dp4a(W[a][rr][1], x1.y, __dp4a(W[a][rr][0], x1.x, 0))));
                    const int ii = __dp4a(W[a][rr][3], x2.w, __dp4a(W[a][rr][2], x2.z, __dp4a(W[a][rr][1], x2.y, __dp4a(W[a][rr][0], x2.x, i1 << 8))));
                    acc[a][j] = fmaf(ws[a][rr] * s2, (float) ii, acc[a][j]);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        float v[NW];
#pragma unroll
        for (int a = 0; a < NW; ++a) {
            v[a] = acc[a][j];
            v[a] += __shfl_xor_sync(0xffffffffu, v[a], 1);
            v[a] += __shfl_xor_sync(0xffffffffu, v[a], 2);
            v[a] += __shfl_xor_sync(0xffffffffu, v[a], 4);
        }
        if (sub == 0 && j < n) {
            if constexpr (GATE) {
                if (ok[0]) out[(size_t) pr[j] * m + row0] = silu(v[0]) * v[1];
                if (ok[2]) out[(size_t) pr[j] * m + row0 + 32] = silu(v[2]) * v[3];
            } else {
#pragma unroll
                for (int a = 0; a < NW; ++a)
                    if (ok[a]) out[(size_t) pr[j] * m + row0 + 32 * a] = v[a];
            }
        }
    }
}
template <typename TM>
static void cand_g8(int t, int ff, int dim, const uint8_t* g, const uint8_t* u, const uint8_t* dn, const int* offs, const int* perm,
                    const float* x, float* act, float* yp, TM& tm) {
    const int nt = t * 8 / 256 >= 12 ? 16 : 8;
    const size_t mt = (size_t) t * 8 / nt + 256;
    DpScratch& d = g_dp[0];
    const int n32x = t * dim / 32, n32a = t * 8 * ff / 32;
    moe_tiles_k<<<1, 256>>>(offs, nt, d.tiles, d.nt);
    quant2_k<<<(n32x + 7) / 8, 256>>>(x, n32x, d.q1, d.q2, d.d1, d.d2, 1);
    if (nt == 8) moe_dp4a_k<true, 8, false, true><<<dim3(ff / 64, mt), 256>>>(g, u, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, act, ff, dim);
    else moe_dp4a_k<true, 16, false, true><<<dim3(ff / 64, mt), 256>>>(g, u, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, act, ff, dim);
    auto ra = down(act, (size_t) t * 8 * ff);
    auto kg = [&] {
        if (nt == 8) g8_k<true, 8><<<dim3(ff / 64, mt), 256>>>(g, u, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d2, act, ff, dim);
        else g8_k<true, 16><<<dim3(ff / 64, mt), 256>>>(g, u, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d2, act, ff, dim);
    };
    cudaMemset(act, 0, (size_t) t * 8 * ff * 4);
    kg();
    size_t nb1;
    auto ca = down(act, (size_t) t * 8 * ff);
    const double e1 = maxrel(ca, ra, &nb1);
    const float t_kg = tm.ms(kg);
    quant2_k<<<(n32a + 7) / 8, 256>>>(act, n32a, d.q1, d.q2, d.d1, d.d2, 1);
    if (nt == 8) moe_dp4a_k<false, 8, false, true><<<dim3(dim / 128, mt), 256>>>(dn, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, yp, dim, ff);
    else moe_dp4a_k<false, 16, false, true><<<dim3(dim / 128, mt), 256>>>(dn, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, yp, dim, ff);
    auto ry = down(yp, (size_t) t * 8 * dim);
    auto kd = [&] {
        if (nt == 8) g8_k<false, 8><<<dim3(dim / 128, mt), 256>>>(dn, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d2, yp, dim, ff);
        else g8_k<false, 16><<<dim3(dim / 128, mt), 256>>>(dn, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d2, yp, dim, ff);
    };
    cudaMemset(yp, 0, (size_t) t * 8 * dim * 4);
    kd();
    size_t nb2;
    auto cy = down(yp, (size_t) t * 8 * dim);
    const double e2 = maxrel(cy, ry, &nb2);
    const float t_kd = tm.ms(kd);
    printf("        g8: gate_up kernel %.3f ms (%zu differ, rel %.2g)  down kernel %.3f ms (%zu differ, rel %.2g)\n", t_kg, nb1, e1, t_kd, nb2, e2);
}
