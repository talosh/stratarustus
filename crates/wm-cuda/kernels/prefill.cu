// A4 chunked prefill: GEMM-shaped kernels over a chunk of T prompt rows (T up to a few hundred), each weight tile read
// once per chunk instead of once per row.
//
//   mmq_q8p     : y[t][r] = sum_b dw[r][b] dx[t][b] idot(wq[r][b], xq[t][b])   Q8 planes x int8 activations (DP4A),
//                 the same quantised operands as the decode kernels (integer block dots are exact; only the f32
//                 summation order differs). SwiGLU form: a = silu(gate . x) * (up . x).
//   moe_sort    : (token, slot) pairs grouped by expert, ascending pair index inside an expert (deterministic).
//   moe_gemm_g  : per expert, Q6_K weights (padded 212-byte blocks) x f32 activation rows. Dequantised weights are
//                 exact in f32 (d * sc * q has at most 24 significant bits), so only the summation order differs.
//                 GATE: a[p][r] = silu(gate_e[r] . x[p / 8]) * (up_e[r] . x[p / 8]);  DOWN: yp[p][d] = down_e[d] . a[p]
//   moe_combine : y[t][d] = sum_slot w[t][slot] yp[t * 8 + slot][d], slots in order (no atomics: deterministic)
//   sgemm_f32   : y[t][r] = W[r] . x[t] for f32 weights (the PLE projections)
//   rows helpers: hc_inject / gated_add over T rows in one launch (elementwise: bitwise the per-row kernels)
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "q8_layout.cuh"

namespace {
constexpr int D = 2048, HC = 4;

__device__ __forceinline__ float silu(float v) { return v / (1.f + __expf(-v)); }
__device__ __forceinline__ float sigm(float v) { return 1.f / (1.f + __expf(-v)); }
// E098: exact int -> float for |v| < 2^22 with an integer add and a float add (I2F is quarter rate on sm_61)
__device__ __forceinline__ float i2f(int v) { return __int_as_float(0x4B400000 + v) - 12582912.f; }

// ---- mmq_q8p: CTA tile 64 rows x 64 tokens, K step 64 (two Q8_0 blocks); 256 threads, 4 x 4 outputs each
constexpr int MB = 64, NBT = 64, KS = 64;
template <bool SWIGLU, int MBT = MB, int MINB = 1, bool ACC = false>
__global__ void __launch_bounds__(256, MINB) mmq_q8p_k(const uint8_t* __restrict__ w, const uint8_t* __restrict__ u, const int8_t* __restrict__ xq,
                                                 const float* __restrict__ xd, float* __restrict__ y, int rows, int k, int t) {
    // E098: rows padded to 20 words (16-byte aligned) for 128-bit shared loads
    constexpr int SP = KS / 4 + 4;
    constexpr int RI = MBT / 16;  // rows per thread
    __shared__ __align__(16) int ws[MBT][SP];
    __shared__ __align__(16) int us[SWIGLU ? MBT : 1][SP];
    __shared__ __align__(16) int xs[NBT][SP];
    __shared__ float wds[MBT][2], uds[SWIGLU ? MBT : 1][2], xds[NBT][2];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int r0 = blockIdx.x * MBT, t0 = blockIdx.y * NBT;
    const int nb = k / 32;
    const __half* wd = (const __half*) (w + (size_t) rows * k);
    const __half* ud = SWIGLU ? (const __half*) (u + (size_t) rows * k) : nullptr;
    float acc[RI][4] = {}, accu[SWIGLU ? RI : 1][4] = {};
    // E098: the next K tile is fetched into registers while the current one is computed
    const int lr = tid >> 2, lc = tid & 3;
    int4 pv[MBT / 64], pu[MBT / 64], px;
    float pwd[MBT / 64], pud[MBT / 64], pxd = 0.f;
    auto fetch = [&](int kk) {
        px = make_int4(0, 0, 0, 0);
#pragma unroll
        for (int h = 0; h < MBT / 64; ++h) {
            const int rr = lr + 64 * h;
            pv[h] = pu[h] = make_int4(0, 0, 0, 0);
            if (r0 + rr < rows) {
                pv[h] = __ldg((const int4*) (w + (size_t) (r0 + rr) * k + kk) + lc);
                if constexpr (SWIGLU) pu[h] = __ldg((const int4*) (u + (size_t) (r0 + rr) * k + kk) + lc);
            }
        }
        if (t0 + lr < t) px = __ldg((const int4*) (xq + (size_t) (t0 + lr) * k + kk) + lc);
        if (tid < 128) {
#pragma unroll
            for (int h = 0; h < MBT / 64; ++h) {
                const int r = (tid >> 1) + 64 * h, b = tid & 1, blk = kk / 32 + b;
                pwd[h] = r0 + r < rows ? __half2float(wd[(size_t) (r0 + r) * nb + blk]) : 0.f;
                if constexpr (SWIGLU) pud[h] = r0 + r < rows ? __half2float(ud[(size_t) (r0 + r) * nb + blk]) : 0.f;
            }
        } else {
            const int ii = tid - 128, r = ii >> 1, b = ii & 1;
            pxd = t0 + r < t ? xd[(size_t) (t0 + r) * nb + kk / 32 + b] : 0.f;
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < k; k0 += KS) {
#pragma unroll
        for (int h = 0; h < MBT / 64; ++h) {
            *(int4*) &ws[lr + 64 * h][4 * lc] = pv[h];
            if constexpr (SWIGLU) *(int4*) &us[lr + 64 * h][4 * lc] = pu[h];
        }
        *(int4*) &xs[lr][4 * lc] = px;
        if (tid < 128) {
#pragma unroll
            for (int h = 0; h < MBT / 64; ++h) {
                wds[(tid >> 1) + 64 * h][tid & 1] = pwd[h];
                if constexpr (SWIGLU) uds[(tid >> 1) + 64 * h][tid & 1] = pud[h];
            }
        } else {
            xds[(tid - 128) >> 1][tid & 1] = pxd;
        }
        __syncthreads();
        if (k0 + KS < k) fetch(k0 + KS);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            int sw[RI][4] = {}, su[SWIGLU ? RI : 1][4] = {};
#pragma unroll
            for (int q = 0; q < 8; q += 4) {
                int4 xv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) xv[j] = *(const int4*) &xs[tx + 16 * j][8 * b + q];
#pragma unroll
                for (int i = 0; i < RI; ++i) {
                    const int4 wv = *(const int4*) &ws[ty + 16 * i][8 * b + q];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        sw[i][j] = __dp4a(wv.w, xv[j].w, __dp4a(wv.z, xv[j].z, __dp4a(wv.y, xv[j].y, __dp4a(wv.x, xv[j].x, sw[i][j]))));
                    if constexpr (SWIGLU) {
                        const int4 uv = *(const int4*) &us[ty + 16 * i][8 * b + q];
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            su[i][j] = __dp4a(uv.w, xv[j].w, __dp4a(uv.z, xv[j].z, __dp4a(uv.y, xv[j].y, __dp4a(uv.x, xv[j].x, su[i][j]))));
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < RI; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float dx = xds[tx + 16 * j][b];
                    acc[i][j] += wds[ty + 16 * i][b] * dx * i2f(sw[i][j]);
                    if constexpr (SWIGLU) accu[i][j] += uds[ty + 16 * i][b] * dx * i2f(su[i][j]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RI; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = r0 + ty + 16 * i, tt = t0 + tx + 16 * j;
            if (r < rows && tt < t) {
                if constexpr (SWIGLU) y[(size_t) tt * rows + r] = silu(acc[i][j]) * accu[i][j];
                else if constexpr (ACC) y[(size_t) tt * rows + r] += acc[i][j];   // X2P-3: second activation plane
                else y[(size_t) tt * rows + r] = acc[i][j];
            }
        }
}

// Q6R-5 (WM_MMQ_R8, default on): the same GEMM with 8 weight rows per thread streamed through the block's activations
// held in registers (4 tokens x 32 bytes), 128 rows x 64 tokens per CTA, token tiles fastest in the grid. Per 32-block
// 8 + 16 LDS.128 for 256 DP4A (production 8 + 8 for 128); the 2-row weight reads of a warp cost a broadcast
// (bench/kern/hwpeak2.cu). Each output is the same float sequence as mmq_q8p_k (bitwise, bench/kern/mmq_bench.cu).
// UB: unroll of the two blocks of a K step (PS-4; WM_ROLL=1 -> 1)
template <bool ACC = false, int UB = 2>
__global__ void __launch_bounds__(256, 2) mmq_r8_k(const uint8_t* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                  float* __restrict__ y, int rows, int k, int t) {
    constexpr int SP = KS / 4 + 4, MR = 128, RI = 8;
    __shared__ __align__(16) int ws[MR][SP];
    __shared__ __align__(16) int xs[NBT][SP];
    __shared__ float wds[2][MR], xds[2][NBT];  // transposed scales: conflict-free reads
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int r0 = blockIdx.y * MR, t0 = blockIdx.x * NBT;
    const int nb = k / 32;
    const __half* wd = (const __half*) (w + (size_t) rows * k);
    float acc[RI][4] = {};
    const int lr = tid >> 2, lc = tid & 3;
    int4 pv[2], px;
    float pwd[2], pxd = 0.f;
    auto fetch = [&](int kk) {
        px = make_int4(0, 0, 0, 0);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = r0 + lr + 64 * h;
            pv[h] = r < rows ? __ldg((const int4*) (w + (size_t) r * k + kk) + lc) : make_int4(0, 0, 0, 0);
        }
        if (t0 + lr < t) px = __ldg((const int4*) (xq + (size_t) (t0 + lr) * k + kk) + lc);
        if (tid < 128) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = r0 + (tid >> 1) + 64 * h;
                pwd[h] = r < rows ? __half2float(wd[(size_t) r * nb + kk / 32 + (tid & 1)]) : 0.f;
            }
        } else {
            const int ii = tid - 128, r = ii >> 1, b = ii & 1;
            pxd = t0 + r < t ? xd[(size_t) (t0 + r) * nb + kk / 32 + b] : 0.f;
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < k; k0 += KS) {
#pragma unroll
        for (int h = 0; h < 2; ++h) *(int4*) &ws[lr + 64 * h][4 * lc] = pv[h];
        *(int4*) &xs[lr][4 * lc] = px;
        if (tid < 128) {
#pragma unroll
            for (int h = 0; h < 2; ++h) wds[tid & 1][(tid >> 1) + 64 * h] = pwd[h];
        } else {
            xds[tid & 1][(tid - 128) >> 1] = pxd;
        }
        __syncthreads();
        if (k0 + KS < k) fetch(k0 + KS);
#pragma unroll (UB)
        for (int b = 0; b < 2; ++b) {
            int4 xa[4], xb[4];
            float dx[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                xa[j] = *(const int4*) &xs[tx + 16 * j][8 * b];
                xb[j] = *(const int4*) &xs[tx + 16 * j][8 * b + 4];
                dx[j] = xds[b][tx + 16 * j];
            }
#pragma unroll
            for (int i = 0; i < RI; ++i) {
                const int4 wa = *(const int4*) &ws[ty + 16 * i][8 * b], wb = *(const int4*) &ws[ty + 16 * i][8 * b + 4];
                const float wdv = wds[b][ty + 16 * i];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int s = __dp4a(wa.w, xa[j].w, __dp4a(wa.z, xa[j].z, __dp4a(wa.y, xa[j].y, __dp4a(wa.x, xa[j].x, 0))));
                    s = __dp4a(wb.w, xb[j].w, __dp4a(wb.z, xb[j].z, __dp4a(wb.y, xb[j].y, __dp4a(wb.x, xb[j].x, s))));
                    acc[i][j] += wdv * dx[j] * i2f(s);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RI; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = r0 + ty + 16 * i, tt = t0 + tx + 16 * j;
            if (r < rows && tt < t) { if constexpr (ACC) y[(size_t) tt * rows + r] += acc[i][j]; else y[(size_t) tt * rows + r] = acc[i][j]; }
        }
}

// PP-2/PP-3 (`WM_ACT=x2f`): fused fixed-scale x2 GEMM. Activations as two int8 planes (q1 with scale d1, q2 at the fixed
// scale d1 / 256): per (row, token, 32-block) one integer chain I = 256 dot(w, q1) + dot(w, q2) (|I| < 2^28: hardware
// I2F, correctly rounded) and the int8 epilogue with d1 / 256 (folded in at staging: exact). RI weight rows x TJ tokens
// per thread (16 x 16 threads), K step 64, register prefetch of the next step (as mmq_r8_k). SW: SwiGLU, y = silu(w.x)
// * (u.x). bench/kern/x2mm_bench.cu: 1.53-1.78x the int8 R8 kernel at t = 1024 (two-pass X2P-3: 2.0x).
// PP-6 MODE: 0 fixed scale, one chain (s1 << 8 continues into plane 2); 1 fixed scale, two independent chains combined
// as (s1 << 8) + s2 (integer-exact: bitwise mode 0); 2 adaptive (E091 planes, d2 per block from xd2): two chains,
// v = s2 d2 + s1 d1 (fused adaptive x2: one weight load for both planes, X2P-3 ran two GEMMs); 3 fixed scale by DP2A
// (PP-11): q16 = 256 q1 + q2 packed into int16 pairs at staging (sign borrow by __vsub4, interleave by __byte_perm),
// 16 DP2A per 32-block, the same integer as mode 0 (bitwise).
template <int RI, int TJ, bool SW, int MODE = 0, int UB = 2>
__global__ void __launch_bounds__(256, 2) mmq_x2f_k(const uint8_t* __restrict__ w, const uint8_t* __restrict__ u, const int8_t* __restrict__ q1,
                                                   const int8_t* __restrict__ q2, const float* __restrict__ xd, float* __restrict__ y, int rows, int k, int t,
                                                   const float* __restrict__ xd2 = nullptr) {
    constexpr int MR = 16 * RI, NT = 16 * TJ, SP = KS / 4 + 4;
    constexpr int NW = MR * 4 / 256, NX = MODE == 3 ? 2 : (2 * NT * 4 + 255) / 256, SP16 = KS / 2 + 4;
    static_assert(MODE != 3 || NT * 4 <= 256);
    __shared__ __align__(16) int ws[SW ? 2 : 1][MR][SP];
    // plane 1 rows, then plane 2 rows; mode 3: one row of int16 pairs per token
    __shared__ __align__(16) int xs[MODE == 3 ? NT : 2 * NT][MODE == 3 ? SP16 : SP];
    __shared__ float wds[SW ? 2 : 1][2][MR], xds[2][NT], xds2[MODE == 2 ? 2 : 1][MODE == 2 ? NT : 1];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int r0 = blockIdx.y * MR, t0 = blockIdx.x * NT;
    const int nb = k / 32;
    float acc[RI][TJ] = {}, accu[SW ? RI : 1][SW ? TJ : 1] = {};
    int4 pv[SW ? 2 : 1][NW], px[NX];
    float pwd[SW ? 2 : 1] = {}, pxd = 0.f, pxd2 = 0.f;
    auto fetch = [&](int kk) {
#pragma unroll
        for (int m = 0; m < (SW ? 2 : 1); ++m) {
            const uint8_t* wm = m ? u : w;
#pragma unroll
            for (int h = 0; h < NW; ++h) {
                const int i = tid + 256 * h, r = r0 + (i >> 2);
                pv[m][h] = r < rows ? __ldg((const int4*) (wm + (size_t) r * k + kk) + (i & 3)) : make_int4(0, 0, 0, 0);
            }
            if (tid < 2 * MR) {
                const int r = r0 + (tid >> 1);
                pwd[m] = r < rows ? __half2float(((const __half*) (wm + (size_t) rows * k))[(size_t) r * nb + kk / 32 + (tid & 1)]) : 0.f;
            }
        }
        if constexpr (MODE == 3) {   // thread = (token, 16-value chunk): both planes of the chunk
            const int tt = t0 + (tid >> 2);
            const bool on = tid < NT * 4 && tt < t;
            px[0] = on ? __ldg((const int4*) (q1 + (size_t) tt * k + kk) + (tid & 3)) : make_int4(0, 0, 0, 0);
            px[1] = on ? __ldg((const int4*) (q2 + (size_t) tt * k + kk) + (tid & 3)) : make_int4(0, 0, 0, 0);
        } else {
#pragma unroll
        for (int h = 0; h < NX; ++h) {
            const int i = tid + 256 * h, p = i / (NT * 4), j = i % (NT * 4), tt = t0 + (j >> 2);
            px[h] = i < 2 * NT * 4 && tt < t ? __ldg((const int4*) ((p ? q2 : q1) + (size_t) tt * k + kk) + (j & 3)) : make_int4(0, 0, 0, 0);
        }
        }
        if (tid < 2 * NT) {
            const int tt = t0 + (tid >> 1);
            if constexpr (MODE == 2) {
                pxd = tt < t ? xd[(size_t) tt * nb + kk / 32 + (tid & 1)] : 0.f;
                pxd2 = tt < t ? xd2[(size_t) tt * nb + kk / 32 + (tid & 1)] : 0.f;
            } else {
                pxd = tt < t ? xd[(size_t) tt * nb + kk / 32 + (tid & 1)] * (1.f / 256.f) : 0.f;
            }
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < k; k0 += KS) {
#pragma unroll
        for (int m = 0; m < (SW ? 2 : 1); ++m) {
#pragma unroll
            for (int h = 0; h < NW; ++h) {
                const int i = tid + 256 * h;
                *(int4*) &ws[m][i >> 2][4 * (i & 3)] = pv[m][h];
            }
            if (tid < 2 * MR) wds[m][tid & 1][tid >> 1] = pwd[m];
        }
        if constexpr (MODE == 3) {
            if (tid < NT * 4) {
                const int a1[4] = {px[0].x, px[0].y, px[0].z, px[0].w}, a2[4] = {px[1].x, px[1].y, px[1].z, px[1].w};
                int o[8];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    // q16 = 256 q1 + q2 with q2's low byte stored unsigned: the high byte takes q1 - [q2 < 0]
                    const int y1 = (int) __vsub4((unsigned) a1[e], (unsigned) ((a2[e] >> 7) & 0x01010101));
                    o[2 * e] = (int) __byte_perm(a2[e], y1, 0x5140);
                    o[2 * e + 1] = (int) __byte_perm(a2[e], y1, 0x7362);
                }
                *(int4*) &xs[tid >> 2][8 * (tid & 3)] = make_int4(o[0], o[1], o[2], o[3]);
                *(int4*) &xs[tid >> 2][8 * (tid & 3) + 4] = make_int4(o[4], o[5], o[6], o[7]);
            }
        } else {
#pragma unroll
        for (int h = 0; h < NX; ++h) {
            const int i = tid + 256 * h;
            if (i < 2 * NT * 4) *(int4*) &xs[i >> 2][4 * (i & 3)] = px[h];
        }
        }
        if (tid < 2 * NT) {
            xds[tid & 1][tid >> 1] = pxd;
            if constexpr (MODE == 2) xds2[tid & 1][tid >> 1] = pxd2;
        }
        __syncthreads();
        if (k0 + KS < k) fetch(k0 + KS);
#pragma unroll (UB)
        for (int b = 0; b < 2; ++b) {
            int4 xv[TJ][4];
            float dx[TJ], dx2[MODE == 2 ? TJ : 1];
#pragma unroll
            for (int j = 0; j < TJ; ++j) {
                if constexpr (MODE == 3) {
#pragma unroll
                    for (int m = 0; m < 4; ++m) xv[j][m] = *(const int4*) &xs[tx + 16 * j][16 * b + 4 * m];
                } else {
                    xv[j][0] = *(const int4*) &xs[tx + 16 * j][8 * b];
                    xv[j][1] = *(const int4*) &xs[tx + 16 * j][8 * b + 4];
                    xv[j][2] = *(const int4*) &xs[NT + tx + 16 * j][8 * b];
                    xv[j][3] = *(const int4*) &xs[NT + tx + 16 * j][8 * b + 4];
                }
                dx[j] = xds[b][tx + 16 * j];
                if constexpr (MODE == 2) dx2[j] = xds2[b][tx + 16 * j];
            }
#pragma unroll
            for (int m = 0; m < (SW ? 2 : 1); ++m)
#pragma unroll
                for (int i = 0; i < RI; ++i) {
                    const int4 wa = *(const int4*) &ws[m][ty + 16 * i][8 * b], wb = *(const int4*) &ws[m][ty + 16 * i][8 * b + 4];
                    const float wdv = wds[m][b][ty + 16 * i];
#pragma unroll
                    for (int j = 0; j < TJ; ++j) {
                        float part;   // the value multiplied by wdv; modes 0 / 1 keep wdv * dx * I (bitwise)
                        if constexpr (MODE == 0) {
                            int sx = __dp4a(wa.w, xv[j][0].w, __dp4a(wa.z, xv[j][0].z, __dp4a(wa.y, xv[j][0].y, __dp4a(wa.x, xv[j][0].x, 0))));
                            sx = __dp4a(wb.w, xv[j][1].w, __dp4a(wb.z, xv[j][1].z, __dp4a(wb.y, xv[j][1].y, __dp4a(wb.x, xv[j][1].x, sx))));
                            sx <<= 8;
                            sx = __dp4a(wa.w, xv[j][2].w, __dp4a(wa.z, xv[j][2].z, __dp4a(wa.y, xv[j][2].y, __dp4a(wa.x, xv[j][2].x, sx))));
                            sx = __dp4a(wb.w, xv[j][3].w, __dp4a(wb.z, xv[j][3].z, __dp4a(wb.y, xv[j][3].y, __dp4a(wb.x, xv[j][3].x, sx))));
                            part = (float) sx;
                        } else if constexpr (MODE == 3) {
                            int s = __dp2a_lo(xv[j][0].x, wa.x, 0);
                            s = __dp2a_hi(xv[j][0].y, wa.x, s);
                            s = __dp2a_lo(xv[j][0].z, wa.y, s);
                            s = __dp2a_hi(xv[j][0].w, wa.y, s);
                            s = __dp2a_lo(xv[j][1].x, wa.z, s);
                            s = __dp2a_hi(xv[j][1].y, wa.z, s);
                            s = __dp2a_lo(xv[j][1].z, wa.w, s);
                            s = __dp2a_hi(xv[j][1].w, wa.w, s);
                            s = __dp2a_lo(xv[j][2].x, wb.x, s);
                            s = __dp2a_hi(xv[j][2].y, wb.x, s);
                            s = __dp2a_lo(xv[j][2].z, wb.y, s);
                            s = __dp2a_hi(xv[j][2].w, wb.y, s);
                            s = __dp2a_lo(xv[j][3].x, wb.z, s);
                            s = __dp2a_hi(xv[j][3].y, wb.z, s);
                            s = __dp2a_lo(xv[j][3].z, wb.w, s);
                            s = __dp2a_hi(xv[j][3].w, wb.w, s);
                            part = (float) s;
                        } else {
                            int s1 = __dp4a(wa.w, xv[j][0].w, __dp4a(wa.z, xv[j][0].z, __dp4a(wa.y, xv[j][0].y, __dp4a(wa.x, xv[j][0].x, 0))));
                            int s2 = __dp4a(wa.w, xv[j][2].w, __dp4a(wa.z, xv[j][2].z, __dp4a(wa.y, xv[j][2].y, __dp4a(wa.x, xv[j][2].x, 0))));
                            s1 = __dp4a(wb.w, xv[j][1].w, __dp4a(wb.z, xv[j][1].z, __dp4a(wb.y, xv[j][1].y, __dp4a(wb.x, xv[j][1].x, s1))));
                            s2 = __dp4a(wb.w, xv[j][3].w, __dp4a(wb.z, xv[j][3].z, __dp4a(wb.y, xv[j][3].y, __dp4a(wb.x, xv[j][3].x, s2))));
                            if constexpr (MODE == 1) part = (float) ((s1 << 8) + s2);
                            else part = fmaf((float) s2, dx2[j], (float) s1 * dx[j]);
                        }
                        const float f = MODE == 2 ? wdv * part : wdv * dx[j] * part;
                        if (m == 0) acc[i][j] += f;
                        else if constexpr (SW) accu[i][j] += f;
                    }
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RI; ++i)
#pragma unroll
        for (int j = 0; j < TJ; ++j) {
            const int r = r0 + ty + 16 * i, tt = t0 + tx + 16 * j;
            if (r < rows && tt < t) {
                if constexpr (SW) y[(size_t) tt * rows + r] = silu(acc[i][j]) * accu[SW ? i : 0][SW ? j : 0];
                else y[(size_t) tt * rows + r] = acc[i][j];
            }
        }
}
// PS-1..5 (EXPERIMENTS.md; dual.cuh, expert2.cuh): opt-in prompt kernels, all bitwise the kernels they replace. Values are
// read from the environment once; tests and benches set them in-process (wm_ps_set).
//   WM_PS=1      the expected winners together: WM_GR_UPC=8 WM_MMQ_DUAL=8 WM_MOE_DP2=1 (a switch set by name wins over it)
//   WM_MMQ_DUAL  plain GEMMs and SwiGLU on the dual tile: 0 off, 4 / 6 / 8 = at most so many tokens per thread (1 = 8; the
//                tile is then chosen per launch, dual_ts), 104 / 106 / 108 = exactly so many
//   WM_GR_UPC    GatedResidual up projection fused with its combine: the same values
//   WM_ROLL      1: the two blocks of a K step as a loop in the dense GEMMs (half the loop code)
//   WM_MOE_DP2   1: routed experts on DP2A with 32-bit offsets
struct PsSwitch {
    const char *name, *bundle;  // bundle: the value under WM_PS=1
    int v;
};
static PsSwitch g_ps_sw[4] = {{"WM_MMQ_DUAL", "8", -1}, {"WM_GR_UPC", "8", -1}, {"WM_ROLL", "0", -1}, {"WM_MOE_DP2", "1", -1}};
static int ps_sw(int i) {
    PsSwitch& s = g_ps_sw[i];
    if (s.v < 0) {
        const char *e = getenv(s.name), *all = getenv("WM_PS");
        if (e == nullptr && all != nullptr && all[0] == '1') e = s.bundle;
        const int n = e ? atoi(e) : 0;
        s.v = n <= 0 ? 0 : i >= 2 ? 1 : n % 100 == 4 || n % 100 == 6 || n == 108 ? n : 8;
    }
    return s.v;
}
// launches of the opt-in kernels in this process (wm_ps_count): 0 dual GEMM / SwiGLU, 1 fused GatedResidual up, 2 rolled loops,
// 3 DP2A experts: an A/B run can show that its switch took effect
static unsigned long long g_ps_n[4] = {};
static int mmq_dual_on() { return ps_sw(0); }
static int gr_upc_on() { return ps_sw(1); }
static bool roll_on() { return ps_sw(2) != 0; }
static bool moe_dp2_on() { return ps_sw(3) != 0; }

template <bool ACC>
static int mmq_r8(const uint8_t* w, const int8_t* xq, const float* xd, float* y, int rows, int k, int t, cudaStream_t s) {
    const dim3 g((t + NBT - 1) / NBT, (rows + 127) / 128);
    if (roll_on()) ++g_ps_n[2], mmq_r8_k<ACC, 1><<<g, 256, 0, s>>>(w, xq, xd, y, rows, k, t);
    else mmq_r8_k<ACC><<<g, 256, 0, s>>>(w, xq, xd, y, rows, k, t);
    return (int) cudaGetLastError();
}
template <bool SW, int MODE = 0>
int mmq_x2f(const uint8_t* w, const uint8_t* u, const int8_t* q1, const int8_t* q2, const float* xd, float* y, int rows, int k, int t, cudaStream_t s,
            const float* xd2 = nullptr) {
    const dim3 g((t + 31) / 32, (rows + 127) / 128);
    if (roll_on()) ++g_ps_n[2], mmq_x2f_k<8, 2, SW, MODE, 1><<<g, 256, 0, s>>>(w, u, q1, q2, xd, y, rows, k, t, xd2);
    else mmq_x2f_k<8, 2, SW, MODE><<<g, 256, 0, s>>>(w, u, q1, q2, xd, y, rows, k, t, xd2);
    return (int) cudaGetLastError();
}


// ---- MoE grouping. One CTA of 256 threads = experts; pairs <= 32768. T010: ids staged as bytes and compared four at a
// time (one word per 4 pairs, broadcast reads), so larger chunks fit shared memory; same output as the int version.
__global__ void __launch_bounds__(256) moe_sort_k(const int* __restrict__ ids, int np, int* __restrict__ offs, int* __restrict__ perm) {
    extern __shared__ int sids[];
    __shared__ int cnt[257];
    const int e = threadIdx.x;
    for (int i = e; i < np; i += 256) sids[i] = ids[i];
    __syncthreads();
    int c = 0;
    for (int i = 0; i < np; ++i) c += sids[i] == e;
    cnt[e + 1] = c;
    if (e == 0) cnt[0] = 0;
    __syncthreads();
    if (e == 0)
        for (int i = 1; i <= 256; ++i) cnt[i] += cnt[i - 1];
    __syncthreads();
    offs[e] = cnt[e];
    if (e == 255) offs[256] = cnt[256];
    int o = cnt[e];
    for (int i = 0; i < np; ++i)
        if (sids[i] == e) perm[o++] = i;
}

// T010 (sm_70+): the same with pairs <= 32768: ids staged as bytes and compared four at a time (one word per 4 pairs,
// broadcast reads), so larger chunks fit shared memory; same output as moe_sort_k.
__global__ void __launch_bounds__(256) moe_sort8_k(const int* __restrict__ ids, int np, int* __restrict__ offs, int* __restrict__ perm) {
    extern __shared__ uint32_t sw[];   // np / 4 words (np is a multiple of 8)
    __shared__ int cnt[257];
    const int e = threadIdx.x, nw = np / 4;
    for (int i = e; i < nw; i += 256) {
        const int4 v = *(const int4*) (ids + 4 * i);
        sw[i] = (uint32_t) (v.x & 255) | (uint32_t) (v.y & 255) << 8 | (uint32_t) (v.z & 255) << 16 | (uint32_t) v.w << 24;
    }
    __syncthreads();
    const uint32_t pat = (uint32_t) e * 0x01010101u;
    // high bit of every byte equal to e (exact: no borrow between bytes)
    auto eq = [&](uint32_t w) { const uint32_t x = w ^ pat; return ~(((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x | 0x7F7F7F7Fu); };
    int c = 0;
    for (int i = 0; i < nw; ++i) c += __popc(eq(sw[i]));
    cnt[e + 1] = c;
    if (e == 0) cnt[0] = 0;
    __syncthreads();
    if (e == 0)
        for (int i = 1; i <= 256; ++i) cnt[i] += cnt[i - 1];
    __syncthreads();
    offs[e] = cnt[e];
    if (e == 255) offs[256] = cnt[256];
    int o = cnt[e];
    for (int i = 0; i < nw; ++i)
        for (uint32_t m = eq(sw[i]); m; m &= m - 1) perm[o++] = 4 * i + ((__ffs(m) - 1) >> 3);
}

// T016: the same stable grouping over the whole card (moe_sort_k is one CTA on one SM): histograms of 256-pair blocks,
// one scan per expert over the blocks, then each block places its pairs. hist [ceil(np / 256)][256].
__global__ void __launch_bounds__(256) moe_hist_k(const int* __restrict__ ids, int np, int* __restrict__ hist) {
    __shared__ int cnt[256];
    const int t = threadIdx.x, p = blockIdx.x * 256 + t;
    cnt[t] = 0;
    __syncthreads();
    if (p < np) atomicAdd(&cnt[ids[p] & 255], 1);
    __syncthreads();
    hist[p] = cnt[t];
}
__global__ void __launch_bounds__(256) moe_scan_k(int* __restrict__ hist, int nb, int* __restrict__ offs) {
    __shared__ int c[2][256];
    const int e = threadIdx.x;
    int run = 0;
#pragma unroll 4
    for (int b = 0; b < nb; ++b) {
        const int h = hist[b * 256 + e];
        hist[b * 256 + e] = run;
        run += h;
    }
    c[0][e] = run;
    int a = 0;
    for (int d = 1; d < 256; d <<= 1, a ^= 1) {   // inclusive scan over the experts
        __syncthreads();
        c[a ^ 1][e] = c[a][e] + (e >= d ? c[a][e - d] : 0);
    }
    __syncthreads();
    offs[e] = c[a][e] - run;
    if (e == 255) offs[256] = c[a][e];
}
__global__ void __launch_bounds__(256) moe_place_k(const int* __restrict__ ids, int np, const int* __restrict__ hist, const int* __restrict__ offs, int* __restrict__ perm) {
    __shared__ uint32_t sw[64];
    const int t = threadIdx.x, p = blockIdx.x * 256 + t;
    if (t < 64) {
        const int4 v = blockIdx.x * 256 + 4 * t < np ? *(const int4*) (ids + blockIdx.x * 256 + 4 * t) : make_int4(0, 0, 0, 0);
        sw[t] = (uint32_t) (v.x & 255) | (uint32_t) (v.y & 255) << 8 | (uint32_t) (v.z & 255) << 16 | (uint32_t) v.w << 24;
    }
    __syncthreads();
    if (p >= np) return;
    const uint32_t e = (sw[t >> 2] >> (8 * (t & 3))) & 255, pat = e * 0x01010101u;
    auto eq = [&](uint32_t w) { const uint32_t x = w ^ pat; return ~(((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x | 0x7F7F7F7Fu); };
    int r = __popc(eq(sw[t >> 2]) & ((1u << (8 * (t & 3))) - 1));   // equal ids before t in this block
    for (int i = 0; i < (t >> 2); ++i) r += __popc(eq(sw[i]));
    perm[offs[e] + hist[blockIdx.x * 256 + e] + r] = p;
}

// ---- grouped Q6_K x f32 GEMM. CTA: one expert, GM weight rows x GN pairs, K step GK; 256 threads.
// Weights are decoded 16 values per thread (one quad run: 4 x 32-bit loads of ql and of qh, one scale, one d).
constexpr int QKK = 256;
// V7: split Q6_K layout, groups of 8 blocks: 8 x 208-byte bodies (ql, qh, scales), then the 8 fp16 d (1680 bytes per
// group = 210 per block, no padding; bodies 16-byte aligned). gi = the block's index in the whole tensor.
constexpr int GB8 = 1680;
__device__ __forceinline__ const uint8_t* q6s_blk(const uint8_t* base, size_t gi) { return base + (gi >> 3) * GB8 + (gi & 7) * 208; }
__device__ __forceinline__ float q6s_d(const uint8_t* base, size_t gi) {
    return __half2float(__ushort_as_half(__ldg((const uint16_t*) (base + (gi >> 3) * GB8 + 1664) + (gi & 7))));
}
__device__ __forceinline__ void q6k_decode16(const uint8_t* __restrict__ blk, const float dblk, int i0, float* __restrict__ o) {
    // values i0 .. i0 + 15 of the block (i0 % 16 == 0): one half n, one quad, l = l0 .. l0 + 15
    const int n = i0 >> 7, r = i0 & 127, quad = r >> 5, l0 = r & 31;
    const uint32_t* qlp = (const uint32_t*) (blk + 64 * n + (quad & 1) * 32 + l0);
    const uint32_t* qhp = (const uint32_t*) (blk + 128 + 32 * n + l0);
    const int sc = (int) (int8_t) __ldg(blk + 192 + 8 * n + (l0 >> 4) + 2 * quad);
    const float ds = dblk * (float) sc;   // exact
    const int lsh = quad >= 2 ? 4 : 0, hsh = 2 * quad;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t ql = __ldg(qlp + w), qh = __ldg(qhp + w);
        float4 v;
        float* vp = &v.x;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int lo = (ql >> (8 * b + lsh)) & 0xf, hi = (qh >> (8 * b + hsh)) & 3;
            vp[b] = ds * (float) ((lo | (hi << 4)) - 32);   // exact: |d sc q| has <= 24 significant bits
        }
        *(float4*) (o + 4 * w) = v;
    }
}
// RPT rows per thread, PPT pairs per thread; GM = RPT * (256 / (GN / PPT)), threads: tx = pair group, ty = row group
template <bool GATE, int GM, int GN, int GK, int RPT, int PPT>
__global__ void __launch_bounds__(256) moe_gemm_g_k(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const int* __restrict__ offs,
                                                    const int* __restrict__ perm, const float* __restrict__ x, float* __restrict__ out, int m, int k) {
    // GATE: m = ff rows per expert, k = D, x = token rows [t][D], out = a [pairs][m]
    // DOWN: m = D rows per expert, k = ff, x = a [pairs][ff], out = yp [pairs][m]
    constexpr int TX = GN / PPT, TY = 256 / TX;
    static_assert(GM == RPT * TY, "tile");
    static_assert(GM * GK / 16 <= 256 || (GM * GK / 16) % 256 == 0, "decode split");
    __shared__ __align__(16) float ws[GM][GK + 4];
    __shared__ __align__(16) float us[GATE ? GM : 1][GK + 4];
    __shared__ __align__(16) float xs[GN][GK + 4];
    __shared__ int pr[GN];
    const int e = blockIdx.z, r0 = blockIdx.x * GM;
    const int base = offs[e] + blockIdx.y * GN, n = min(GN, offs[e + 1] - base);
    if (n <= 0) return;
    const int tid = threadIdx.x, tx = tid % TX, ty = tid / TX;
    if (tid < GN) pr[tid] = tid < n ? perm[base + tid] : -1;
    const size_t nbk = k / QKK, ge = (size_t) e * m * nbk;
    float acc[RPT][PPT] = {}, accu[GATE ? RPT : 1][PPT] = {};
    __syncthreads();
    for (int k0 = 0; k0 < k; k0 += GK) {
        for (int i = tid; i < GM * GK / 16; i += 256) {
            const int r = i / (GK / 16), c = (i % (GK / 16)) * 16, kk = k0 + c;
            if (r0 + r < m) {
                const size_t gi = ge + (size_t) (r0 + r) * nbk + kk / QKK;
                q6k_decode16(q6s_blk(w1, gi), q6s_d(w1, gi), kk % QKK, &ws[r][c]);
                if constexpr (GATE) q6k_decode16(q6s_blk(w2, gi), q6s_d(w2, gi), kk % QKK, &us[r][c]);
            } else {
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    ws[r][c + q] = 0.f;
                    if constexpr (GATE) us[r][c + q] = 0.f;
                }
            }
        }
        for (int i = tid; i < GN * GK / 4; i += 256) {
            const int j = i / (GK / 4), c = (i % (GK / 4)) * 4, p = pr[j];
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (p >= 0) v = *(const float4*) (GATE ? x + (size_t) (p >> 3) * k + k0 + c : x + (size_t) p * k + k0 + c);
            *(float4*) &xs[j][c] = v;
        }
        __syncthreads();
#pragma unroll 4
        for (int c = 0; c < GK; c += 4) {
            float4 xv[PPT];
#pragma unroll
            for (int j = 0; j < PPT; ++j) xv[j] = *(const float4*) &xs[tx + TX * j][c];
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
                const float4 wv = *(const float4*) &ws[ty + TY * i][c];
#pragma unroll
                for (int j = 0; j < PPT; ++j) acc[i][j] += wv.x * xv[j].x + wv.y * xv[j].y + wv.z * xv[j].z + wv.w * xv[j].w;
                if constexpr (GATE) {
                    const float4 uv = *(const float4*) &us[ty + TY * i][c];
#pragma unroll
                    for (int j = 0; j < PPT; ++j) accu[i][j] += uv.x * xv[j].x + uv.y * xv[j].y + uv.z * xv[j].z + uv.w * xv[j].w;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RPT; ++i)
#pragma unroll
        for (int j = 0; j < PPT; ++j) {
            const int r = r0 + ty + TY * i, p = pr[tx + TX * j];
            if (r < m && p >= 0) out[(size_t) p * m + r] = GATE ? silu(acc[i][j]) * accu[i][j] : acc[i][j];
        }
}

__global__ void moe_combine_k(const float* __restrict__ yp, const float* __restrict__ w, float* __restrict__ y, int t, int dim, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t * dim) return;
    const int tt = i / dim, d = i % dim;
    float s = 0.f;
    for (int j = 0; j < k; ++j) s += w[tt * 8 + j] * yp[((size_t) tt * 8 + j) * dim + d];
    y[i] = s;
}

#include "fgemm.cuh"
// ---- f32 GEMM (PLE projections): tile 64 rows x 32 tokens, K step 32
template <int BM, int BN, typename W = float>
__global__ void __launch_bounds__(256) sgemm_k(const W* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int k, int t) {
    __shared__ __align__(16) float ws[BM][36], xs[BN][36];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int r0 = blockIdx.x * BM, t0 = blockIdx.y * BN;
    float acc[BM / 16][BN / 16] = {};
    for (int k0 = 0; k0 < k; k0 += 32) {
        for (int i = tid; i < BM * 32; i += 256) {
            const int r = i / 32, c = i % 32;
            ws[r][c] = (r0 + r < rows && k0 + c < k) ? ldw(w + (size_t) (r0 + r) * k + k0 + c) : 0.f;
        }
        for (int i = tid; i < BN * 32; i += 256) {
            const int r = i / 32, c = i % 32;
            xs[r][c] = (t0 + r < t && k0 + c < k) ? x[(size_t) (t0 + r) * k + k0 + c] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 32; c += 4) {
            float4 xv[BN / 16];
#pragma unroll
            for (int j = 0; j < BN / 16; ++j) xv[j] = *(const float4*) &xs[tx + 16 * j][c];
#pragma unroll
            for (int i = 0; i < BM / 16; ++i) {
                const float4 wv = *(const float4*) &ws[ty + 16 * i][c];
#pragma unroll
                for (int j = 0; j < BN / 16; ++j) acc[i][j] += wv.x * xv[j].x + wv.y * xv[j].y + wv.z * xv[j].z + wv.w * xv[j].w;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < BM / 16; ++i)
#pragma unroll
        for (int j = 0; j < BN / 16; ++j) {
            const int r = r0 + ty + 16 * i, tt = t0 + tx + 16 * j;
            if (r < rows && tt < t) y[(size_t) tt * rows + r] = acc[i][j];
        }
}

// E113: the same f32 GEMM with a 64 x 128 CTA tile, 4 rows x 8 tokens per thread (2.7x the FMAs per shared load) and
// the next K tile prefetched into registers. Per output the expression is sgemm_k's (four products summed, then added
// to the accumulator, K ascending): bitwise equal. Requires k % 32 == 0 (float4 loads).
template <typename W = float>
__global__ void __launch_bounds__(256) sgemm2_k(const W* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int k, int t) {
    constexpr int TM = 64, TN = 128;
    __shared__ __align__(16) float ws[TM][36], xs[TN][36];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int r0 = blockIdx.x * TM, t0 = blockIdx.y * TN;
    float acc[4][8] = {};
    // loader: float4 index i = tid + 256 h; row = i / 8, column quad = i % 8
    float4 pw[2], px[4];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int i = tid + 256 * h, r = i >> 3, c = (i & 7) * 4;
            pw[h] = r0 + r < rows ? ldw4(w + (size_t) (r0 + r) * k + k0 + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int i = tid + 256 * h, r = i >> 3, c = (i & 7) * 4;
            px[h] = t0 + r < t ? __ldg((const float4*) (x + (size_t) (t0 + r) * k + k0 + c)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < k; k0 += 32) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int i = tid + 256 * h;
            *(float4*) &ws[i >> 3][(i & 7) * 4] = pw[h];
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int i = tid + 256 * h;
            *(float4*) &xs[i >> 3][(i & 7) * 4] = px[h];
        }
        __syncthreads();
        if (k0 + 32 < k) fetch(k0 + 32);
#pragma unroll
        for (int c = 0; c < 32; c += 4) {
            float4 xv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) xv[j] = *(const float4*) &xs[tx + 16 * j][c];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 wv = *(const float4*) &ws[ty + 16 * i][c];
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] += wv.x * xv[j].x + wv.y * xv[j].y + wv.z * xv[j].z + wv.w * xv[j].w;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = r0 + ty + 16 * i, tt = t0 + tx + 16 * j;
            if (r < rows && tt < t) y[(size_t) tt * rows + r] = acc[i][j];
        }
}

// ---- rows helpers (elementwise: bitwise the per-row kernels)
__global__ void hc_inject_rows_k(float* __restrict__ h, const float* __restrict__ o, const float* __restrict__ inj, int t) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t * HC * D) return;
    const int tt = i / (HC * D), j = i % (HC * D);
    h[i] += o[(size_t) tt * D + j % D] * inj[tt * 4 + j / D];
}
// y[t] += sigmoid(lg[t][ne]) * x[t]   (the merged router's shared-expert gate row)
// T040: `put` (mapped host memory, or null) gets the sums too: the exchange's staging copy in the same launch
__global__ void gated_add_rows_k(float* __restrict__ y, const float* __restrict__ x, const float* __restrict__ lg, int rr, int ne, int t, float* __restrict__ put) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t * D) return;
    const float v = y[i] + sigm(lg[(size_t) (i / D) * rr + ne]) * x[i];
    y[i] = v;
    if (put) put[i] = v;
}

// ---- GatedResidual over a chunk (A4). Same per-row math as hc_gated_residual.cu (norm / quantise identical to
// gr_norm_k with T = 1; down and up as DP4A GEMMs over the full K instead of per-group split-K partials).
constexpr int R = 256, H = HC * D, NB_H = H / 32, NB_R = R / 32;
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// grid (HC groups, t rows): n = h * rstd * gamma per 2048-group -> int8 per 32 (xq [t][H], xd [t][NB_H]), rstd [t][HC]
// E112: with `o` set, the previous sub-layer's inject h += o * inj (hc_inject_rows_k) is applied first and written
// back (same per-element FMA: bitwise), saving a pass over h
// PP-3 (P2 = 1): also plane 2 at the fixed scale d1 / 256 into xq2 [t][H]; PP-7 (P2 = 2): plane 2 at the adaptive
// scale (E091: d2 = max |r| / 127 per 32-block, as quant2_k) into xq2, its scales into xd2 [t][NB_H]
template <int P2 = 0>
__global__ void __launch_bounds__(256) gr_norm_rows_k(float* __restrict__ h, const float* __restrict__ nw, float* __restrict__ rstd, float eps,
                                                      int8_t* __restrict__ xqg, float* __restrict__ xdg, const float* __restrict__ o = nullptr,
                                                      const float* __restrict__ inj = nullptr, int8_t* __restrict__ xq2 = nullptr,
                                                      float* __restrict__ xd2 = nullptr) {
    constexpr int NB_G = D / 32;
    __shared__ float ssw[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = blockIdx.x, t = blockIdx.y;
    const int off = g * D + tid * 8;
    const float4 nw0 = __ldg((const float4*) (nw + off)), nw1 = __ldg((const float4*) (nw + off + 4));
    float n[8];
    const float4 a = *(const float4*) (h + (size_t) t * H + off), b = *(const float4*) (h + (size_t) t * H + off + 4);
    n[0] = a.x; n[1] = a.y; n[2] = a.z; n[3] = a.w; n[4] = b.x; n[5] = b.y; n[6] = b.z; n[7] = b.w;
    if (o != nullptr) {
        const float iv = inj[t * 4 + g];
        const float4 oa = __ldg((const float4*) (o + (size_t) t * D + tid * 8)), ob = __ldg((const float4*) (o + (size_t) t * D + tid * 8 + 4));
        const float ov[8] = {oa.x, oa.y, oa.z, oa.w, ob.x, ob.y, ob.z, ob.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) n[j] += ov[j] * iv;
        *(float4*) (h + (size_t) t * H + off) = make_float4(n[0], n[1], n[2], n[3]);
        *(float4*) (h + (size_t) t * H + off + 4) = make_float4(n[4], n[5], n[6], n[7]);
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) ss += n[j] * n[j];
    ss = wsum(ss);
    if (lane == 0) ssw[warp] = ss;
    __syncthreads();
    const float w8[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
    ss = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) ss += ssw[w];
    const float r = rsqrtf(ss / (float) D + eps);
    if (tid == 0) rstd[t * HC + g] = r;
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        n[j] *= r * w8[j];
        amax = fmaxf(amax, fabsf(n[j]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
    int q[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int b0 = __float2int_rn(n[4 * k] * id) & 0xff, b1 = __float2int_rn(n[4 * k + 1] * id) & 0xff;
        const int b2 = __float2int_rn(n[4 * k + 2] * id) & 0xff, b3 = __float2int_rn(n[4 * k + 3] * id) & 0xff;
        q[k] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    *(int2*) (xqg + (size_t) t * H + off) = make_int2(q[0], q[1]);
    if ((tid & 3) == 0) xdg[t * NB_H + g * NB_G + (tid >> 2)] = d;
    if constexpr (P2 == 2) {
        float rr[8], a2 = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            rr[j] = n[j] - (float) __float2int_rn(n[j] * id) * d;
            a2 = fmaxf(a2, fabsf(rr[j]));
        }
        a2 = fmaxf(a2, __shfl_xor_sync(0xffffffffu, a2, 1));
        a2 = fmaxf(a2, __shfl_xor_sync(0xffffffffu, a2, 2));
        const float d2 = a2 / 127.f, i2 = d2 != 0.f ? 1.f / d2 : 0.f;
        int q2[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            int word = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) word |= (max(-127, min(127, __float2int_rn(rr[4 * k + e] * i2))) & 0xff) << (8 * e);
            q2[k] = word;
        }
        *(int2*) (xq2 + (size_t) t * H + off) = make_int2(q2[0], q2[1]);
        if ((tid & 3) == 0) xd2[t * NB_H + g * NB_G + (tid >> 2)] = d2;
    }
    if constexpr (P2 == 1) {
        const float i2 = id * 256.f;
        int q2[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            int word = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float v = n[4 * k + e];
                const float r = v - (float) __float2int_rn(v * id) * d;
                word |= (max(-128, min(127, __float2int_rn(r * i2))) & 0xff) << (8 * e);
            }
            q2[k] = word;
        }
        *(int2*) (xq2 + (size_t) t * H + off) = make_int2(q2[0], q2[1]);
    }
}
// grid t, 128 threads: inj [t][4] = 2 sigmoid(W_inj . n / 4), W_inj native Q8_0 [4][H]
template <int P2 = 0>
__global__ void __launch_bounds__(128) gr_inj_rows_k(const uint8_t* __restrict__ wi, const int8_t* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ inj,
                                                     const int8_t* __restrict__ xq2 = nullptr, const float* __restrict__ xd2 = nullptr) {
    const int t = blockIdx.x, row = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc = 0.f;
    for (int b = lane; b < NB_H; b += 32) {
        const uint8_t* blk = wi + ((size_t) row * NB_H + b) * 34;
        const float dw = __half2float(__ushort_as_half(*(const unsigned short*) blk));
        const unsigned short* q16 = (const unsigned short*) (blk + 2);
        const int4 xa = __ldg((const int4*) (xq + (size_t) t * H + b * 32)), xb = __ldg((const int4*) (xq + (size_t) t * H + b * 32 + 16));
        const int xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        int s = 0, wv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) wv[i] = (int) __ldg(q16 + 2 * i) | ((int) __ldg(q16 + 2 * i + 1) << 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) s = __dp4a(wv[i], xv[i], s);
        if constexpr (P2 == 2) {   // PP-7: adaptive plane 2, its own scale
            const int4 ya = __ldg((const int4*) (xq2 + (size_t) t * H + b * 32)), yb = __ldg((const int4*) (xq2 + (size_t) t * H + b * 32 + 16));
            const int yv[8] = {ya.x, ya.y, ya.z, ya.w, yb.x, yb.y, yb.z, yb.w};
            int s2 = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) s2 = __dp4a(wv[i], yv[i], s2);
            acc += dw * fmaf((float) s2, xd2[(size_t) t * NB_H + b], (float) s * xd[(size_t) t * NB_H + b]);
        } else if constexpr (P2 == 1) {   // PP-3: I = 256 dot(w, q1) + dot(w, q2) at d1 / 256
            const int4 ya = __ldg((const int4*) (xq2 + (size_t) t * H + b * 32)), yb = __ldg((const int4*) (xq2 + (size_t) t * H + b * 32 + 16));
            const int yv[8] = {ya.x, ya.y, ya.z, ya.w, yb.x, yb.y, yb.z, yb.w};
            s <<= 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) s = __dp4a(wv[i], yv[i], s);
            acc += dw * (xd[(size_t) t * NB_H + b] * (1.f / 256.f)) * (float) s;
        } else {
            acc += dw * xd[(size_t) t * NB_H + b] * (float) s;
        }
    }
    acc = wsum(acc);
    if (lane == 0) inj[t * HC + row] = 2.f * sigm(acc / (float) HC);
}
// grid t, 256 threads: v = silu(pre / 4) -> int8 per 32 (tq [t][R], td [t][NB_R])
template <int P2 = 0>
__global__ void __launch_bounds__(256) gr_mid_rows_k(const float* __restrict__ pre, int8_t* __restrict__ tq, float* __restrict__ td, int8_t* __restrict__ tq2 = nullptr,
                                                     float* __restrict__ td2 = nullptr) {
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float a = pre[(size_t) t * R + tid] / (float) HC;
    const float v = a * sigm(a);
    const float amax = wmax(fabsf(v));
    const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
    tq[(size_t) t * R + tid] = (int8_t) __float2int_rn(v * id);
    if (lane == 0) td[t * NB_R + warp] = d;
    if constexpr (P2 == 2) {   // PP-7: adaptive plane 2
        const float r = v - (float) __float2int_rn(v * id) * d;
        const float d2 = wmax(fabsf(r)) / 127.f, i2 = d2 != 0.f ? 1.f / d2 : 0.f;
        tq2[(size_t) t * R + tid] = (int8_t) max(-127, min(127, __float2int_rn(r * i2)));
        if (lane == 0) td2[t * NB_R + warp] = d2;
    }
    if constexpr (P2 == 1) {
        const float r = v - (float) __float2int_rn(v * id) * d;
        tq2[(size_t) t * R + tid] = (int8_t) max(-128, min(127, __float2int_rn(r * (id * 256.f))));
    }
}
// grid (D / 256, t): x[t][d] = mean_s sigmoid(gl[t][s D + d]) * h[t][s D + d] * rstd[t][s] * gamma[s D + d]
__global__ void __launch_bounds__(256) gr_comb_rows_k(const float* __restrict__ gl, const float* __restrict__ h, const float* __restrict__ rstd,
                                                      const float* __restrict__ nw, float* __restrict__ x) {
    const int t = blockIdx.y, col = blockIdx.x * 256 + threadIdx.x;
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const int row = s * D + col;
        const float n = h[(size_t) t * H + row] * rstd[t * HC + s] * nw[row];
        acc += sigm(gl[(size_t) t * H + row]) * n;
    }
    x[(size_t) t * D + col] = acc / (float) HC;
}

// ---- B-pass (prefill experts, E092): grouped Q6_K x int8 DP4A, activations as two int8 planes (x ~ q1 d1 + q2 d2,
// relative residual ~1/127^2: near-exact, as WM_ACT=x2). Weights unpacked 4 at a time (ql / qh bit fields of four
// consecutive l), so the inner product is integer per 16-value sub-block, scaled by d * sc and the plane scales.
// CTA: one (expert, NT-pair tile) from a device tile list, 2 x 64 rows; thread = (row slot, quarter of the 256 block).
__global__ void __launch_bounds__(256) quant2_k(const float* __restrict__ x, int n32, int8_t* __restrict__ q1, int8_t* __restrict__ q2,
                                                float* __restrict__ d1, float* __restrict__ d2, int fixed = 0) {
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= n32) return;
    const float v = x[(size_t) b * 32 + lane];
    const float a1 = wmax(fabsf(v)), s1 = a1 / 127.f, i1 = s1 != 0.f ? 1.f / s1 : 0.f;
    const int u = __float2int_rn(v * i1);
    const float r = v - (float) u * s1;
    // E107 (`fixed`): residual scale exactly s1 / 256 (|r| <= s1 / 2 -> levels within +-128, clamped to 127), so the
    // two planes combine in integers: dot = 256 dot1 + dot2 at scale s1 / 256
    const float a2 = wmax(fabsf(r)), s2 = fixed ? s1 * (1.f / 256.f) : a2 / 127.f, i2 = s2 != 0.f ? 1.f / s2 : 0.f;
    q1[(size_t) b * 32 + lane] = (int8_t) u;
    q2[(size_t) b * 32 + lane] = (int8_t) max(-127, min(127, __float2int_rn(r * i2)));
    if (lane == 0) {
        d1[b] = s1;
        d2[b] = s2;
    }
}
// tile list: (expert, first pair) per NT pairs of each expert, count in *nt
__global__ void moe_tiles_k(const int* __restrict__ offs, int nt, int2* __restrict__ tiles, int* __restrict__ ntiles) {
    __shared__ int c[257];
    const int e = threadIdx.x;
    const int n = offs[e + 1] - offs[e];
    c[e + 1] = (n + nt - 1) / nt;
    if (e == 0) c[0] = 0;
    __syncthreads();
    if (e == 0) {
        for (int i = 1; i <= 256; ++i) c[i] += c[i - 1];
        *ntiles = c[256];
    }
    __syncthreads();
    for (int i = 0; i < c[e + 1] - c[e]; ++i) tiles[c[e] + i] = make_int2(e, offs[e] + i * nt);
}
__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) { return __ldg((const unsigned int*) p); }
template <bool GATE, int NT, bool Q8 = false, bool FUSED = false, bool PL = false>
__global__ void __launch_bounds__(256) moe_dp4a_k(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const int* __restrict__ offs,
                                                  const int* __restrict__ perm, const int2* __restrict__ tiles, const int* __restrict__ ntiles,
                                                  const int8_t* __restrict__ xq1, const int8_t* __restrict__ xq2, const float* __restrict__ xd1,
                                                  const float* __restrict__ xd2, float* __restrict__ out, int m, int k, size_t blob = 0) {
    // E100 (Q8): native Q8_0 drafter blobs (34-byte blocks): GATE w1 = blob base (gate rows, then up rows);
    //            DOWN w1 = blob base + down offset. AQ5 (PL): the trunk's, codes and scales apart (tc.cuh, TcF8). Same thread layout: weight block 4h + r, bytes l0 .. l0 + 15.
    // GATE: m = ff rows, k = D, x rows = tokens (pair >> 3), out = a [pairs][m] = silu(g) u
    // DOWN: m = D rows, k = ff, x rows = pairs, out = yp [pairs][m]
    // weight sets per thread: GATE (gate, up) of one row; DOWN two rows (slot, slot + 64). Each x load serves both.
    constexpr int NW = 2, CR = GATE ? 64 : 128;
    if ((int) blockIdx.y >= *ntiles) return;
    const int2 tl = tiles[blockIdx.y];
    const int e = tl.x, base = tl.y, n = min(NT, offs[e + 1] - base);
    __shared__ __align__(16) int x1s[NT][64], x2s[NT][64];
    __shared__ float d1s[NT][8], d2s[NT][8];
    __shared__ int xr[NT], pr[NT];
    const int tid = threadIdx.x, slot = tid >> 2, q = tid & 3, h = q >> 1, l0 = (q & 1) * 16;
    if (tid < NT) {
        const int p = tid < n ? perm[base + tid] : -1;
        pr[tid] = p;
        xr[tid] = p < 0 ? -1 : (GATE ? p >> 3 : p);
    }
    const int nb = k / QKK;
    const int row0 = blockIdx.x * CR + slot;
    const uint8_t* wp[NW];
    const uint8_t* sp[NW];   // PL: a row's scales
    const uint8_t* wb[NW];   // V7: tensor base and first block index of each weight row (split layout)
    size_t gw[NW];
    bool ok[NW];
    const size_t rb8 = (size_t) (k / 32) * 34;
    if constexpr (Q8) {
        wp[0] = w1 + (size_t) e * blob + (size_t) row0 * rb8;
        wp[1] = wp[0] + (GATE ? (size_t) m : (size_t) 64) * rb8;
        ok[0] = row0 < m;
        ok[1] = GATE ? row0 < m : row0 + 64 < m;
        if constexpr (PL) {
#pragma unroll
            for (int a = 0; a < NW; ++a) {
                const size_t at = (size_t) (row0 + (GATE ? a * m : a * 64 + 2 * m)) * k;
                wp[a] = w1 + (size_t) e * blob + at;
                sp[a] = w1 + (size_t) e * blob + blob / 34 * 32 + at / 16;
            }
        }
    } else if constexpr (GATE) {
        wb[0] = w1, wb[1] = w2;
        gw[0] = gw[1] = ((size_t) e * m + row0) * nb;
        ok[0] = ok[1] = row0 < m;
    } else {
        wb[0] = wb[1] = w1;
        gw[0] = ((size_t) e * m + row0) * nb;
        gw[1] = ((size_t) e * m + row0 + 64) * nb;
        ok[0] = row0 < m;
        ok[1] = row0 + 64 < m;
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
            // Q6R-2: transposed tile, the four q-groups of one sub-block r contiguous (word 32h + 8r + 4lq + e at
            // 16r + 8h + 4lq + e). The production layout put groups h = 0 and h = 1 32 words apart, on the same banks:
            // every LDS.128 below was a 2-way bank conflict (11.0 vs 4.8 SM cycles, bench/kern/hwpeak2.cu)
            const int sw = ((w & 24) << 1) | ((w & 32) >> 2) | (w & 7);
            x1s[j][sw] = v1;
            x2s[j][sw] = v2;
        }
        if (tid < NT * 8) {
            const int j = tid >> 3, b = tid & 7, r = xr[j];
            d1s[j][b] = r >= 0 ? xd1[(size_t) r * (k / 32) + kb * 8 + b] : 0.f;
            d2s[j][b] = r >= 0 ? xd2[(size_t) r * (k / 32) + kb * 8 + b] : 0.f;
        }
        int W[NW][4][4];
        float ws[NW][4];
#pragma unroll
        for (int a = 0; a < NW; ++a) {
            if (!ok[a]) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    ws[a][r] = 0.f;
#pragma unroll
                    for (int c = 0; c < 4; ++c) W[a][r][c] = 0;
                }
                continue;
            }
            if constexpr (Q8) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if constexpr (PL) {
                        ws[a][r] = __half2float(__ushort_as_half(__ldg((const uint16_t*) sp[a] + q8_si(kb * 8 + 4 * h + r, k / 32))));
#pragma unroll
                        for (int c = 0; c < 4; ++c) W[a][r][c] = (int) ld32u(wp[a] + (size_t) kb * 256 + 32 * (4 * h + r) + l0 + 4 * c);
                        continue;
                    }
                    const uint8_t* b8 = wp[a] + (size_t) (kb * 8 + 4 * h + r) * 34;
                    ws[a][r] = __half2float(__ushort_as_half(__ldg((const uint16_t*) b8)));
                    if (r & 1) {  // odd block: quants 4-byte aligned
#pragma unroll
                        for (int c = 0; c < 4; ++c) W[a][r][c] = (int) ld32u(b8 + 2 + l0 + 4 * c);
                    } else {      // even block: 2 bytes past alignment
                        uint32_t v[5];
#pragma unroll
                        for (int c = 0; c < 5; ++c) v[c] = ld32u(b8 + l0 + 4 * c);
#pragma unroll
                        for (int c = 0; c < 4; ++c) W[a][r][c] = (int) __funnelshift_r(v[c], v[c + 1], 16);
                    }
                }
                continue;
            }
            const uint8_t* blk = q6s_blk(wb[a], gw[a] + kb);
            const float d = q6s_d(wb[a], gw[a] + kb);
#pragma unroll
            for (int r = 0; r < 4; ++r) ws[a][r] = d * (float) (int8_t) __ldg(blk + 192 + 8 * h + (l0 >> 4) + 2 * r);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t A = ld32u(blk + 64 * h + l0 + 4 * c), B = ld32u(blk + 64 * h + 32 + l0 + 4 * c);
                const uint32_t H = ld32u(blk + 128 + 32 * h + l0 + 4 * c);
                W[a][0][c] = (int) __vsub4((A & 0x0F0F0F0Fu) | ((H << 4) & 0x30303030u), 0x20202020u);
                W[a][1][c] = (int) __vsub4((B & 0x0F0F0F0Fu) | ((H << 2) & 0x30303030u), 0x20202020u);
                W[a][2][c] = (int) __vsub4(((A >> 4) & 0x0F0F0F0Fu) | (H & 0x30303030u), 0x20202020u);
                W[a][3][c] = (int) __vsub4(((B >> 4) & 0x0F0F0F0Fu) | ((H >> 2) & 0x30303030u), 0x20202020u);
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            if (j >= n) break;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int xo = 16 * r + 8 * h + (l0 >> 2);  // Q6R-2 transposed tile (see the staging loop)
                const int4 x1 = *(const int4*) &x1s[j][xo], x2 = *(const int4*) &x2s[j][xo];
                const float s1 = d1s[j][4 * h + r], s2 = d2s[j][4 * h + r];
#pragma unroll
                for (int a = 0; a < NW; ++a) {
                    const int i1 = __dp4a(W[a][r][3], x1.w, __dp4a(W[a][r][2], x1.z, __dp4a(W[a][r][1], x1.y, __dp4a(W[a][r][0], x1.x, 0))));
                    if constexpr (FUSED) {
                        const int ii = __dp4a(W[a][r][3], x2.w, __dp4a(W[a][r][2], x2.z, __dp4a(W[a][r][1], x2.y, __dp4a(W[a][r][0], x2.x, i1 << 8))));
                        acc[a][j] = fmaf(ws[a][r] * s2, (float) ii, acc[a][j]);
                    } else {
                        const int i2 = __dp4a(W[a][r][3], x2.w, __dp4a(W[a][r][2], x2.z, __dp4a(W[a][r][1], x2.y, __dp4a(W[a][r][0], x2.x, 0))));
                        acc[a][j] = fmaf(ws[a][r], fmaf(s1, i2f(i1), s2 * i2f(i2)), acc[a][j]);
                    }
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
            } else {
                if (ok[0]) out[(size_t) pr[j] * m + row0] = v[0];
                if (ok[1]) out[(size_t) pr[j] * m + row0 + 64] = v[1];
            }
        }
    }
}

// ---- Q6R-3/Q6R-4 (WM_MOE_R, default on): register-pipelined variants of the FUSED Q6_K path above, bitwise equal to
// it (each output is the same float sequence; checked in bench/kern/moe_bench.cu MOE_R=1 on real layer-20 weights).
// Shared pieces: the transposed activation tile (Q6R-2); one LDG.128 each for ql (A, B) and qh (H) and one LDG.64 for
// the scales; the decode 4 (q - 32) = ((q ^ 32) << 2) as int8 (bits 6, 7 of q ^ 32 are zero, so no carry between
// bytes) with the 4 taken back exactly from the scale (power of two: float(4 ii) = 4 float(ii), (ws / 4) s2 exact).
struct Q6Raw {
    int4 A, B, H;
    uint2 S;
    unsigned short D;
};
__device__ __forceinline__ void q6r_fetch(Q6Raw& R, const uint8_t* base, size_t gi, int h, int l0) {
    const uint8_t* blk = q6s_blk(base, gi);
    R.A = __ldg((const int4*) (blk + 64 * h + l0));
    R.B = __ldg((const int4*) (blk + 64 * h + 32 + l0));
    R.H = __ldg((const int4*) (blk + 128 + 32 * h + l0));
    R.S = __ldg((const uint2*) (blk + 192 + 8 * h));
    R.D = __ldg((const unsigned short*) (base + (gi >> 3) * GB8 + 1664) + (gi & 7));
}
__device__ __forceinline__ void q6r_decode(const Q6Raw& R, int l0, int (&W)[4][4], float (&ws)[4]) {
    const float d = __half2float(__ushort_as_half(R.D));
    const int lq = l0 >> 4;
#pragma unroll
    for (int r = 0; r < 4; ++r) ws[r] = d * (float) (int8_t) ((r < 2 ? R.S.x : R.S.y) >> (8 * (lq + 2 * (r & 1)))) * 0.25f;
    const uint32_t Av[4] = {(uint32_t) R.A.x, (uint32_t) R.A.y, (uint32_t) R.A.z, (uint32_t) R.A.w};
    const uint32_t Bv[4] = {(uint32_t) R.B.x, (uint32_t) R.B.y, (uint32_t) R.B.z, (uint32_t) R.B.w};
    const uint32_t Hv[4] = {(uint32_t) R.H.x, (uint32_t) R.H.y, (uint32_t) R.H.z, (uint32_t) R.H.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint32_t A = Av[c], B = Bv[c], H = Hv[c];
        W[0][c] = (int) ((((A & 0x0F0F0F0Fu) | ((H << 4) & 0x30303030u)) ^ 0x20202020u) << 2);
        W[1][c] = (int) ((((B & 0x0F0F0F0Fu) | ((H << 2) & 0x30303030u)) ^ 0x20202020u) << 2);
        W[2][c] = (int) (((((A >> 4) & 0x0F0F0F0Fu) | (H & 0x30303030u)) ^ 0x20202020u) << 2);
        W[3][c] = (int) (((((B >> 4) & 0x0F0F0F0Fu) | ((H >> 2) & 0x30303030u)) ^ 0x20202020u) << 2);
    }
}
__device__ __forceinline__ int q6r_st(int w) { return ((w & 24) << 1) | ((w & 32) >> 2) | (w & 7); }  // tile store
// activation words of NT pairs for one K block into registers (word i = tid + 256 u of the tile), prefetched
template <int NT, bool GATE> struct XPre {
    static constexpr int NI = NT * 64 / 256;
    int v1[NI], v2[NI];
    float d = 0.f;
    __device__ __forceinline__ void fetch(const int* xr, const int8_t* xq1, const int8_t* xq2, const float* xd2, int k, int kb, int tid) {
#pragma unroll
        for (int u = 0; u < NI; ++u) {
            const int i = tid + 256 * u, j = i >> 6, w = i & 63, r = xr[j];
            v1[u] = r >= 0 ? __ldg((const int*) (xq1 + (size_t) r * k + kb * QKK) + w) : 0;
            v2[u] = r >= 0 ? __ldg((const int*) (xq2 + (size_t) r * k + kb * QKK) + w) : 0;
        }
        if (tid < NT * 8) {
            const int r = xr[tid >> 3];
            d = r >= 0 ? xd2[(size_t) r * (k / 32) + kb * 8 + (tid & 7)] : 0.f;
        }
    }
    __device__ __forceinline__ void store(int (*x1s)[64], int (*x2s)[64], float (*d2s)[8], int tid) const {
#pragma unroll
        for (int u = 0; u < NI; ++u) {
            const int i = tid + 256 * u;
            x1s[i >> 6][q6r_st(i & 63)] = v1[u];
            x2s[i >> 6][q6r_st(i & 63)] = v2[u];
        }
        if (tid < NT * 8) d2s[tid >> 3][tid & 7] = d;
    }
};
// one K block of products for the thread's two weight rows and n <= NT pairs (the production FUSED combine)
template <int NT>
__device__ __forceinline__ void q6r_block(const int (*x1s)[64], const int (*x2s)[64], const float (*d2s)[8], const int (&W)[2][4][4],
                                          const float (&ws)[2][4], int n, int h, int l0, float (&acc)[2][NT]) {
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        if (j >= n) break;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int xo = 16 * r + 8 * h + (l0 >> 2);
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
// Q6R-3: tiles of NT pairs (8: the prefetch registers fit 2 CTAs/SM without spills), the next K block's weight and
// activation words loaded while the current one is computed. gate_up, and down when ff > 256 per card.
template <bool GATE, int NT>
__global__ void __launch_bounds__(256, 2) moe_q6pf_k(const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const int* __restrict__ offs,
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
        xr[tid] = p < 0 ? -1 : (GATE ? p >> 3 : p);
    }
    const int nb = k / QKK;
    const int row0 = blockIdx.x * (GATE ? 64 : 128) + slot;
    const uint8_t* wb[2];
    size_t gw[2];
    bool ok[2];
    if constexpr (GATE) {
        wb[0] = w1, wb[1] = w2;
        gw[0] = gw[1] = ((size_t) e * m + row0) * nb;
        ok[0] = ok[1] = row0 < m;
    } else {
        wb[0] = wb[1] = w1;
        gw[0] = ((size_t) e * m + row0) * nb;
        gw[1] = ((size_t) e * m + row0 + 64) * nb;
        ok[0] = row0 < m;
        ok[1] = row0 + 64 < m;
    }
    Q6Raw R[2];
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        R[a].A = R[a].B = R[a].H = make_int4(0, 0, 0, 0), R[a].S = make_uint2(0, 0), R[a].D = 0;
        if (ok[a]) q6r_fetch(R[a], wb[a], gw[a], h, l0);
    }
    __syncthreads();  // xr
    XPre<NT, GATE> X;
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
        if (kb + 1 < nb) {
#pragma unroll
            for (int a = 0; a < 2; ++a)
                if (ok[a]) q6r_fetch(R[a], wb[a], gw[a] + kb + 1, h, l0);
            X.fetch(xr, xq1, xq2, xd2, k, kb + 1, tid);
        }
        __syncthreads();
        q6r_block<NT>(x1s, x2s, d2s, W, ws, n, h, l0, acc);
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
        if (q == 0 && j < n) {
            if constexpr (GATE) {
                if (ok[0]) out[(size_t) pr[j] * m + row0] = silu(v[0]) * v[1];
            } else {
                if (ok[0]) out[(size_t) pr[j] * m + row0] = v[0];
                if (ok[1]) out[(size_t) pr[j] * m + row0 + 64] = v[1];
            }
        }
    }
}
// Q6R-4: expert-major down for one Q6_K block per row (ff = 256 per card): a CTA takes a super-tile (up to Q6R_S pairs
// of one expert) for 128 rows, decodes its weights once and runs the pairs in chunks of NT, the next chunk's
// activations prefetched into registers.
constexpr int Q6R_S = 128;
template <int NT>
__global__ void __launch_bounds__(256, 2) moe_q6em_k(const uint8_t* __restrict__ w1, const int* __restrict__ offs, const int* __restrict__ perm,
                                                     const int2* __restrict__ stl, const int* __restrict__ nst, const int8_t* __restrict__ xq1,
                                                     const int8_t* __restrict__ xq2, const float* __restrict__ xd2, float* __restrict__ out, int m, int k) {
    if ((int) blockIdx.y >= *nst) return;
    const int2 tl = stl[blockIdx.y];
    const int e = tl.x, p0 = tl.y, p1 = min(tl.y + Q6R_S, offs[e + 1]);
    __shared__ __align__(16) int x1s[NT][64], x2s[NT][64];
    __shared__ __align__(16) float d2s[NT][8];
    __shared__ int xr[2][NT];
    const int tid = threadIdx.x, slot = tid >> 2, q = tid & 3, h = q >> 1, l0 = (q & 1) * 16;
    const int row0 = blockIdx.x * 128 + slot;
    const bool ok[2] = {row0 < m, row0 + 64 < m};
    int W[2][4][4];
    float ws[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        Q6Raw R;
        R.A = R.B = R.H = make_int4(0, 0, 0, 0), R.S = make_uint2(0, 0), R.D = 0;
        if (ok[a]) q6r_fetch(R, w1, (size_t) e * m + row0 + 64 * a, h, l0);
        q6r_decode(R, l0, W[a], ws[a]);
    }
    if (tid < NT) xr[0][tid] = p0 + tid < p1 ? perm[p0 + tid] : -1;
    __syncthreads();
    XPre<NT, false> X;
    X.fetch(xr[0], xq1, xq2, xd2, k, 0, tid);
    int buf = 0;
    for (int base = p0; base < p1; base += NT, buf ^= 1) {
        const int n = min(NT, p1 - base);
        __syncthreads();  // the previous chunk's tile and pair list are no longer read
        X.store(x1s, x2s, d2s, tid);
        if (tid < NT) xr[buf ^ 1][tid] = base + NT + tid < p1 ? perm[base + NT + tid] : -1;
        __syncthreads();
        if (base + NT < p1) X.fetch(xr[buf ^ 1], xq1, xq2, xd2, k, 0, tid);
        // one pair at a time: two accumulators live (one K block, so each pair's sum is complete here)
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            if (j >= n) break;
            float acc[2] = {0.f, 0.f};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int xo = 16 * r + 8 * h + (l0 >> 2);
                const int4 x1 = *(const int4*) &x1s[j][xo], x2 = *(const int4*) &x2s[j][xo];
                const float s2 = d2s[j][4 * h + r];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    const int i1 = __dp4a(W[a][r][3], x1.w, __dp4a(W[a][r][2], x1.z, __dp4a(W[a][r][1], x1.y, __dp4a(W[a][r][0], x1.x, 0))));
                    const int ii = __dp4a(W[a][r][3], x2.w, __dp4a(W[a][r][2], x2.z, __dp4a(W[a][r][1], x2.y, __dp4a(W[a][r][0], x2.x, i1 << 8))));
                    acc[a] = fmaf(ws[a][r] * s2, (float) ii, acc[a]);
                }
            }
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                float v = acc[a];
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                if (q == 0 && ok[a]) out[(size_t) xr[buf][j] * m + row0 + 64 * a] = v;
            }
        }
    }
}
#include "tc.cuh"
#include "dual.cuh"
#include "expert2.cuh"
struct DpScratch {
    int8_t *q1 = nullptr, *q2 = nullptr;
    float *d1 = nullptr, *d2 = nullptr;
    int2* tiles = nullptr;
    int* nt = nullptr;
    int2* stiles = nullptr;  // Q6R-4 down super-tiles
    int* nst = nullptr;
    size_t cap = 0, tcap = 0;
};
// T022: two slots per device (main stream, side stream), selected by wm_dp_scratch_slot: the drafter's split experts run on
// card 1's side stream while the trunk's next prompt chunk runs on its main stream
static DpScratch g_dp[8][2];
static int g_dp_slot = 0;
static int dp_grow(size_t elems, size_t ntiles) {
    int dev = 0;
    cudaGetDevice(&dev);
    DpScratch& s = g_dp[dev][g_dp_slot];
    if (elems > s.cap) {
        cudaFree(s.q1); cudaFree(s.q2); cudaFree(s.d1); cudaFree(s.d2);
        if (cudaMalloc(&s.q1, elems) || cudaMalloc(&s.q2, elems) || cudaMalloc(&s.d1, elems / 8) || cudaMalloc(&s.d2, elems / 8)) return 2;
        s.cap = elems;
    }
    if (ntiles > s.tcap) {
        cudaFree(s.tiles); cudaFree(s.nt); cudaFree(s.stiles); cudaFree(s.nst);
        if (cudaMalloc(&s.tiles, ntiles * sizeof(int2)) || cudaMalloc(&s.nt, sizeof(int)) || cudaMalloc(&s.stiles, ntiles * sizeof(int2)) ||
            cudaMalloc(&s.nst, sizeof(int)))
            return 2;
        s.tcap = ntiles;
    }
    return 0;
}
// Q6R-3/4: the register-pipelined FUSED Q6_K expert kernels (WM_MOE_R=0: the tiled kernels above). Bitwise equal.
static int moe_r_on() {
    static int on = -1;
    if (on < 0) {
        const char* v = getenv("WM_MOE_R");
        on = !(v && v[0] == '0');
    }
    return on;
}
static int moe_fused2() {
    static int on = -1;
    if (on < 0) {
        const char* v = getenv("WM_MOE_FUSED2");
        on = !(v && v[0] == '0');
    }
    return on;
}
static int moe_dp4a_mode() {
    static int on = -1;
    if (on < 0) {
        const char* v = getenv("WM_MOE_DP4A");
        on = !(v && v[0] == '0');
    }
    return on;
}
}  // namespace

extern "C" int wm_act_passes();
extern "C" int wm_act_np(const void* w);
extern "C" int wm_act_np_at(const void* w, const char* fn);
extern "C" int wm_qx_plane2(const int8_t* q, const int8_t** q2, const float** d2);
extern "C" int wm_act_fixed();
namespace {
// X2P-3 (WM_ACT=x2): the chunk GEMMs read both activation planes that quantize_x_q8 wrote into the registered buffer
// (E091: x = d1 q1 + d2 q2, plane-2 scale adaptive): y = W (d1 q1) + W (d2 q2), the second GEMM accumulating.
// Same planes and products as the window kernels; the float summation order differs (not bitwise to windows).
bool chunk_x2() { return wm_act_passes() == 2; }   // not cached: PS-7 switches early prompt chunks to one plane
// PP-7 (`WM_X2_GEMM`, adaptive x2 only): `fused` (default) = one GEMM over both planes (mmq_x2f_k MODE 2: one weight
// load, two DP4A chains, v = s1 d1 + s2 d2), the SwiGLU fused too (no up scratch); `two` = X2P-3's two int8 passes
bool x2_fused() {
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("WM_X2_GEMM");
        on = !(e && !strcmp(e, "two"));
    }
    return on;
}
// PP-7 (`WM_X2F_SW`, x2f only): the fused SwiGLU on two independent chains (MODE 1: integer-exact, bitwise the one
// chain; 128 registers without the 20 B spill, PP-6); 0 = the one chain
// PP-11 (`WM_X2F_DP2=0` reverts, x2f only): plain GEMMs with k >= 1024 by DP2A on q16 packed at staging (MODE 3,
// bitwise mode 0; 6-9% faster at t = 1024, slower at k = 256)
bool x2f_dp2(int k) {
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("WM_X2F_DP2");
        on = !(e && e[0] == '0');
    }
    return on && k >= 1024;
}
bool x2f_sw1() {
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("WM_X2F_SW");
        on = !(e && e[0] == '0');
    }
    return on;
}
// one [t][rows] f32 scratch per device for the SwiGLU up projection under x2
struct X2Scratch {
    float* p = nullptr;
    size_t n = 0;
};
X2Scratch g_x2s[8];
float* x2_scratch(size_t n) {
    int dev = 0;
    cudaGetDevice(&dev);
    X2Scratch& b = g_x2s[dev & 7];
    if (b.n < n) {
        if (b.p) cudaFree(b.p);
        b.p = nullptr;
        b.n = 0;
        if (cudaMalloc(&b.p, n * sizeof(float))) return nullptr;
        b.n = n;
    }
    return b.p;
}
__global__ void x2_swiglu_k(float* __restrict__ a, const float* __restrict__ u, size_t n) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) a[i] = silu(a[i]) * u[i];
}
int mmq_x2(const uint8_t* w, const int8_t* xq, const float* xd, float* y, int rows, int k, int t, cudaStream_t s) {
    const int du = mmq_dual_for(rows, k, t, wm_act_np(w));   // PS-2 / PS-3
    if (wm_act_np_at(w, __func__) == 1) {   // X2P-4: a weight outside the WM_X2_ONLY families: the int8 GEMM on pass 1
        if (du) return mmq_dual<DM_I8>(du, w, nullptr, xq, nullptr, xd, nullptr, y, rows, k, t, s);
        return mmq_r8<false>(w, xq, xd, y, rows, k, t, s);
    }
    const int8_t* q2;
    const float* d2;
    if (wm_qx_plane2(xq, &q2, &d2)) return 2;   // not a registered Qx buffer: refuse rather than drop plane 2
    if (wm_act_fixed()) {   // PP-3
        if (du && x2f_dp2(k)) return mmq_dual<DM_DP2>(du, w, nullptr, xq, q2, xd, nullptr, y, rows, k, t, s);
        if (du) return mmq_dual<DM_FIX>(du, w, nullptr, xq, q2, xd, nullptr, y, rows, k, t, s);
        if (x2f_dp2(k)) return mmq_x2f<false, 3>(w, nullptr, xq, q2, xd, y, rows, k, t, s);   // PP-11
        return mmq_x2f<false>(w, nullptr, xq, q2, xd, y, rows, k, t, s);
    }
    if (x2_fused() && du) return mmq_dual<DM_ADA>(du, w, nullptr, xq, q2, xd, d2, y, rows, k, t, s);
    if (x2_fused()) return mmq_x2f<false, 2>(w, nullptr, xq, q2, xd, y, rows, k, t, s, d2);   // PP-7
    const int r = mmq_r8<false>(w, xq, xd, y, rows, k, t, s);
    return r ? r : mmq_r8<true>(w, q2, d2, y, rows, k, t, s);
}
}  // namespace
extern "C" {
// PP-11 test hook: one fixed-scale two-plane GEMM in an explicit MODE (0 one DP4A chain, 1 two chains, 3 DP2A) on raw
// planes, plain (u = null) or SwiGLU, regardless of WM_ACT / WM_X2F_DP2 (the dispatch switches are cached per process)
int wm_test_mmq_x2f(int mode, const uint8_t* w, const uint8_t* u, const int8_t* q1, const int8_t* q2, const float* xd, float* y, int rows, int k, int t,
                    void* s) {
    if (k % KS) return 1;
    cudaStream_t st = (cudaStream_t) s;
    const bool sw = u != nullptr;
    switch (mode) {
        case 0: return sw ? mmq_x2f<true, 0>(w, u, q1, q2, xd, y, rows, k, t, st) : mmq_x2f<false, 0>(w, u, q1, q2, xd, y, rows, k, t, st);
        case 1: return sw ? mmq_x2f<true, 1>(w, u, q1, q2, xd, y, rows, k, t, st) : mmq_x2f<false, 1>(w, u, q1, q2, xd, y, rows, k, t, st);
        case 3: return sw ? mmq_x2f<true, 3>(w, u, q1, q2, xd, y, rows, k, t, st) : mmq_x2f<false, 3>(w, u, q1, q2, xd, y, rows, k, t, st);
        default: return 1;
    }
}
// PS test and bench hook: set the opt-in switches in-process (order of g_ps_sw; -1 = read the environment again)
void wm_ps_set(int dual, int upc, int roll, int dp2) {
    const int v[4] = {dual, upc, roll, dp2};
    for (int i = 0; i < 4; ++i) g_ps_sw[i].v = v[i];
}
unsigned long long wm_ps_count(int i) { return i >= 0 && i < 4 ? g_ps_n[i] : 0; }
int wm_mmq_q8p(const uint8_t* w, const int8_t* xq, const float* xd, float* y, int rows, int k, int t, void* s) {
    if (k % KS) return 1;
    if (chunk_x2()) return mmq_x2(w, xq, xd, y, rows, k, t, (cudaStream_t) s);
    if (tc_on()) {  // T006: INT8 tensor cores (sm_75+, bitwise)
        if (tc_wide(rows, k, t))
            mmq_wr_k<4, 8, 128, 2><<<dim3((t + 63) / 64, (rows + 127) / 128), wr_th<4, 8, 128>, 0, (cudaStream_t) s>>>(w, xq, xd, y, rows, k, t);
        else
            mmq_tc_k<false><<<dim3((t + 63) / 64, (rows + 127) / 128), 256, 0, (cudaStream_t) s>>>(w, nullptr, xq, xd, y, rows, k, t);
        return (int) cudaGetLastError();
    }
    static int m128 = -1;
    if (m128 < 0) {
        const char* e = getenv("WM_MMQ128");  // E098: 128-row tile measured slower (0.85 vs 0.63 ms); opt-in
        m128 = e && e[0] == '1';
    }
    static int r8 = -1;
    if (r8 < 0) {
        const char* e = getenv("WM_MMQ_R8");  // Q6R-5: 8 rows per thread (bitwise); 0 = the 4 x 4 tile
        r8 = !(e && e[0] == '0');
    }
    const int du = mmq_dual_for(rows, k, t, 1);   // PS-2 / PS-3
    if (du) return mmq_dual<DM_I8>(du, w, nullptr, xq, nullptr, xd, nullptr, y, rows, k, t, (cudaStream_t) s);
    if (m128 && rows >= 1024)
        mmq_q8p_k<false, 128><<<dim3((rows + 127) / 128, (t + NBT - 1) / NBT), 256, 0, (cudaStream_t) s>>>(w, nullptr, xq, xd, y, rows, k, t);
    else if (r8)
        return mmq_r8<false>(w, xq, xd, y, rows, k, t, (cudaStream_t) s);
    else
        mmq_q8p_k<false><<<dim3((rows + MB - 1) / MB, (t + NBT - 1) / NBT), 256, 0, (cudaStream_t) s>>>(w, nullptr, xq, xd, y, rows, k, t);
    return (int) cudaGetLastError();
}
int wm_mmq_q8p_swiglu(const uint8_t* gate, const uint8_t* up, const int8_t* xq, const float* xd, float* a, int rows, int k, int t, void* s) {
    if (k % KS) return 1;
    const int du = mmq_dual_for(rows, k, t, wm_act_np(gate));   // PS-2 / PS-3
    if (chunk_x2() && wm_act_fixed() && wm_act_np_at(gate, __func__) == 2) {   // PP-3: fused SwiGLU, no scratch
        const int8_t* q2;
        const float* d2;
        if (wm_qx_plane2(xq, &q2, &d2)) return 2;
        if (du && x2f_dp2(k)) return mmq_dual<DM_DP2>(du, gate, up, xq, q2, xd, nullptr, a, rows, k, t, (cudaStream_t) s);
        if (du) return mmq_dual<DM_FIX>(du, gate, up, xq, q2, xd, nullptr, a, rows, k, t, (cudaStream_t) s);
        if (x2f_sw1()) return mmq_x2f<true, 1>(gate, up, xq, q2, xd, a, rows, k, t, (cudaStream_t) s);   // PP-7
        return mmq_x2f<true>(gate, up, xq, q2, xd, a, rows, k, t, (cudaStream_t) s);
    }
    if (chunk_x2() && !wm_act_fixed() && x2_fused() && wm_act_np_at(gate, __func__) == 2) {   // PP-7: adaptive, fused
        const int8_t* q2;
        const float* d2;
        if (wm_qx_plane2(xq, &q2, &d2)) return 2;
        if (du) return mmq_dual<DM_ADA>(du, gate, up, xq, q2, xd, d2, a, rows, k, t, (cudaStream_t) s);
        return mmq_x2f<true, 2>(gate, up, xq, q2, xd, a, rows, k, t, (cudaStream_t) s, d2);
    }
    if (chunk_x2()) {
        const size_t n = (size_t) t * rows;
        float* u = x2_scratch(n);
        if (u == nullptr) return 2;
        int r = mmq_x2(gate, xq, xd, a, rows, k, t, (cudaStream_t) s);
        if (!r) r = mmq_x2(up, xq, xd, u, rows, k, t, (cudaStream_t) s);
        if (r) return r;
        x2_swiglu_k<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) s>>>(a, u, n);
        return (int) cudaGetLastError();
    }
    if (tc_on()) {
        mmq_tc_k<true><<<dim3((t + 63) / 64, (rows + 63) / 64), 256, 0, (cudaStream_t) s>>>(gate, up, xq, xd, a, rows, k, t);
        return (int) cudaGetLastError();
    }
    if (du) return mmq_dual<DM_I8>(du, gate, up, xq, nullptr, xd, nullptr, a, rows, k, t, (cudaStream_t) s);
    static int sw2 = -1;
    if (sw2 < 0) {
        const char* e = getenv("WM_MMQ_SW2");  // E110: 2 blocks per SM (168 -> 128 registers): 5.25 -> 3.88 ms at T=1024
        sw2 = !(e && e[0] == '0');
    }
    if (sw2)
        mmq_q8p_k<true, MB, 2><<<dim3((rows + MB - 1) / MB, (t + NBT - 1) / NBT), 256, 0, (cudaStream_t) s>>>(gate, up, xq, xd, a, rows, k, t);
    else
        mmq_q8p_k<true><<<dim3((rows + MB - 1) / MB, (t + NBT - 1) / NBT), 256, 0, (cudaStream_t) s>>>(gate, up, xq, xd, a, rows, k, t);
    return (int) cudaGetLastError();
}
// T016: scratch [ceil(t * 8 / 256) * 256] ints; same output as wm_moe_sort
int wm_moe_sort3(const int* ids, int t, int* offs, int* perm, int* scratch, void* s) {
    const int np = t * 8, nb = (np + 255) / 256;
    cudaStream_t st = (cudaStream_t) s;
    moe_hist_k<<<nb, 256, 0, st>>>(ids, np, scratch);
    moe_scan_k<<<1, 256, 0, st>>>(scratch, nb, offs);
    moe_place_k<<<nb, 256, 0, st>>>(ids, np, scratch, offs, perm);
    return (int) cudaGetLastError();
}
// ids [t][8] -> offs [257], perm [t * k] (pairs p = row * 8 + slot; k must be 8)
int wm_moe_sort(const int* ids, int t, int* offs, int* perm, void* s) {
    const int np = t * 8;
    if (wm_cc() < 70) {
        if (np > 8192) return 1;
        moe_sort_k<<<1, 256, np * sizeof(int), (cudaStream_t) s>>>(ids, np, offs, perm);
    } else {
        if (np > 32768) return 1;
        moe_sort8_k<<<1, 256, np, (cudaStream_t) s>>>(ids, np, offs, perm);
    }
    return (int) cudaGetLastError();
}
// a [t * 8][ff] = silu(gate . x) * (up . x) per pair; max_pairs bounds the pairs of one expert (<= t)
// Tiles: narrow (8 pairs x 128 rows, K step 32) while experts average < 16 pairs, else wide (32 x 64, K step 64).
static bool moe_wide(int max_pairs) {
    static int force = -1;
    if (force < 0) {
        const char* v = getenv("WM_MOE_TILE");
        force = v ? (v[0] == 'w' ? 1 : v[0] == 'n' ? 0 : 2) : 2;
    }
    return force != 0;   // the wide tile measured faster at T = 256 .. 1024 (narrow: WM_MOE_TILE=n)
}
int wm_moe_gate_up_g(const void* gate, const void* up, const int* offs, const int* perm, const float* x, float* a, int ff, int dim, int max_pairs, void* s) {
    if (dim % 64 || dim % QKK) return 1;
    if (moe_wide(max_pairs))
        moe_gemm_g_k<true, 64, 32, 64, 4, 2><<<dim3((ff + 63) / 64, (max_pairs + 31) / 32, 256), 256, 0, (cudaStream_t) s>>>((const uint8_t*) gate, (const uint8_t*) up, offs, perm, x, a, ff, dim);
    else
        moe_gemm_g_k<true, 128, 8, 32, 4, 1><<<dim3((ff + 127) / 128, (max_pairs + 7) / 8, 256), 256, 0, (cudaStream_t) s>>>((const uint8_t*) gate, (const uint8_t*) up, offs, perm, x, a, ff, dim);
    return (int) cudaGetLastError();
}
// yp [t * 8][dim] = down_e . a[p]
int wm_moe_down_g(const void* down, const int* offs, const int* perm, const float* a, float* yp, int ff, int dim, int max_pairs, void* s) {
    if (ff % 64 || ff % QKK) return 1;
    if (moe_wide(max_pairs))
        moe_gemm_g_k<false, 64, 32, 64, 4, 2><<<dim3((dim + 63) / 64, (max_pairs + 31) / 32, 256), 256, 0, (cudaStream_t) s>>>((const uint8_t*) down, nullptr, offs, perm, a, yp, dim, ff);
    else
        moe_gemm_g_k<false, 128, 8, 32, 4, 1><<<dim3((dim + 127) / 128, (max_pairs + 7) / 8, 256), 256, 0, (cudaStream_t) s>>>((const uint8_t*) down, nullptr, offs, perm, a, yp, dim, ff);
    return (int) cudaGetLastError();
}
int wm_moe_combine(const float* yp, const float* w, float* y, int t, int dim, int k, void* s) {
    moe_combine_k<<<(t * dim + 255) / 256, 256, 0, (cudaStream_t) s>>>(yp, w, y, t, dim, k);
    return (int) cudaGetLastError();
}
extern "C++" {
template <typename W>
static int sgemm_any(const W* w, const float* x, float* y, int rows, int k, int t, void* s) {
    static int v2 = -1;
    if (v2 < 0) {
        const char* e = getenv("WM_SGEMM2");
        v2 = !(e && e[0] == '0');
    }
    if (v2 && k % 32 == 0 && t >= 64 && gemm_fill() &&
        (rows > 64 && rows % 64 == 1 ? fgemm<W, false, true>(w, x, k, y, rows, rows, k, t, (cudaStream_t) s) : fgemm<W, false, false>(w, x, k, y, rows, rows, k, t, (cudaStream_t) s)))
        return (int) cudaGetLastError();
    if (v2 && k % 32 == 0 && t >= 64)
        sgemm2_k<W><<<dim3((rows + 63) / 64, (t + 127) / 128), 256, 0, (cudaStream_t) s>>>(w, x, y, rows, k, t);
    else
        sgemm_k<64, 32, W><<<dim3((rows + 63) / 64, (t + 31) / 32), 256, 0, (cudaStream_t) s>>>(w, x, y, rows, k, t);
    return (int) cudaGetLastError();
}
}
int wm_sgemm_f32(const float* w, const float* x, float* y, int rows, int k, int t, void* s) { return sgemm_any(w, x, y, rows, k, t, s); }
int wm_sgemm_bf16(const uint16_t* w, const float* x, float* y, int rows, int k, int t, void* s) { return sgemm_any(w, x, y, rows, k, t, s); }
int wm_hc_inject_rows(float* h, const float* o, const float* inj, int t, void* s) {
    hc_inject_rows_k<<<(t * HC * D + 255) / 256, 256, 0, (cudaStream_t) s>>>(h, o, inj, t);
    return (int) cudaGetLastError();
}
int wm_gated_add_rows(float* y, const float* x, const float* lg, int rr, int ne, int t, float* put, void* s) {
    gated_add_rows_k<<<(t * D + 255) / 256, 256, 0, (cudaStream_t) s>>>(y, x, lg, rr, ne, t, put);
    return (int) cudaGetLastError();
}
// A4 GatedResidual over t rows. Scratch: xq [t][H] int8, xd [t][NB_H], rstd [t][4], pre [t][256], tq [t][256],
// td [t][8], gl [t][H]. Outputs x [t][D] and inj [t][4]. wd / wu in the planes layout, wi native Q8_0.
// PS-1 (WM_GR_UPC): the up projection writes x itself (gr_upc); gl is then unused unless the tensor-core path runs
// (wm_gr_gl_needed), and the down projection may take the dual tile (WM_MMQ_DUAL).
int wm_gr_gl_needed() { return !gr_upc_on() || tc_on(); }
int wm_gr_chunk_inj(float* h, const float* o, const float* nw, const uint8_t* wd, const uint8_t* wu, const uint8_t* wi, int8_t* xq, float* xd,
                    float* rstd, float* pre, int8_t* tq, float* td, float* gl, float* x, float* inj, int t, float eps, void* s) {
    cudaStream_t st = (cudaStream_t) s;
    const int upc = gr_upc_on(), du = mmq_dual_for(R, H, t, wm_act_np(wd));
    if (wm_act_fixed() && wm_act_np_at(wd, __func__) == 2) {   // PP-3: x2f planes; plane 2 of xq / tq right after plane 1's t rows
        int8_t *xq2 = xq + (size_t) t * H, *tq2 = tq + (size_t) t * R;
        gr_norm_rows_k<1><<<dim3(HC, t), 256, 0, st>>>(h, nw, rstd, eps, xq, xd, o, inj, xq2);
        if (du && x2f_dp2(H)) mmq_dual<DM_DP2>(du, wd, nullptr, xq, xq2, xd, nullptr, pre, R, H, t, st);
        else if (du) mmq_dual<DM_FIX>(du, wd, nullptr, xq, xq2, xd, nullptr, pre, R, H, t, st);
        else if (x2f_dp2(H)) mmq_x2f<false, 3>(wd, nullptr, xq, xq2, xd, pre, R, H, t, st);   // PP-11
        else mmq_x2f<false>(wd, nullptr, xq, xq2, xd, pre, R, H, t, st);
        if (wi != nullptr) gr_inj_rows_k<1><<<t, 128, 0, st>>>(wi, xq, xd, inj, xq2);
        gr_mid_rows_k<1><<<t, 256, 0, st>>>(pre, tq, td, tq2);
        if (upc) return gr_upc<DM_FIX>(upc, wu, tq, tq2, td, nullptr, h, rstd, nw, x, t, st);
        mmq_x2f<false>(wu, nullptr, tq, tq2, td, gl, H, R, t, st);
        gr_comb_rows_k<<<dim3(D / 256, t), 256, 0, st>>>(gl, h, rstd, nw, x);
        return (int) cudaGetLastError();
    }
    if (chunk_x2() && !wm_act_fixed() && wm_act_np_at(wd, __func__) == 2) {
        // PP-7: adaptive x2 planes (the scratch holds plane 2 after plane 1's t rows, scales likewise), fused GEMMs
        if (!x2_fused()) return 3;   // the two-pass GEMMs have no chunk GR: the engine runs the window GR instead
        int8_t *xq2 = xq + (size_t) t * H, *tq2 = tq + (size_t) t * R;
        float *xd2 = xd + (size_t) t * NB_H, *td2 = td + (size_t) t * NB_R;
        gr_norm_rows_k<2><<<dim3(HC, t), 256, 0, st>>>(h, nw, rstd, eps, xq, xd, o, inj, xq2, xd2);
        if (du) mmq_dual<DM_ADA>(du, wd, nullptr, xq, xq2, xd, xd2, pre, R, H, t, st);
        else mmq_x2f<false, 2>(wd, nullptr, xq, xq2, xd, pre, R, H, t, st, xd2);
        if (wi != nullptr) gr_inj_rows_k<2><<<t, 128, 0, st>>>(wi, xq, xd, inj, xq2, xd2);
        gr_mid_rows_k<2><<<t, 256, 0, st>>>(pre, tq, td, tq2, td2);
        if (upc) return gr_upc<DM_ADA>(upc, wu, tq, tq2, td, td2, h, rstd, nw, x, t, st);
        mmq_x2f<false, 2>(wu, nullptr, tq, tq2, td, gl, H, R, t, st, td2);
        gr_comb_rows_k<<<dim3(D / 256, t), 256, 0, st>>>(gl, h, rstd, nw, x);
        return (int) cudaGetLastError();
    }
    gr_norm_rows_k<<<dim3(HC, t), 256, 0, st>>>(h, nw, rstd, eps, xq, xd, o, inj);
    const bool tc = tc_on();
    if (tc && tc_fine(R, t) && t <= 128) mmq_wr_k<1, 4, 16, 2><<<dim3((t + 63) / 64, (R + 15) / 16), wr_th<1, 4, 16>, 0, st>>>(wd, xq, xd, pre, R, H, t);
    else if (tc && tc_fine(R, t)) mmq_wr_k<2, 4, 32, 2><<<dim3((t + 63) / 64, (R + 31) / 32), wr_th<2, 4, 32>, 0, st>>>(wd, xq, xd, pre, R, H, t);
    else if (tc) mmq_tc_k<false><<<dim3((t + 63) / 64, (R + 127) / 128), 256, 0, st>>>(wd, nullptr, xq, xd, pre, R, H, t);
    else if (du) mmq_dual<DM_I8>(du, wd, nullptr, xq, nullptr, xd, nullptr, pre, R, H, t, st);
    else mmq_q8p_k<false><<<dim3(R / MB, (t + NBT - 1) / NBT), 256, 0, st>>>(wd, nullptr, xq, xd, pre, R, H, t);
    if (wi != nullptr) gr_inj_rows_k<<<t, 128, 0, st>>>(wi, xq, xd, inj);
    gr_mid_rows_k<<<t, 256, 0, st>>>(pre, tq, td);
    if (upc && !tc) return gr_upc<DM_I8>(upc, wu, tq, nullptr, td, nullptr, h, rstd, nw, x, t, st);
    if (tc) mmq_tc_k<false><<<dim3((t + 63) / 64, (H + 127) / 128), 256, 0, st>>>(wu, nullptr, tq, td, gl, H, R, t);
    else mmq_q8p_k<false><<<dim3(H / MB, (t + NBT - 1) / NBT), 256, 0, st>>>(wu, nullptr, tq, td, gl, H, R, t);
    gr_comb_rows_k<<<dim3(D / 256, t), 256, 0, st>>>(gl, h, rstd, nw, x);
    return (int) cudaGetLastError();
}
int wm_gr_chunk(const float* h, const float* nw, const uint8_t* wd, const uint8_t* wu, const uint8_t* wi, int8_t* xq, float* xd, float* rstd,
                float* pre, int8_t* tq, float* td, float* gl, float* x, float* inj, int t, float eps, void* s) {
    return wm_gr_chunk_inj((float*) h, nullptr, nw, wd, wu, wi, xq, xd, rstd, pre, tq, td, gl, x, inj, t, eps, s);
}
// E092: DP4A grouped experts (WM_MOE_DP4A=0 reverts to the f32 kernels). Pair tiles of 8 (16 when the chunk averages
// >= 12 pairs per expert). gate_up quantises x [t][dim]; down quantises a [t * 8][ff].
int wm_moe_dp4a_on() { return moe_dp4a_mode(); }
int wm_moe_gate_up_dp(const void* gate, const void* up, const int* offs, const int* perm, const float* x, float* a, int ff, int dim, int t, void* s) {
    if (dim % QKK || ff % 64) return 1;
    cudaStream_t st = (cudaStream_t) s;
    const int fr = moe_fused2() && moe_r_on();
    const bool tc = moe_fused2() && tc_on();  // T007: INT8 tensor cores (sm_75+, bitwise), tiles of 16
    const int nt = tc ? TCP : fr ? 8 : t * 8 / 256 >= 12 ? 16 : 8;  // Q6R-3: tiles of 8 at every size (the down kernel's own tiles)
    const size_t mt = (size_t) t * 8 / nt + 256;
    if (dp_grow((size_t) t * 8 * ff > (size_t) t * dim ? (size_t) t * 8 * ff : (size_t) t * dim, mt)) return 2;
    int dev = 0;
    cudaGetDevice(&dev);
    DpScratch& d = g_dp[dev][g_dp_slot];
    moe_tiles_k<<<1, 256, 0, st>>>(offs, nt, d.tiles, d.nt);
    const int n32 = t * dim / 32;
    const int fu = moe_fused2();
    quant2_k<<<(n32 + 7) / 8, 256, 0, st>>>(x, n32, d.q1, d.q2, d.d1, d.d2, fu);
    const uint8_t *g8 = (const uint8_t*) gate, *u8 = (const uint8_t*) up;
    if (tc && tc_late())
        moe_tc_k<true, 6><<<dim3(ff / 64, mt), 256, 0, st>>>(g8, u8, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d2, a, ff, dim);
    else if (tc)
        moe_tc_k<true><<<dim3(ff / 64, mt), 256, 0, st>>>(g8, u8, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d2, a, ff, dim);
    else if (fr && moe_dp2_on())  // PS-5
        ++g_ps_n[3], moe_q6pf2_k<8><<<dim3(ff / 64, mt), 256, 0, st>>>(g8, u8, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d2, a, ff, dim);
    else if (fr)
        moe_q6pf_k<true, 8><<<dim3(ff / 64, mt), 256, 0, st>>>(g8, u8, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d2, a, ff, dim);
    else if (nt == 8 && fu)
        moe_dp4a_k<true, 8, false, true><<<dim3(ff / 64, mt), 256, 0, st>>>(g8, u8, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, a, ff, dim);
    else if (nt == 8)
        moe_dp4a_k<true, 8><<<dim3(ff / 64, mt), 256, 0, st>>>(g8, u8, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, a, ff, dim);
    else if (fu)
        moe_dp4a_k<true, 16, false, true><<<dim3(ff / 64, mt), 256, 0, st>>>(g8, u8, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, a, ff, dim);
    else
        moe_dp4a_k<true, 16><<<dim3(ff / 64, mt), 256, 0, st>>>(g8, u8, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, a, ff, dim);
    return (int) cudaGetLastError();
}
int wm_moe_down_dp(const void* down, const int* offs, const int* perm, const float* a, float* yp, int ff, int dim, int t, void* s) {
    if (ff % QKK || dim % 128) return 1;
    cudaStream_t st = (cudaStream_t) s;
    const int fr = moe_fused2() && moe_r_on();
    const bool tc = moe_fused2() && tc_on();
    const int nt = tc ? TCP : fr ? 8 : t * 8 / 256 >= 12 ? 16 : 8;
    const size_t mt = (size_t) t * 8 / nt + 256;
    if (dp_grow((size_t) t * 8 * ff > (size_t) t * dim ? (size_t) t * 8 * ff : (size_t) t * dim, mt)) return 2;
    int dev = 0;
    cudaGetDevice(&dev);
    DpScratch& d = g_dp[dev][g_dp_slot];
    // the tile list from gate_up (same offs, same nt) is still valid
    const int n32 = t * 8 * ff / 32;
    const int fu = moe_fused2();
    quant2_k<<<(n32 + 7) / 8, 256, 0, st>>>(a, n32, d.q1, d.q2, d.d1, d.d2, fu);
    const uint8_t* d8 = (const uint8_t*) down;
    if (tc && ff == QKK) {
        moe_tiles_k<<<1, 256, 0, st>>>(offs, Q6R_S, d.stiles, d.nst);
        moe_tc_em_k<><<<dim3(dim / 128, (size_t) t * 8 / Q6R_S + 256), 256, 0, st>>>(d8, offs, perm, d.stiles, d.nst, d.q1, d.q2, d.d2, yp, dim, ff);
    } else if (tc)
        moe_tc_k<false><<<dim3(dim / 128, mt), 256, 0, st>>>(d8, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d2, yp, dim, ff);
    else if (fr && ff == QKK) {
        // Q6R-4: expert-major super-tiles; pairs per chunk as the tiled kernel chose them (16 from 12 per expert)
        moe_tiles_k<<<1, 256, 0, st>>>(offs, Q6R_S, d.stiles, d.nst);
        const size_t ms = (size_t) t * 8 / Q6R_S + 256;
        if (moe_dp2_on()) {  // PS-5
            ++g_ps_n[3];
            if (t * 8 / 256 >= 12)
                moe_q6em2_k<16, 1><<<dim3(dim / 128, ms), 256, 0, st>>>(d8, offs, perm, d.stiles, d.nst, d.q1, d.q2, d.d2, yp, dim, ff);
            else
                moe_q6em2_k<8, 1><<<dim3(dim / 128, ms), 256, 0, st>>>(d8, offs, perm, d.stiles, d.nst, d.q1, d.q2, d.d2, yp, dim, ff);
        } else if (t * 8 / 256 >= 12)
            moe_q6em_k<16><<<dim3(dim / 128, ms), 256, 0, st>>>(d8, offs, perm, d.stiles, d.nst, d.q1, d.q2, d.d2, yp, dim, ff);
        else
            moe_q6em_k<8><<<dim3(dim / 128, ms), 256, 0, st>>>(d8, offs, perm, d.stiles, d.nst, d.q1, d.q2, d.d2, yp, dim, ff);
    } else if (fr)
        moe_q6pf_k<false, 8><<<dim3(dim / 128, mt), 256, 0, st>>>(d8, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d2, yp, dim, ff);
    else if (nt == 8 && fu)
        moe_dp4a_k<false, 8, false, true><<<dim3(dim / 128, mt), 256, 0, st>>>(d8, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, yp, dim, ff);
    else if (nt == 8)
        moe_dp4a_k<false, 8><<<dim3(dim / 128, mt), 256, 0, st>>>(d8, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, yp, dim, ff);
    else if (fu)
        moe_dp4a_k<false, 16, false, true><<<dim3(dim / 128, mt), 256, 0, st>>>(d8, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, yp, dim, ff);
    else
        moe_dp4a_k<false, 16><<<dim3(dim / 128, mt), 256, 0, st>>>(d8, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, yp, dim, ff);
    return (int) cudaGetLastError();
}
// E100: the drafter's Q8_0 experts (blob per expert: gate [ff][dim], up [ff][dim], down [dim][ff]) through the
// DP4A grouped kernel; same tiles / two-plane activations as the trunk. a [t * 8][ff]; yp [t * 8][dim].
int wm_moe_q8_gate_up_dp(const void* ex, size_t blob, const int* offs, const int* perm, const float* x, float* a, int ff, int dim, int t, int planar, void* s) {
    if (dim % QKK || ff % 64) return 1;
    cudaStream_t st = (cudaStream_t) s;
    const bool tc = planar && moe_fused2() && tc_on();  // AQ2: INT8 tensor cores (sm_75+), tiles of 16, one integer chain over both planes as for Q6_K
    const int nt = tc || t * 8 / 256 >= 12 ? 16 : 8;
    const size_t mt = (size_t) t * 8 / nt + 256;
    if (dp_grow((size_t) t * 8 * ff > (size_t) t * dim ? (size_t) t * 8 * ff : (size_t) t * dim, mt)) return 2;
    int dev = 0;
    cudaGetDevice(&dev);
    DpScratch& d = g_dp[dev][g_dp_slot];
    moe_tiles_k<<<1, 256, 0, st>>>(offs, nt, d.tiles, d.nt);
    const int n32 = t * dim / 32;
    quant2_k<<<(n32 + 7) / 8, 256, 0, st>>>(x, n32, d.q1, d.q2, d.d1, d.d2, tc);
    const uint8_t* w = (const uint8_t*) ex;
    if (tc)
        moe_tc_k<true, 6, TcF8><<<dim3(ff / 64, mt), 256, 0, st>>>(w, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d2, a, ff, dim, blob);
    else if (nt == 8)
        { if (planar) moe_dp4a_k<true, 8, true, false, true><<<dim3(ff / 64, mt), 256, 0, st>>>(w, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, a, ff, dim, blob); else moe_dp4a_k<true, 8, true><<<dim3(ff / 64, mt), 256, 0, st>>>(w, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, a, ff, dim, blob); }
    else
        { if (planar) moe_dp4a_k<true, 16, true, false, true><<<dim3(ff / 64, mt), 256, 0, st>>>(w, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, a, ff, dim, blob); else moe_dp4a_k<true, 16, true><<<dim3(ff / 64, mt), 256, 0, st>>>(w, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, a, ff, dim, blob); }
    return (int) cudaGetLastError();
}
int wm_moe_q8_down_dp(const void* ex, size_t blob, const int* offs, const int* perm, const float* a, float* yp, int ff, int dim, int t, int planar, void* s) {
    if (ff % QKK || dim % 128) return 1;
    cudaStream_t st = (cudaStream_t) s;
    const bool tc = planar && moe_fused2() && tc_on();  // AQ2: INT8 tensor cores (sm_75+), tiles of 16, one integer chain over both planes as for Q6_K
    const int nt = tc || t * 8 / 256 >= 12 ? 16 : 8;
    const size_t mt = (size_t) t * 8 / nt + 256;
    if (dp_grow((size_t) t * 8 * ff > (size_t) t * dim ? (size_t) t * 8 * ff : (size_t) t * dim, mt)) return 2;
    int dev = 0;
    cudaGetDevice(&dev);
    DpScratch& d = g_dp[dev][g_dp_slot];
    const int n32 = t * 8 * ff / 32;
    quant2_k<<<(n32 + 7) / 8, 256, 0, st>>>(a, n32, d.q1, d.q2, d.d1, d.d2, tc);
    const uint8_t* w = (const uint8_t*) ex + (planar ? 0 : 2 * (size_t) ff * (dim / 32) * 34);
    if (tc && ff == QKK) {
        moe_tiles_k<<<1, 256, 0, st>>>(offs, Q6R_S, d.stiles, d.nst);
        moe_tc_em_k<TcF8><<<dim3(dim / 128, (size_t) t * 8 / Q6R_S + 256), 256, 0, st>>>(w, offs, perm, d.stiles, d.nst, d.q1, d.q2, d.d2, yp, dim, ff, blob);
    } else if (tc)
        moe_tc_k<false, 6, TcF8><<<dim3(dim / 128, mt), 256, 0, st>>>(w, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d2, yp, dim, ff, blob);
    else if (nt == 8)
        { if (planar) moe_dp4a_k<false, 8, true, false, true><<<dim3(dim / 128, mt), 256, 0, st>>>(w, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, yp, dim, ff, blob); else moe_dp4a_k<false, 8, true><<<dim3(dim / 128, mt), 256, 0, st>>>(w, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, yp, dim, ff, blob); }
    else
        { if (planar) moe_dp4a_k<false, 16, true, false, true><<<dim3(dim / 128, mt), 256, 0, st>>>(w, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, yp, dim, ff, blob); else moe_dp4a_k<false, 16, true><<<dim3(dim / 128, mt), 256, 0, st>>>(w, nullptr, offs, perm, d.tiles, d.nt, d.q1, d.q2, d.d1, d.d2, yp, dim, ff, blob); }
    return (int) cudaGetLastError();
}
void wm_dp_scratch_slot(int slot) { g_dp_slot = slot ? 1 : 0; }
// E097: free the DP4A expert scratch of the current device (re-grown by the next prefill)
void wm_dp_release() {
    int dev = 0;
    cudaGetDevice(&dev);
    for (DpScratch& s : g_dp[dev]) {
        cudaFree(s.q1); cudaFree(s.q2); cudaFree(s.d1); cudaFree(s.d2); cudaFree(s.tiles); cudaFree(s.nt); cudaFree(s.stiles); cudaFree(s.nst);
        s = DpScratch{};
    }
}
}
