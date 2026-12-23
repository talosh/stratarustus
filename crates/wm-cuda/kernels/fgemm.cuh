// Float GEMMs of a prompt chunk with the block shape chosen to fill the card (T095, T099, T100: docs/rtx6000/EXPERIMENTS.md).
// The usual tile of 64 rows x 128 tokens leaves small launches on a few SMs: the router over 128 rows was 5 blocks, one after
// 2048 rows 80 blocks on 72 SMs, a second wave for 8 of them. Every tile shape gives the same bits.
// (included inside the anonymous namespace of prefill.cu and qsa.cu)
#pragma once
#include "cc.cuh"

// V11: weights as f32 or BF16 (widened exactly: bits << 16), so a BF16 copy gives the f32 copy's products
__device__ __forceinline__ float ldw(const float* p) { return __ldg(p); }
__device__ __forceinline__ float ldw(const uint16_t* p) { return __uint_as_float((uint32_t) __ldg(p) << 16); }
__device__ __forceinline__ float4 ldw4(const float* p) { return __ldg((const float4*) p); }
__device__ __forceinline__ float4 ldw4(const uint16_t* p) {
    const uint2 u = __ldg((const uint2*) p);
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
}

// y [t][rows] = x [t][k] . w [rows][k]; CTA tile TM rows x TN tokens, float4 reads, the next K step (32) prefetched. k % 32 == 0.
// FMA: one fma per k, ascending (bf16_gemm_k's order); else four products added at a time (sgemm_k's).
// ODD: rows = n TM + 1 (the router: 256 experts + the shared-expert gate): the last tile computes that row too, a thread one of
// its tokens, instead of a row of tiles for it.
template <typename W, int TM, int TN, bool FMA, bool ODD>
__global__ void __launch_bounds__(256) fgemm_k(const W* __restrict__ w, const float* __restrict__ x, int x_stride, float* __restrict__ y, int y_stride,
                                               int rows, int k, int t) {
    constexpr int NR = TM / 16, NC = TN / 16, LW = (TM + 31) / 32, LX = (TN + 31) / 32;  // outputs and float4 reads per thread
    __shared__ __align__(16) float ws[TM + ODD][36], xs[TN][36];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int r0 = blockIdx.x * TM, t0 = blockIdx.y * TN;
    const bool last = ODD && blockIdx.x == gridDim.x - 1, ex = last && ty < NC;
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    float acc[NR][NC] = {}, ae = 0.f;
    float4 pw[LW], px[LX], pe = z;
    auto add = [](float a, const float4& u, const float4& v) {
        if constexpr (FMA) return fmaf(u.w, v.w, fmaf(u.z, v.z, fmaf(u.y, v.y, fmaf(u.x, v.x, a))));
        else return a + (u.x * v.x + u.y * v.y + u.z * v.z + u.w * v.w);
    };
    auto fetch = [&](int k0) {
#pragma unroll
        for (int h = 0; h < LW; ++h) {
            const int i = tid + 256 * h, r = r0 + (i >> 3), c = (i & 7) * 4;
            pw[h] = i < TM * 8 && r < rows ? ldw4(w + (size_t) r * k + k0 + c) : z;
        }
#pragma unroll
        for (int h = 0; h < LX; ++h) {
            const int i = tid + 256 * h, r = t0 + (i >> 3), c = (i & 7) * 4;
            px[h] = i < TN * 8 && r < t ? __ldg((const float4*) (x + (size_t) r * x_stride + k0 + c)) : z;
        }
        if (last && tid < 8) pe = ldw4(w + (size_t) (rows - 1) * k + k0 + 4 * tid);
    };
    fetch(0);
    for (int k0 = 0; k0 < k; k0 += 32) {
#pragma unroll
        for (int h = 0; h < LW; ++h) {
            const int i = tid + 256 * h;
            if (i < TM * 8) *(float4*) &ws[i >> 3][(i & 7) * 4] = pw[h];
        }
#pragma unroll
        for (int h = 0; h < LX; ++h) {
            const int i = tid + 256 * h;
            if (i < TN * 8) *(float4*) &xs[i >> 3][(i & 7) * 4] = px[h];
        }
        if (ODD && tid < 8) *(float4*) &ws[TM + ODD - 1][4 * tid] = pe;
        __syncthreads();
        if (k0 + 32 < k) fetch(k0 + 32);
#pragma unroll
        for (int c = 0; c < 32; c += 4) {
            float4 xv[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) xv[j] = *(const float4*) &xs[tx + 16 * j][c];
#pragma unroll
            for (int i = 0; i < NR; ++i) {
                const float4 wv = *(const float4*) &ws[ty + 16 * i][c];
#pragma unroll
                for (int j = 0; j < NC; ++j) acc[i][j] = add(acc[i][j], wv, xv[j]);
            }
        }
        if (ex)
#pragma unroll
            for (int c = 0; c < 32; c += 4) ae = add(ae, *(const float4*) &ws[TM + ODD - 1][c], *(const float4*) &xs[tx + 16 * (ty & (NC - 1))][c]);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < NR; ++i)
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int r = r0 + ty + 16 * i, tt = t0 + tx + 16 * j;
            if (r < rows && tt < t) y[(size_t) tt * y_stride + r] = acc[i][j];
        }
    if (ex && t0 + tx + 16 * ty < t) y[(size_t) (t0 + tx + 16 * ty) * y_stride + rows - 1] = ae;
}
// The smallest tile whose blocks all run at once, one per SM; else the largest. ODD (rows % 64 == 1 only): the odd row goes into
// the last tile where that saves a wave (it costs about 10% where it does not). False: nothing launched, sgemm2_k's plain
// 64 x 128 tile is the one to use (the same design, 5% faster than this template's).
template <typename W, bool FMA, bool ODD>
static bool fgemm(const W* w, const float* x, int xs, float* y, int ys, int rows, int k, int t, cudaStream_t s) {
    const int sm = wm_sms();
    auto waves = [&](int r, int tm, int tn) { return ((r + tm - 1) / tm * ((t + tn - 1) / tn) + sm - 1) / sm; };
#define FG(TM, TN, O) fgemm_k<W, TM, TN, FMA, O><<<dim3((rows - O + TM - 1) / TM, (t + TN - 1) / TN), 256, 0, s>>>(w, x, xs, y, ys, rows, k, t)
#define TRY(TM, TN) if (waves(rows, TM, TN) == 1) { FG(TM, TN, false); return true; } if constexpr (ODD) if (waves(rows - 1, TM, TN) == 1) { FG(TM, TN, true); return true; }
    TRY(32, 16);
    TRY(32, 32);
    TRY(64, 32);
    TRY(64, 64);
    if constexpr (ODD) if (waves(rows - 1, 64, 128) < waves(rows, 64, 128)) { FG(64, 128, true); return true; }
    if constexpr (FMA) FG(64, 128, false);
    return FMA;
#undef TRY
#undef FG
}
// WM_GEMM_FILL (T095, T099: router and PLE GEMMs), WM_QSA_FILL (T100: indexer projections) force it off (0) or on;
// unset: on from sm_75 (never measured on a P5000)
static bool gemm_fill() {
    static const bool on = [] { const char* e = getenv("WM_GEMM_FILL"); return e ? e[0] != '0' : wm_cc() >= 75; }();
    return on;
}
static bool qsa_fill() {
    static const bool on = [] { const char* e = getenv("WM_QSA_FILL"); return e ? e[0] != '0' : wm_cc() >= 75; }();
    return on;
}
