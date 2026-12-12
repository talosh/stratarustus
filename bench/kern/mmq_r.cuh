// Q6R-5: dense Q8_0 x int8 prefill GEMM candidates (shared-memory operand delivery). Included by mmq_bench.cu after
// the production kernels. Every candidate keeps production's per-output float sequence (per 32-block integer dot,
// then acc += (wd * dx) * i2f(dot) in block order), so the result is bitwise equal; mmq_bench checks it.
//
// Model (bench/kern/hwpeak2.cu, HARDWARE.md): an LDS.128 of 16 distinct activation rows costs ~4.5 SM cycles, the
// weight rows of a warp (2 rows, broadcast) ~2.4. Production holds a 4 x 4 (rows x tokens) register tile: per 32-block
// 8 + 8 LDS.128 for 128 DP4A, ~68 LDS cycles against ~48 issue cycles of DP4A + scale ALU, so it is LDS-bound.
// R8 holds the block's activations of its 4 tokens in registers (2 LDS.128 each) and streams 8 weight rows through
// them: per 32-block 8 + 16 LDS.128 for 256 DP4A, ~91 LDS cycles against ~96 issue cycles (balanced).
#pragma once

template <int MINB, bool SWIGLU = false, bool SWAP = false>
__global__ void __launch_bounds__(256, MINB) mmq_r8(const uint8_t* __restrict__ w, const uint8_t* __restrict__ u, const int8_t* __restrict__ xq,
                                                   const float* __restrict__ xd, float* __restrict__ y, int rows, int k, int t) {
    // non-SWIGLU: 128 weight rows per CTA (8 per thread); SWIGLU: 64 rows of gate and of up (4 + 4 per thread)
    constexpr int SP = KS / 4 + 4, MR = SWIGLU ? 64 : 128, RI = 8, RH = SWIGLU ? 4 : 8;
    __shared__ __align__(16) int ws[RI * 16][SP];  // SWIGLU: rows 0..63 gate, 64..127 up
    __shared__ __align__(16) int xs[NBT][SP];
    __shared__ float wds[2][RI * 16], xds[2][NBT];  // transposed scales: conflict-free reads
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int r0 = (SWAP ? blockIdx.y : blockIdx.x) * MR, t0 = (SWAP ? blockIdx.x : blockIdx.y) * NBT;  // SWAP: token tiles fastest
    const int nb = k / 32;
    const __half* wd = (const __half*) (w + (size_t) rows * k);
    const __half* ud = SWIGLU ? (const __half*) (u + (size_t) rows * k) : nullptr;
    float acc[RI][4] = {};
    const int lr = tid >> 2, lc = tid & 3;
    int4 pv[2], px;
    float pwd[2], pxd = 0.f;
    // tile row rr (0..127) -> matrix and row
    auto wrow = [&](int rr, const uint8_t*& m, const __half*& md, int& r) {
        if (SWIGLU) {
            m = rr < 64 ? w : u, md = rr < 64 ? wd : ud, r = r0 + (rr & 63);
        } else {
            m = w, md = wd, r = r0 + rr;
        }
    };
    auto fetch = [&](int kk) {
        px = make_int4(0, 0, 0, 0);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* m;
            const __half* md;
            int r;
            wrow(lr + 64 * h, m, md, r);
            pv[h] = r < rows ? __ldg((const int4*) (m + (size_t) r * k + kk) + lc) : make_int4(0, 0, 0, 0);
        }
        if (t0 + lr < t) px = __ldg((const int4*) (xq + (size_t) (t0 + lr) * k + kk) + lc);
        if (tid < 128) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t* m;
                const __half* md;
                int r;
                wrow((tid >> 1) + 64 * h, m, md, r);
                pwd[h] = r < rows ? __half2float(md[(size_t) r * nb + kk / 32 + (tid & 1)]) : 0.f;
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
#pragma unroll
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
                // SWIGLU: i < 4 gate row ty + 16 i, i >= 4 up row ty + 16 (i - 4) (tile row 64 + ...)
                const int tr = SWIGLU ? (i < RH ? ty + 16 * i : 64 + ty + 16 * (i - RH)) : ty + 16 * i;
                const int4 wa = *(const int4*) &ws[tr][8 * b], wb = *(const int4*) &ws[tr][8 * b + 4];
                const float wdv = wds[b][tr];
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
    for (int i = 0; i < RH; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = r0 + ty + 16 * i, tt = t0 + tx + 16 * j;
            if (r < rows && tt < t) {
                if constexpr (SWIGLU) y[(size_t) tt * rows + r] = silu(acc[i][j]) * acc[i + RH][j];
                else y[(size_t) tt * rows + r] = acc[i][j];
            }
        }
}
