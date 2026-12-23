// PP-2: higher-precision dense prefill GEMM on GP104 (Q8_0 planes weights x activations, y [t][rows]).
// Arms on the same operands:
//   i8     production int8 (mmq_r8_k; GR shapes also mmq_q8p_k, the kernel the chunk GatedResidual uses)
//   x2a2   X2P-3: two mmq_r8_k passes (planes q1 / d1 and adaptive q2 / d2, the second accumulating)
//   x2f    fused fixed-scale x2 (plane 2 at d1 / 256): both planes staged, one integer chain per (row, token, block):
//          I = 256 dot(w, q1) + dot(w, q2), epilogue as int8 with the scale d1 / 256 (folded at staging, exact)
//   d2a    the same numbers as packed INT16 activations (q16 = 256 q1 + q2) with DP2A
// Tiles: RI weight rows x TJ tokens per thread (16 x 16 threads), K step 64, register prefetch of the next step.
// build: nvcc -O3 -std=c++17 -arch=sm_61 -Xcompiler -mno-avx -o target/prec/x2mm_bench bench/kern/x2mm_bench.cu
// usage: x2mm_bench [t=1024] [reps=20]
#include "../../crates/wm-cuda/kernels/prefill.cu"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

// the engine's activation registry lives in q8_0_matvec_dp4a.cu (not linked here): int8 defaults
extern "C" int wm_act_passes() { return 1; }
extern "C" int wm_act_np_at(const void*, const char*) { return 2; }
extern "C" int wm_act_np(const void*) { return 1; }
extern "C" int wm_qx_plane2(const int8_t*, const int8_t**, const float**) { return 1; }
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

namespace {
template <int RI, int TJ, bool DP2, int MINB = 2>
__global__ void __launch_bounds__(256, MINB) x2f_k(const uint8_t* __restrict__ w, const int8_t* __restrict__ q1, const int8_t* __restrict__ q2,
                                                   const int16_t* __restrict__ q16, const float* __restrict__ xd, float* __restrict__ y, int rows, int k, int t) {
    constexpr int MR = 16 * RI, NT = 16 * TJ, SP = KS / 4 + 4, SP16 = KS / 2 + 4;
    constexpr int NW = MR * 4 / 256;                         // int4 weight loads per thread per K step
    constexpr int NX = DP2 ? (NT * 8 + 255) / 256 : (2 * NT * 4 + 255) / 256;   // int4 activation loads per thread
    __shared__ __align__(16) int ws[MR][SP];
    __shared__ __align__(16) int xs[DP2 ? NT : 2 * NT][DP2 ? SP16 : SP];   // DP2: int16 rows; else plane 1 rows then plane 2 rows
    __shared__ float wds[2][MR], xds[2][NT];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int r0 = blockIdx.y * MR, t0 = blockIdx.x * NT;
    const int nb = k / 32;
    const __half* wd = (const __half*) (w + (size_t) rows * k);
    float acc[RI][TJ] = {};
    int4 pv[NW], px[NX];
    float pwd = 0.f, pxd = 0.f;
    auto fetch = [&](int kk) {
#pragma unroll
        for (int h = 0; h < NW; ++h) {
            const int i = tid + 256 * h, r = r0 + (i >> 2);
            pv[h] = r < rows ? __ldg((const int4*) (w + (size_t) r * k + kk) + (i & 3)) : make_int4(0, 0, 0, 0);
        }
#pragma unroll
        for (int h = 0; h < NX; ++h) {
            const int i = tid + 256 * h;
            px[h] = make_int4(0, 0, 0, 0);
            if constexpr (DP2) {
                const int tt = t0 + (i >> 3);
                if (i < NT * 8 && tt < t) px[h] = __ldg((const int4*) (q16 + (size_t) tt * k + kk) + (i & 7));
            } else {
                const int p = i / (NT * 4), j = i % (NT * 4), tt = t0 + (j >> 2);
                if (i < 2 * NT * 4 && tt < t) px[h] = __ldg((const int4*) ((p ? q2 : q1) + (size_t) tt * k + kk) + (j & 3));
            }
        }
        if (tid < 2 * MR) {
            const int r = r0 + (tid >> 1);
            pwd = r < rows ? __half2float(wd[(size_t) r * nb + kk / 32 + (tid & 1)]) : 0.f;
        }
        if (tid < 2 * NT) {
            const int tt = t0 + (tid >> 1);
            pxd = tt < t ? xd[(size_t) tt * nb + kk / 32 + (tid & 1)] * (1.f / 256.f) : 0.f;   // d1 / 256: exact
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < k; k0 += KS) {
#pragma unroll
        for (int h = 0; h < NW; ++h) {
            const int i = tid + 256 * h;
            *(int4*) &ws[i >> 2][4 * (i & 3)] = pv[h];
        }
#pragma unroll
        for (int h = 0; h < NX; ++h) {
            const int i = tid + 256 * h;
            if constexpr (DP2) {
                if (i < NT * 8) *(int4*) &xs[i >> 3][4 * (i & 7)] = px[h];
            } else {
                if (i < 2 * NT * 4) *(int4*) &xs[i >> 2][4 * (i & 3)] = px[h];
            }
        }
        if (tid < 2 * MR) wds[tid & 1][tid >> 1] = pwd;
        if (tid < 2 * NT) xds[tid & 1][tid >> 1] = pxd;
        __syncthreads();
        if (k0 + KS < k) fetch(k0 + KS);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            int4 xv[TJ][4];
            float dx[TJ];
#pragma unroll
            for (int j = 0; j < TJ; ++j) {
                if constexpr (DP2) {
#pragma unroll
                    for (int m = 0; m < 4; ++m) xv[j][m] = *(const int4*) &xs[tx + 16 * j][16 * b + 4 * m];
                } else {
                    xv[j][0] = *(const int4*) &xs[tx + 16 * j][8 * b];
                    xv[j][1] = *(const int4*) &xs[tx + 16 * j][8 * b + 4];
                    xv[j][2] = *(const int4*) &xs[NT + tx + 16 * j][8 * b];
                    xv[j][3] = *(const int4*) &xs[NT + tx + 16 * j][8 * b + 4];
                }
                dx[j] = xds[b][tx + 16 * j];
            }
#pragma unroll
            for (int i = 0; i < RI; ++i) {
                const int4 wa = *(const int4*) &ws[ty + 16 * i][8 * b], wb = *(const int4*) &ws[ty + 16 * i][8 * b + 4];
                const float wdv = wds[b][ty + 16 * i];
#pragma unroll
                for (int j = 0; j < TJ; ++j) {
                    int s;
                    if constexpr (DP2) {
                        s = __dp2a_lo(xv[j][0].x, wa.x, 0); s = __dp2a_hi(xv[j][0].y, wa.x, s);
                        s = __dp2a_lo(xv[j][0].z, wa.y, s); s = __dp2a_hi(xv[j][0].w, wa.y, s);
                        s = __dp2a_lo(xv[j][1].x, wa.z, s); s = __dp2a_hi(xv[j][1].y, wa.z, s);
                        s = __dp2a_lo(xv[j][1].z, wa.w, s); s = __dp2a_hi(xv[j][1].w, wa.w, s);
                        s = __dp2a_lo(xv[j][2].x, wb.x, s); s = __dp2a_hi(xv[j][2].y, wb.x, s);
                        s = __dp2a_lo(xv[j][2].z, wb.y, s); s = __dp2a_hi(xv[j][2].w, wb.y, s);
                        s = __dp2a_lo(xv[j][3].x, wb.z, s); s = __dp2a_hi(xv[j][3].y, wb.z, s);
                        s = __dp2a_lo(xv[j][3].z, wb.w, s); s = __dp2a_hi(xv[j][3].w, wb.w, s);
                    } else {
                        s = __dp4a(wa.w, xv[j][0].w, __dp4a(wa.z, xv[j][0].z, __dp4a(wa.y, xv[j][0].y, __dp4a(wa.x, xv[j][0].x, 0))));
                        s = __dp4a(wb.w, xv[j][1].w, __dp4a(wb.z, xv[j][1].z, __dp4a(wb.y, xv[j][1].y, __dp4a(wb.x, xv[j][1].x, s))));
                        s <<= 8;
                        s = __dp4a(wa.w, xv[j][2].w, __dp4a(wa.z, xv[j][2].z, __dp4a(wa.y, xv[j][2].y, __dp4a(wa.x, xv[j][2].x, s))));
                        s = __dp4a(wb.w, xv[j][3].w, __dp4a(wb.z, xv[j][3].z, __dp4a(wb.y, xv[j][3].y, __dp4a(wb.x, xv[j][3].x, s))));
                    }
                    acc[i][j] += wdv * dx[j] * (float) s;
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
            if (r < rows && tt < t) y[(size_t) tt * rows + r] = acc[i][j];
        }
}
}  // namespace

template <typename F>
static float time_ms(int reps, F f) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int i = 0; i < 3; ++i) f();
    CK(cudaEventRecord(a));
    for (int i = 0; i < reps; ++i) f();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return ms / reps;
}

int main(int argc, char** argv) {
    const int t = argc > 1 ? atoi(argv[1]) : 1024, reps = argc > 2 ? atoi(argv[2]) : 20;
    // per-card prefill shapes (rows, k): GDN in-proj, attention, out-proj, shared down, shared gate (one of the pair),
    // GDN qkv 2048 x 4096, GR down 256 x 8192, GR up 8192 x 256
    const int shapes[][2] = {{4096, 2048}, {2048, 2048}, {1024, 2048}, {2048, 1024}, {512, 2048}, {2048, 4096}, {256, 8192}, {8192, 256}};
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    printf("t = %d\nshape          i8 ms   x2a2/i8  x2f R8T2  R4T4  R8T4  R4T2 | d2a R8T2  R4T4 | q8p(4x4) | rel err i8 / x2a2 / x2f / d2a\n", t);
    for (auto& s : shapes) {
        const int rows = s[0], k = s[1], nb = k / 32;
        std::vector<uint8_t> w((size_t) rows * k + (size_t) rows * nb * 2);
        std::vector<float> wsc((size_t) rows * nb);
        for (size_t i = 0; i < (size_t) rows * k; ++i) w[i] = (uint8_t) (int8_t) std::max(-127, std::min(127, (int) std::lround(nd(rng) * 40.f)));
        for (size_t b = 0; b < (size_t) rows * nb; ++b) {
            const __half h = __float2half(0.001f + 0.002f * ud(rng));
            wsc[b] = __half2float(h);
            memcpy(&w[(size_t) rows * k + 2 * b], &h, 2);
        }
        const size_t n = (size_t) t * k;
        std::vector<float> x(n);
        for (size_t i = 0; i < n; ++i) {
            float v = nd(rng);
            if (ud(rng) < 0.01f) v *= 20.f;
            if (i % k % 509 == 3) v *= 50.f;
            x[i] = v;
        }
        std::vector<int8_t> q1(n), q2a(n), q2f(n);
        std::vector<int16_t> q16(n);
        std::vector<float> d1((size_t) t * nb), d2a((size_t) t * nb);
        for (size_t b = 0; b < (size_t) t * nb; ++b) {
            float a = 0.f;
            for (int i = 0; i < 32; ++i) a = std::max(a, std::fabs(x[b * 32 + i]));
            const float d = a / 127.f, id = d != 0.f ? 1.f / d : 0.f;
            float r[32], ar = 0.f;
            for (int i = 0; i < 32; ++i) {
                const int q = (int) std::nearbyint(x[b * 32 + i] * id);
                q1[b * 32 + i] = (int8_t) q;
                r[i] = x[b * 32 + i] - (float) q * d;
                ar = std::max(ar, std::fabs(r[i]));
            }
            const float d2 = ar / 127.f, i2 = d2 != 0.f ? 1.f / d2 : 0.f, idf = d != 0.f ? 256.f / d : 0.f;
            for (int i = 0; i < 32; ++i) {
                q2a[b * 32 + i] = (int8_t) std::nearbyint(r[i] * i2);
                const int qf = std::max(-128, std::min(127, (int) std::nearbyint(r[i] * idf)));
                q2f[b * 32 + i] = (int8_t) qf;
                q16[b * 32 + i] = (int16_t) (256 * q1[b * 32 + i] + qf);
            }
            d1[b] = d; d2a[b] = d2;
        }
        uint8_t* dw; int8_t *dq1, *dq2a, *dq2f; int16_t* dq16; float *dd1, *dd2a, *y;
        CK(cudaMalloc(&dw, w.size())); CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dq1, n)); CK(cudaMalloc(&dq2a, n)); CK(cudaMalloc(&dq2f, n)); CK(cudaMalloc(&dq16, 2 * n));
        CK(cudaMalloc(&dd1, (size_t) t * nb * 4)); CK(cudaMalloc(&dd2a, (size_t) t * nb * 4)); CK(cudaMalloc(&y, (size_t) t * rows * 4));
        CK(cudaMemcpy(dq1, q1.data(), n, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dq2a, q2a.data(), n, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq2f, q2f.data(), n, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dq16, q16.data(), 2 * n, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd1, d1.data(), (size_t) t * nb * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dd2a, d2a.data(), (size_t) t * nb * 4, cudaMemcpyHostToDevice));
        const dim3 g8((t + NBT - 1) / NBT, (rows + 127) / 128);
        auto i8 = [&] { mmq_r8_k<false><<<g8, 256>>>(dw, dq1, dd1, y, rows, k, t); };
        auto q8p = [&] { mmq_q8p_k<false><<<dim3((rows + MB - 1) / MB, (t + NBT - 1) / NBT), 256>>>(dw, nullptr, dq1, dd1, y, rows, k, t); };
        auto x2a2 = [&] { mmq_r8_k<false><<<g8, 256>>>(dw, dq1, dd1, y, rows, k, t); mmq_r8_k<true><<<g8, 256>>>(dw, dq2a, dd2a, y, rows, k, t); };
#define XF(RI, TJ, DP) [&] { x2f_k<RI, TJ, DP><<<dim3((t + 16 * TJ - 1) / (16 * TJ), (rows + 16 * RI - 1) / (16 * RI)), 256>>>(dw, dq1, dq2f, dq16, dd1, y, rows, k, t); }
        auto f82 = XF(8, 2, false); auto f44 = XF(4, 4, false); auto f84 = XF(8, 4, false); auto f42 = XF(4, 2, false);
        auto d82 = XF(8, 2, true); auto d44 = XF(4, 4, true);
#undef XF
        // accuracy on 128 rows x 64 tokens
        const int rc = std::min(rows, 128), tc = std::min(t, 64);
        std::vector<double> ref((size_t) tc * rc);
        double ry = 0.0;
        for (int tt = 0; tt < tc; ++tt)
            for (int r = 0; r < rc; ++r) {
                double a = 0.0;
                for (int i = 0; i < k; ++i) a += (double) (int8_t) w[(size_t) r * k + i] * wsc[(size_t) r * nb + i / 32] * x[(size_t) tt * k + i];
                ref[(size_t) tt * rc + r] = a; ry += a * a;
            }
        std::vector<float> got((size_t) t * rows), keep;
        auto err = [&](auto f) {
            CK(cudaMemset(y, 0, (size_t) t * rows * 4));
            f(); CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost));
            double e = 0.0;
            for (int tt = 0; tt < tc; ++tt)
                for (int r = 0; r < rc; ++r) { const double d = got[(size_t) tt * rows + r] - ref[(size_t) tt * rc + r]; e += d * d; }
            return std::sqrt(e / ry);
        };
        const double e0 = err(i8), e1 = err(x2a2), e2 = err(f82);
        keep = got;
        const double e3 = err(d82);
        const bool same = keep == got;
        bool tiles_same = true;
        err(f44); tiles_same &= keep == got; err(f84); tiles_same &= keep == got; err(f42); tiles_same &= keep == got;
        float m[10] = {};
        for (int rep = 0; rep < 2; ++rep) {   // A B ... B A
            m[0] += time_ms(reps, i8); m[1] += time_ms(reps, x2a2); m[2] += time_ms(reps, f82); m[3] += time_ms(reps, f44); m[4] += time_ms(reps, f84);
            m[5] += time_ms(reps, f42); m[6] += time_ms(reps, d82); m[7] += time_ms(reps, d44); m[8] += time_ms(reps, q8p);
            m[8] += time_ms(reps, q8p); m[7] += time_ms(reps, d44); m[6] += time_ms(reps, d82); m[5] += time_ms(reps, f42); m[4] += time_ms(reps, f84);
            m[3] += time_ms(reps, f44); m[2] += time_ms(reps, f82); m[1] += time_ms(reps, x2a2); m[0] += time_ms(reps, i8);
        }
        const float b = m[0];
        printf("%5d x %-5d %7.4f  %6.3f   %6.3f  %5.3f %5.3f %5.3f | %6.3f  %5.3f | %6.3f  | %.2e / %.2e / %.2e / %.2e %s%s\n", rows, k, b / 4, m[1] / b, m[2] / b, m[3] / b, m[4] / b,
               m[5] / b, m[6] / b, m[7] / b, m[8] / b, e0, e1, e2, e3, same ? "x2f==d2a" : "x2f!=d2a", tiles_same ? " tiles==" : " tiles!=");
        CK(cudaFree(dw)); CK(cudaFree(dq1)); CK(cudaFree(dq2a)); CK(cudaFree(dq2f)); CK(cudaFree(dq16));
        CK(cudaFree(dd1)); CK(cudaFree(dd2a)); CK(cudaFree(y));
    }
    return 0;
}
