// PP-1: activation precision in the Q8_0 planes matvec (decode T = 1, verify T = 2..8) on GP104.
// Arms, each on the same weights and activations:
//   i8   production int8 (q8_0_matvec_dp4a_k<T, true> at T = 1, q8p_t_smem_k<T> at T >= 2)
//   x2a  production adaptive x2 (E091: plane-2 scale amax(r) / 127; NP = 2 kernels)
//   x2f  fixed-scale x2: plane-2 scale d1 / 256, planes interleaved per 8 values (one 16-byte load: q1 x8 | q2 x8),
//        I = 256 dot(w, q1) + dot(w, q2) in one integer chain, one activation scale (d1 / 256), int8 epilogue
//   d2a  packed INT16 activations (q16 = 256 q1 + q2, same numbers as x2f) x int8 weights with DP2A (lo / hi)
// Accuracy: every arm against an f64 product of the dequantised weights and the unrounded f32 x.
// build: nvcc -O3 -std=c++17 -arch=sm_61 -Xcompiler -mno-avx -o target/prec/x2mv_bench bench/kern/x2mv_bench.cu
// usage: x2mv_bench [reps=200]
#include "../../crates/wm-cuda/kernels/q8_0_matvec_dp4a.cu"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

namespace {
// x2f, global loads (structure of q8_0_matvec_dp4a_k<T, true>): xq [T][k / 8] int4 = (q1 x8, q2 x8), xd [T][nb] = d1 / 256
template <int T, bool DP2>
__global__ void xf_mv_k(const uint8_t* __restrict__ w, const int4* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y, int rows, int k) {
    const int row = blockIdx.x * WARPS + threadIdx.y;
    if (row >= rows) return;
    const int lane = threadIdx.x, nb = k / QK, sub = lane & 3;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int b = lane >> 2; b < nb; b += 8) {
        const size_t block = (size_t) row * nb + b;
        const unsigned short scale = __ldg((const unsigned short*) (w + (size_t) rows * k) + block);
        const int2 wv = __ldg((const int2*) (w + block * QK) + sub);
        const float dw = __half2float(__ushort_as_half(scale));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int4 xv = __ldg(xq + ((size_t) t * k + (size_t) b * QK + 8 * sub) / 8);
            int s;
            if constexpr (DP2) {
                s = __dp2a_lo(xv.x, wv.x, 0);
                s = __dp2a_hi(xv.y, wv.x, s);
                s = __dp2a_lo(xv.z, wv.y, s);
                s = __dp2a_hi(xv.w, wv.y, s);
            } else {
                s = __dp4a(wv.y, xv.y, __dp4a(wv.x, xv.x, 0));
                s = __dp4a(wv.y, xv.w, __dp4a(wv.x, xv.z, s << 8));
            }
            acc[t] += dw * __ldg(xd + (size_t) t * nb + b) * (float) s;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) y[(size_t) t * rows + row] = v;
    }
}
// x2f / d2a, activations staged in shared memory (structure of q8p_t_smem_k)
template <int T, bool DP2, int UN = 0>
__global__ void __launch_bounds__(256) xf_t_smem_k(const uint8_t* __restrict__ w, const int4* __restrict__ xq, const float* __restrict__ xd,
                                                   float* __restrict__ y, int rows, int k) {
    extern __shared__ int4 smem4[];
    const int nb = k / QK;
    float* ds = (float*) (smem4 + (size_t) T * k / 8);
    const int tid = threadIdx.y * 32 + threadIdx.x, nth = blockDim.x * blockDim.y;
    for (int i = tid; i < T * k / 8; i += nth) smem4[i] = __ldg(xq + i);
    for (int i = tid; i < T * nb; i += nth) ds[i] = __ldg(xd + i);
    __syncthreads();
    const int lane = threadIdx.x, sub = lane & 3;
    for (int row = blockIdx.x * blockDim.y + threadIdx.y; row < rows; row += gridDim.x * blockDim.y) {
        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.f;
        auto step = [&](int b) {
            const size_t block = (size_t) row * nb + b;
            const unsigned short scale = __ldg((const unsigned short*) (w + (size_t) rows * k) + block);
            const int2 wv = __ldg((const int2*) (w + block * QK) + sub);
            const float dw = __half2float(__ushort_as_half(scale));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int4 xv = smem4[((size_t) t * k + (size_t) b * QK + 8 * sub) / 8];
                int s;
                if constexpr (DP2) {
                    s = __dp2a_lo(xv.x, wv.x, 0);
                    s = __dp2a_hi(xv.y, wv.x, s);
                    s = __dp2a_lo(xv.z, wv.y, s);
                    s = __dp2a_hi(xv.w, wv.y, s);
                } else {
                    s = __dp4a(wv.y, xv.y, __dp4a(wv.x, xv.x, 0));
                    s = __dp4a(wv.y, xv.w, __dp4a(wv.x, xv.z, s << 8));
                }
                acc[t] += dw * ds[t * nb + b] * (float) s;
            }
        };
        if constexpr (UN == 0) {
            for (int b = lane >> 2; b < nb; b += 8) step(b);
        } else {
#pragma unroll UN
            for (int b = lane >> 2; b < nb; b += 8) step(b);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) y[(size_t) t * rows + row] = v;
        }
    }
}
}  // namespace

struct Ops {
    // host
    std::vector<float> x;                   // [T][k]
    std::vector<int8_t> q1, q2a, q2f;       // [T][k]
    std::vector<float> d1, d2a, df;         // [T][nb]   (df = d1 / 256)
    std::vector<int8_t> il;                 // x2f interleaved [T][k / 8][16]
    std::vector<int16_t> q16;               // [T][k]
};

static void quantise(Ops& o, int T, int k) {
    const int nb = k / 32;
    o.q1.resize((size_t) T * k); o.q2a.resize(o.q1.size()); o.q2f.resize(o.q1.size()); o.q16.resize(o.q1.size());
    o.d1.resize((size_t) T * nb); o.d2a.resize(o.d1.size()); o.df.resize(o.d1.size());
    o.il.resize((size_t) T * k * 2);
    for (int b = 0; b < T * nb; ++b) {
        const float* v = &o.x[(size_t) b * 32];
        float a = 0.f;
        for (int i = 0; i < 32; ++i) a = std::max(a, std::fabs(v[i]));
        const float d = a / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        float r[32], ar = 0.f;
        for (int i = 0; i < 32; ++i) {
            const int q = (int) std::nearbyint(v[i] * id);
            o.q1[(size_t) b * 32 + i] = (int8_t) q;
            r[i] = v[i] - (float) q * d;
            ar = std::max(ar, std::fabs(r[i]));
        }
        const float d2 = ar / 127.f, i2 = d2 != 0.f ? 1.f / d2 : 0.f;
        const float df = d * (1.f / 256.f), idf = df != 0.f ? 1.f / df : 0.f;
        for (int i = 0; i < 32; ++i) {
            o.q2a[(size_t) b * 32 + i] = (int8_t) std::nearbyint(r[i] * i2);
            const int qf = std::max(-128, std::min(127, (int) std::nearbyint(r[i] * idf)));
            o.q2f[(size_t) b * 32 + i] = (int8_t) qf;
            o.q16[(size_t) b * 32 + i] = (int16_t) (256 * o.q1[(size_t) b * 32 + i] + qf);
        }
        o.d1[b] = d; o.d2a[b] = d2; o.df[b] = df;
        for (int g = 0; g < 4; ++g)
            for (int i = 0; i < 8; ++i) {
                o.il[((size_t) b * 4 + g) * 16 + i] = o.q1[(size_t) b * 32 + 8 * g + i];
                o.il[((size_t) b * 4 + g) * 16 + 8 + i] = o.q2f[(size_t) b * 32 + 8 * g + i];
            }
    }
}

template <typename F>
static float time_ms(int reps, F f) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int i = 0; i < 5; ++i) f();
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
    const int reps = argc > 1 ? atoi(argv[1]) : 200;
    // per-card decode shapes (rows, k): GDN in-proj, attention qkv, out-proj, shared gate|up, shared down, GR down
    // (256 x 8192), GR up (8192 x 256), the head shard (124,000 x 2048: weight-read dominated)
    const int shapes[][2] = {{4096, 2048}, {2048, 2048}, {1024, 2048}, {2048, 1024}, {256, 8192}, {8192, 256}, {124000, 2048}};
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    printf("shape            T   i8 ms    x2a/i8  x2f/i8  d2a/i8   rel err (rms of y error / rms y): i8 / x2a / x2f / d2a\n");
    for (auto& s : shapes) {
        const int rows = s[0], k = s[1], nb = k / 32;
        // weights: planes layout, int8 quants then f16 scales
        std::vector<uint8_t> w((size_t) rows * k + (size_t) rows * nb * 2);
        std::vector<float> wsc((size_t) rows * nb);
        for (size_t i = 0; i < (size_t) rows * k; ++i) w[i] = (uint8_t) (int8_t) std::max(-127, std::min(127, (int) std::lround(nd(rng) * 40.f)));
        for (size_t b = 0; b < (size_t) rows * nb; ++b) {
            const __half h = __float2half(0.001f + 0.002f * ud(rng));
            wsc[b] = __half2float(h);
            memcpy(&w[(size_t) rows * k + 2 * b], &h, 2);
        }
        uint8_t* dw; CK(cudaMalloc(&dw, w.size())); CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        for (int T : {1, 2, 3, 4, 8}) {
            Ops o;
            o.x.resize((size_t) T * k);
            // heavy-tailed activations: normal, 1% outliers x 20, a few fixed hot channels x 50
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < k; ++i) {
                    float v = nd(rng);
                    if (ud(rng) < 0.01f) v *= 20.f;
                    if (i % 509 == 3) v *= 50.f;
                    o.x[(size_t) t * k + i] = v;
                }
            quantise(o, T, k);
            int8_t *q1, *q2a, *q2f; float *d1, *d2a, *df, *y; int4 *il, *q16;
            const size_t n = (size_t) T * k;
            CK(cudaMalloc(&q1, n)); CK(cudaMalloc(&q2a, n)); CK(cudaMalloc(&q2f, n));
            CK(cudaMalloc(&il, 2 * n)); CK(cudaMalloc(&q16, 2 * n));
            CK(cudaMalloc(&d1, T * nb * 4)); CK(cudaMalloc(&d2a, T * nb * 4)); CK(cudaMalloc(&df, T * nb * 4));
            CK(cudaMalloc(&y, (size_t) T * rows * 4));
            CK(cudaMemcpy(q1, o.q1.data(), n, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(q2a, o.q2a.data(), n, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(q2f, o.q2f.data(), n, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(il, o.il.data(), 2 * n, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(q16, o.q16.data(), 2 * n, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d1, o.d1.data(), T * nb * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d2a, o.d2a.data(), T * nb * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(df, o.df.data(), T * nb * 4, cudaMemcpyHostToDevice));
            MP ma{}; ma.q[0] = q2a; ma.d[0] = d2a;
            const dim3 g((rows + WARPS - 1) / WARPS), bl(32, WARPS), b2(32, 8);
            const int g2 = std::min((rows + 7) / 8, sm_count() * 8);
            const size_t sm1 = (size_t) T * k + (size_t) T * nb * 4, sm2 = 2 * sm1;
            const bool smem = T >= 2 && sm2 <= 48 * 1024;
            auto run_i8 = [&] {
                if (T == 1 || !(sm1 <= 48 * 1024)) {
                    switch (T) { case 1: q8_0_matvec_dp4a_k<1, true><<<g, bl>>>(dw, q1, d1, y, rows, k); break;
                                 case 2: q8_0_matvec_dp4a_k<2, true><<<g, bl>>>(dw, q1, d1, y, rows, k); break;
                                 case 3: q8_0_matvec_dp4a_k<3, true><<<g, bl>>>(dw, q1, d1, y, rows, k); break;
                                 case 4: q8_0_matvec_dp4a_k<4, true><<<g, bl>>>(dw, q1, d1, y, rows, k); break;
                                 case 8: q8_0_matvec_dp4a_k<8, true><<<g, bl>>>(dw, q1, d1, y, rows, k); break; }
                } else {
                    switch (T) { case 2: q8p_t_smem_k<2><<<g2, b2, sm1>>>(dw, q1, d1, y, rows, k); break;
                                 case 3: q8p_t_smem_k<3><<<g2, b2, sm1>>>(dw, q1, d1, y, rows, k); break;
                                 case 4: q8p_t_smem_k<4><<<g2, b2, sm1>>>(dw, q1, d1, y, rows, k); break;
                                 case 8: q8p_t_smem_k<8><<<g2, b2, sm1>>>(dw, q1, d1, y, rows, k); break; }
                }
            };
            auto run_x2a = [&] {
                if (!smem) {
                    switch (T) { case 1: q8_0_matvec_dp4a_k<1, true, WARPS, false, false, 2><<<g, bl>>>(dw, q1, d1, y, rows, k, nullptr, nullptr, nullptr, ma); break;
                                 case 2: q8_0_matvec_dp4a_k<2, true, WARPS, false, false, 2><<<g, bl>>>(dw, q1, d1, y, rows, k, nullptr, nullptr, nullptr, ma); break;
                                 case 3: q8_0_matvec_dp4a_k<3, true, WARPS, false, false, 2><<<g, bl>>>(dw, q1, d1, y, rows, k, nullptr, nullptr, nullptr, ma); break;
                                 case 4: q8_0_matvec_dp4a_k<4, true, WARPS, false, false, 2><<<g, bl>>>(dw, q1, d1, y, rows, k, nullptr, nullptr, nullptr, ma); break;
                                 case 8: q8_0_matvec_dp4a_k<8, true, WARPS, false, false, 2><<<g, bl>>>(dw, q1, d1, y, rows, k, nullptr, nullptr, nullptr, ma); break; }
                } else {
                    // the production x2 smem kernel reads plane 2 right after plane 1 in the same staging: copy the layout
                    switch (T) { case 2: q8p_t_smem_k<2, 2><<<g2, b2, sm2>>>(dw, q1, d1, y, rows, k, ma); break;
                                 case 3: q8p_t_smem_k<3, 2><<<g2, b2, sm2>>>(dw, q1, d1, y, rows, k, ma); break;
                                 case 4: q8p_t_smem_k<4, 2><<<g2, b2, sm2>>>(dw, q1, d1, y, rows, k, ma); break;
                                 case 8: q8p_t_smem_k<8, 2><<<g2, b2, sm2>>>(dw, q1, d1, y, rows, k, ma); break; }
                }
            };
            auto run_xf = [&](bool dp2) {
                const int4* xa = dp2 ? q16 : il;
                if (!smem) {
#define XF(TT) case TT: dp2 ? xf_mv_k<TT, true><<<g, bl>>>(dw, xa, df, y, rows, k) : xf_mv_k<TT, false><<<g, bl>>>(dw, xa, df, y, rows, k); break;
                    switch (T) { XF(1) XF(2) XF(3) XF(4) XF(8) }
#undef XF
                } else {
#define XS(TT) case TT: dp2 ? xf_t_smem_k<TT, true><<<g2, b2, sm2>>>(dw, xa, df, y, rows, k) : xf_t_smem_k<TT, false><<<g2, b2, sm2>>>(dw, xa, df, y, rows, k); break;
                    switch (T) { XS(2) XS(3) XS(4) XS(8) }
#undef XS
                }
            };
            // accuracy: f64 reference on the first min(rows, 512) rows
            const int rc = std::min(rows, 512);
            std::vector<double> ref((size_t) T * rc);
            double ry = 0.0;
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < rc; ++r) {
                    double a = 0.0;
                    for (int i = 0; i < k; ++i) a += (double) (int8_t) w[(size_t) r * k + i] * wsc[(size_t) r * nb + i / 32] * o.x[(size_t) t * k + i];
                    ref[(size_t) t * rc + r] = a; ry += a * a;
                }
            auto err = [&](auto f) {
                f(); CK(cudaDeviceSynchronize());
                std::vector<float> got((size_t) T * rows);
                CK(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost));
                double e = 0.0;
                for (int t = 0; t < T; ++t)
                    for (int r = 0; r < rc; ++r) { const double d = got[(size_t) t * rows + r] - ref[(size_t) t * rc + r]; e += d * d; }
                return std::sqrt(e / ry);
            };
            const double e0 = err(run_i8), e1 = err(run_x2a), e2 = err([&] { run_xf(false); }), e3 = err([&] { run_xf(true); });
            // x2f and d2a carry the same numbers: compare bitwise
            std::vector<float> ya((size_t) T * rows), yb((size_t) T * rows);
            run_xf(false); CK(cudaMemcpy(ya.data(), y, ya.size() * 4, cudaMemcpyDeviceToHost));
            run_xf(true); CK(cudaMemcpy(yb.data(), y, yb.size() * 4, cudaMemcpyDeviceToHost));
            const bool same = memcmp(ya.data(), yb.data(), ya.size() * 4) == 0;
            // timing, interleaved A B C D D C B A
            float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
            for (int rep = 0; rep < 2; ++rep) {
                t0 += time_ms(reps, run_i8); t1 += time_ms(reps, run_x2a); t2 += time_ms(reps, [&] { run_xf(false); }); t3 += time_ms(reps, [&] { run_xf(true); });
                t3 += time_ms(reps, [&] { run_xf(true); }); t2 += time_ms(reps, [&] { run_xf(false); }); t1 += time_ms(reps, run_x2a); t0 += time_ms(reps, run_i8);
            }
            if (smem) {
                auto un = [&](auto kern) { return time_ms(reps, [&] { kern<<<g2, b2, sm2>>>(dw, il, df, y, rows, k); }); };
                float u[4] = {};
#define UNV(TT) if (T == TT) { u[0] = un(xf_t_smem_k<TT, false, 1>); u[1] = un(xf_t_smem_k<TT, false, 2>); u[2] = un(xf_t_smem_k<TT, false, 4>); u[3] = un(xf_t_smem_k<TT, false, 8>); }
                UNV(2) UNV(3) UNV(4) UNV(8)
#undef UNV
                printf("    x2f smem unroll 1/2/4/8 vs i8: %.3f %.3f %.3f %.3f\n", u[0] / (t0 / 4), u[1] / (t0 / 4), u[2] / (t0 / 4), u[3] / (t0 / 4));
            }
            printf("%6d x %-6d %2d  %7.4f  %6.3f  %6.3f  %6.3f   %.2e / %.2e / %.2e / %.2e %s%s\n", rows, k, T, t0 / 4, t1 / t0, t2 / t0, t3 / t0, e0, e1, e2, e3,
                   same ? "(x2f == d2a bitwise)" : "(x2f != d2a)", smem ? " smem" : "");
            CK(cudaFree(q1)); CK(cudaFree(q2a)); CK(cudaFree(q2f)); CK(cudaFree(il)); CK(cudaFree(q16));
            CK(cudaFree(d1)); CK(cudaFree(d2a)); CK(cudaFree(df)); CK(cudaFree(y));
        }
        CK(cudaFree(dw));
    }
    return 0;
}
