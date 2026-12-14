// PP-6: the engine's two-plane prefill GEMM (prefill.cu mmq_x2f_k) by MODE, plain and SwiGLU, vs the int8 production
// kernels and X2P-3's two-pass adaptive x2. MODE 0 fixed scale one chain (engine x2f), 1 fixed scale two independent
// chains (bitwise 0), 2 fused adaptive (two chains, two scales), 3 fixed scale by DP2A on q16 packed at staging (PP-11). Accuracy: rel L2 vs an f64 product of the dequantised
// weights and the unrounded activations (SwiGLU: f64 silu(g) u). Timing: CUDA events, ABBA over 2 rounds.
// build: nvcc -O3 -std=c++17 -arch=sm_61 -Xcompiler -mno-avx -Xptxas -v -o target/prec/x2mm2_bench bench/kern/x2mm2_bench.cu
// usage: x2mm2_bench [t=1024] [reps=20]
#include "../../crates/wm-cuda/kernels/prefill.cu"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <functional>

extern "C" int wm_act_passes() { return 1; }
extern "C" int wm_act_np_at(const void*, const char*) { return 2; }
extern "C" int wm_act_np(const void*) { return 1; }
extern "C" int wm_act_fixed() { return 0; }
extern "C" int wm_qx_plane2(const int8_t*, const int8_t**, const float**) { return 1; }
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

template <class F>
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

struct W {
    std::vector<uint8_t> h;
    std::vector<float> sc;
    uint8_t* d = nullptr;
};
static W make_w(int rows, int k, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    const int nb = k / 32;
    W w;
    w.h.resize((size_t) rows * k + (size_t) rows * nb * 2);
    w.sc.resize((size_t) rows * nb);
    for (size_t i = 0; i < (size_t) rows * k; ++i) w.h[i] = (uint8_t) (int8_t) std::max(-127, std::min(127, (int) std::lround(nd(rng) * 40.f)));
    for (size_t b = 0; b < (size_t) rows * nb; ++b) {
        const __half hh = __float2half(0.001f + 0.002f * ud(rng));
        w.sc[b] = __half2float(hh);
        memcpy(&w.h[(size_t) rows * k + 2 * b], &hh, 2);
    }
    CK(cudaMalloc(&w.d, w.h.size()));
    CK(cudaMemcpy(w.d, w.h.data(), w.h.size(), cudaMemcpyHostToDevice));
    return w;
}

int main(int argc, char** argv) {
    const int t = argc > 1 ? atoi(argv[1]) : 1024, reps = argc > 2 ? atoi(argv[2]) : 20;
    // plain: GDN in-proj, attention, out-proj, shared down, GDN qkv, GR down, GR up; SwiGLU: shared gate/up (512 and 1024 rows per card)
    const int shapes[][3] = {{4096, 2048, 0}, {2048, 2048, 0}, {1024, 2048, 0}, {2048, 1024, 0}, {2048, 4096, 0}, {256, 8192, 0}, {8192, 256, 0},
                             {512, 2048, 1}, {1024, 2048, 1}};
    std::mt19937 rng(17);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    printf("t = %d   times / int8 production (plain: mmq_r8_k, SwiGLU: mmq_q8p_k<true,MB,2>)\n", t);
    printf("shape            i8 ms  2pass-ad | m0 R8T2 m1 R8T2 m2 R8T2 | m0 R4T2 m3 R8T2 | rel err i8 / 2pass / m0 / m2  m0==m1 m0==m3\n");
    for (auto& s : shapes) {
        const int rows = s[0], k = s[1], nb = k / 32;
        const bool sw = s[2];
        W g = make_w(rows, k, rng), u = sw ? make_w(rows, k, rng) : W{};
        const size_t n = (size_t) t * k;
        std::vector<float> x(n);
        for (size_t i = 0; i < n; ++i) {
            float v = nd(rng);
            if (ud(rng) < 0.01f) v *= 20.f;
            if (i % k % 509 == 3) v *= 50.f;
            x[i] = v;
        }
        std::vector<int8_t> q1(n), q2a(n), q2f(n);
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
            const float d2 = ar / 127.f, i2 = d2 != 0.f ? 1.f / d2 : 0.f, idf = id * 256.f;
            for (int i = 0; i < 32; ++i) {
                q2a[b * 32 + i] = (int8_t) std::nearbyint(r[i] * i2);
                q2f[b * 32 + i] = (int8_t) std::max(-128, std::min(127, (int) std::nearbyint(r[i] * idf)));
            }
            d1[b] = d;
            d2a[b] = d2;
        }
        int8_t *dq1, *dq2a, *dq2f;
        float *dd1, *dd2a, *y, *ys;
        CK(cudaMalloc(&dq1, n)); CK(cudaMalloc(&dq2a, n)); CK(cudaMalloc(&dq2f, n));
        CK(cudaMalloc(&dd1, (size_t) t * nb * 4)); CK(cudaMalloc(&dd2a, (size_t) t * nb * 4));
        CK(cudaMalloc(&y, (size_t) t * rows * 4)); CK(cudaMalloc(&ys, (size_t) t * rows * 4));
        CK(cudaMemcpy(dq1, q1.data(), n, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dq2a, q2a.data(), n, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq2f, q2f.data(), n, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd1, d1.data(), (size_t) t * nb * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dd2a, d2a.data(), (size_t) t * nb * 4, cudaMemcpyHostToDevice));
        const dim3 g8((t + NBT - 1) / NBT, (rows + 127) / 128), g82((t + 31) / 32, (rows + 127) / 128), g42((t + 31) / 32, (rows + 63) / 64);
        const uint8_t *gw = g.d, *uw = sw ? u.d : nullptr;
        std::function<void()> i8, two, m0, m1, m2, r40, r42;
        if (!sw) {
            i8 = [&] { mmq_r8_k<false><<<g8, 256>>>(gw, dq1, dd1, y, rows, k, t); };
            two = [&] { mmq_r8_k<false><<<g8, 256>>>(gw, dq1, dd1, y, rows, k, t); mmq_r8_k<true><<<g8, 256>>>(gw, dq2a, dd2a, y, rows, k, t); };
            m0 = [&] { mmq_x2f_k<8, 2, false, 0><<<g82, 256>>>(gw, nullptr, dq1, dq2f, dd1, y, rows, k, t); };
            m1 = [&] { mmq_x2f_k<8, 2, false, 1><<<g82, 256>>>(gw, nullptr, dq1, dq2f, dd1, y, rows, k, t); };
            m2 = [&] { mmq_x2f_k<8, 2, false, 2><<<g82, 256>>>(gw, nullptr, dq1, dq2a, dd1, y, rows, k, t, dd2a); };
            r40 = [&] { mmq_x2f_k<4, 2, false, 0><<<g42, 256>>>(gw, nullptr, dq1, dq2f, dd1, y, rows, k, t); };
            r42 = [&] { mmq_x2f_k<8, 2, false, 3><<<g82, 256>>>(gw, nullptr, dq1, dq2f, dd1, y, rows, k, t); };   // PP-11 DP2A
        } else {
            const size_t nn = (size_t) t * rows;
            i8 = [&] { mmq_q8p_k<true, MB, 2><<<dim3((rows + MB - 1) / MB, (t + NBT - 1) / NBT), 256>>>(gw, uw, dq1, dd1, y, rows, k, t); };
            two = [&, nn] {   // X2P-3: four passes, then silu(g) u
                mmq_r8_k<false><<<g8, 256>>>(gw, dq1, dd1, y, rows, k, t); mmq_r8_k<true><<<g8, 256>>>(gw, dq2a, dd2a, y, rows, k, t);
                mmq_r8_k<false><<<g8, 256>>>(uw, dq1, dd1, ys, rows, k, t); mmq_r8_k<true><<<g8, 256>>>(uw, dq2a, dd2a, ys, rows, k, t);
                x2_swiglu_k<<<(unsigned) ((nn + 255) / 256), 256>>>(y, ys, nn);
            };
            m0 = [&] { mmq_x2f_k<8, 2, true, 0><<<g82, 256>>>(gw, uw, dq1, dq2f, dd1, y, rows, k, t); };
            m1 = [&] { mmq_x2f_k<8, 2, true, 1><<<g82, 256>>>(gw, uw, dq1, dq2f, dd1, y, rows, k, t); };
            m2 = [&] { mmq_x2f_k<8, 2, true, 2><<<g82, 256>>>(gw, uw, dq1, dq2a, dd1, y, rows, k, t, dd2a); };
            r40 = [&] { mmq_x2f_k<4, 2, true, 0><<<g42, 256>>>(gw, uw, dq1, dq2f, dd1, y, rows, k, t); };
            r42 = [&] { mmq_x2f_k<8, 2, true, 3><<<g82, 256>>>(gw, uw, dq1, dq2f, dd1, y, rows, k, t); };   // PP-11 DP2A
        }
        // f64 reference on 128 rows x 64 tokens
        const int rc = std::min(rows, 128), tc = std::min(t, 64);
        std::vector<double> ref((size_t) tc * rc);
        double ry = 0.0;
        auto dot = [&](const W& m, int r, int tt) {
            double a = 0.0;
            for (int i = 0; i < k; ++i) a += (double) (int8_t) m.h[(size_t) r * k + i] * m.sc[(size_t) r * nb + i / 32] * x[(size_t) tt * k + i];
            return a;
        };
        for (int tt = 0; tt < tc; ++tt)
            for (int r = 0; r < rc; ++r) {
                double v = dot(g, r, tt);
                if (sw) v = v / (1.0 + std::exp(-v)) * dot(u, r, tt);
                ref[(size_t) tt * rc + r] = v;
                ry += v * v;
            }
        std::vector<float> got((size_t) t * rows), keep;
        auto err = [&](std::function<void()>& f) {
            CK(cudaMemset(y, 0, (size_t) t * rows * 4));
            f();
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost));
            double e = 0.0;
            for (int tt = 0; tt < tc; ++tt)
                for (int r = 0; r < rc; ++r) {
                    const double d = got[(size_t) tt * rows + r] - ref[(size_t) tt * rc + r];
                    e += d * d;
                }
            return std::sqrt(e / ry);
        };
        const double e0 = err(i8), e1 = err(two), e2 = err(m0);
        keep = got;
        err(m1);
        const bool same = keep == got;
        err(r42);
        const bool same3 = keep == got;
        const double e3 = err(m2);
        std::function<void()>* arms[] = {&i8, &two, &m0, &m1, &m2, &r40, &r42};
        float m[7] = {};
        for (int rep = 0; rep < 2; ++rep) {
            for (int a = 0; a < 7; ++a) m[a] += time_ms(reps, *arms[a]);
            for (int a = 6; a >= 0; --a) m[a] += time_ms(reps, *arms[a]);
        }
        const float b = m[0];
        printf("%5d x %-5d %s %7.4f  %6.3f   | %6.3f  %6.3f  %6.3f  | %6.3f  %6.3f  | %.2e / %.2e / %.2e / %.2e  %s %s\n", rows, k, sw ? "sw" : "  ", b / 4, m[1] / b,
               m[2] / b, m[3] / b, m[4] / b, m[5] / b, m[6] / b, e0, e1, e2, e3, same ? "yes" : "NO", same3 ? "yes" : "NO");
        CK(cudaFree(dq1)); CK(cudaFree(dq2a)); CK(cudaFree(dq2f)); CK(cudaFree(dd1)); CK(cudaFree(dd2a)); CK(cudaFree(y)); CK(cudaFree(ys));
        CK(cudaFree(g.d));
        if (sw) CK(cudaFree(u.d));
    }
    return 0;
}
