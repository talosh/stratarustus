// Upstream's fused_gr_read_multi at Qwen4 shapes (n_embd 2048, hc 4, rank 256), cold weights: the head-to-head for
// our hc_gated_residual (EXPERIMENTS E021/E025). Upstream's own fused_gr_bench hard-codes another model's geometry
// (2560 / 320), so this is a minimal copy of its timing loop at our shapes. Built by bench/upstream/build.sh against
// the pinned upstream build; nothing in upstream/ is modified.
//
//   fused_gr_qwen4 [iters=200] [cold sets=16]
// Two variants: the default BF16 weights, and the GGUF's Q8_0 (q8_down / q8_up / q8_inject, upstream's STRATA_HC_Q8 path).
// apply = false: no folded previous write (our kernels don't fold it either).
#include "strata/kernels/fused_gr.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));      \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

static uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

template <class T> static T* up(const std::vector<T>& v) {
    T* d;
    CK(cudaMalloc(&d, v.size() * sizeof(T)));
    CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    const int sets = argc > 2 ? std::atoi(argv[2]) : 16;
    const int N = 2048, HC = 4, D = N * HC, LR = 256, TMAX = 4;
    if (!K::fused_gr_supported(N, HC, LR)) {
        std::printf("fused_gr_supported(%d, %d, %d) = false\n", N, HC, LR);
        return 2;
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto mat = [&](size_t n, float sc) {
        std::vector<uint16_t> w(n);
        for (auto& x : w) x = bf16(nd(rng) * sc);
        return w;
    };
    struct Set {
        uint16_t *down, *upw, *inj;
        uint8_t *qd, *qu, *qi;
        float* norm;
    };
    std::vector<Set> S(sets);
    for (auto& s : S) {
        auto wd = mat((size_t) LR * D, 1.f / std::sqrt((float) D)), wu = mat((size_t) D * LR, 1.f / std::sqrt((float) LR)),
             wi = mat((size_t) HC * D, 1.f / std::sqrt((float) D));
        s.down = up(wd), s.upw = up(wu), s.inj = up(wi);
        CK(cudaMalloc(&s.qd, wd.size() / 32 * 34));
        CK(cudaMalloc(&s.qu, wu.size() / 32 * 34));
        CK(cudaMalloc(&s.qi, wi.size() / 32 * 34));
        K::fused_gr_quantize_q8_0(s.down, s.qd, (int64_t) wd.size() / 32, nullptr);
        K::fused_gr_quantize_q8_0(s.upw, s.qu, (int64_t) wu.size() / 32, nullptr);
        K::fused_gr_quantize_q8_0(s.inj, s.qi, (int64_t) wi.size() / 32, nullptr);
        std::vector<float> nw(D);
        for (auto& x : nw) x = 1.f + 0.1f * nd(rng);
        s.norm = up(nw);
    }
    CK(cudaDeviceSynchronize());
    std::vector<float> hr((size_t) TMAX * D);
    for (auto& x : hr) x = nd(rng);
    float* R = up(hr);
    float *lo, *rs, *inj, *mixed, *xn;
    CK(cudaMalloc(&lo, TMAX * LR * 4));
    CK(cudaMalloc(&rs, TMAX * HC * 4));
    CK(cudaMalloc(&inj, TMAX * HC * 4));
    CK(cudaMalloc(&mixed, TMAX * N * 4));
    CK(cudaMalloc(&xn, (size_t) TMAX * D * 4));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    const double bytes_bf16 = 2.0 * (2.0 * LR * D + HC * D), bytes_q8 = 34.0 / 32 * (2.0 * LR * D + HC * D);
    for (int q8 = 0; q8 < 2; ++q8) {
        for (int T = 1; T <= TMAX; ++T) {
            std::vector<float> ms;
            for (int it = 0; it < iters + 1; ++it) {
                const Set& s = S[it % sets];
                K::FusedGrArgs args[TMAX];
                for (int t = 0; t < T; ++t) {
                    K::FusedGrArgs& g = args[t];
                    g.R = R + (size_t) t * D;
                    g.R_out = R + (size_t) t * D;
                    g.w_norm = s.norm;
                    g.w_down = s.down;
                    g.w_up = s.upw;
                    g.w_inject = s.inj;
                    if (q8) g.q8_down = s.qd, g.q8_up = s.qu, g.q8_inject = s.qi;
                    g.lo = lo + t * LR;
                    g.rs = rs + t * HC;
                    g.inject_out = inj + t * HC;
                    g.mixed = mixed + (size_t) t * N;
                }
                CK(cudaEventRecord(a));
                K::fused_gr_read_multi(args, T, xn, nullptr);
                CK(cudaEventRecord(b));
                CK(cudaEventSynchronize(b));
                float m;
                CK(cudaEventElapsedTime(&m, a, b));
                if (it > 0) ms.push_back(m);
            }
            std::sort(ms.begin(), ms.end());
            const double med = ms[ms.size() / 2], by = q8 ? bytes_q8 : bytes_bf16;
            std::printf("upstream fused_gr_read_multi %s cold T=%d: %6.1f us for %.2f MB = %4.0f GB/s\n", q8 ? "Q8_0" : "BF16", T,
                        med * 1e3, by / 1e6, by / med / 1e6);
        }
    }
    return 0;
}
