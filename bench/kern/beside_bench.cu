// AQ14: does the recurrence of a prompt chunk's first half (gdn_rec_keep_k: 64 small blocks bound by latency) leave room for the second half's projection, launched on
// a stream of its own? Times each alone, one behind the other, and both at once. Links the engine's own kernels: see the nvcc line in EXPERIMENTS.md (AQ14)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <cuda_runtime.h>
extern "C" {
int wm_gdn_seq(const float*, const float*, const float*, const float*, int, const float*, float*, const float*, const float*, const float*, float*, float*, int, float, int, int, int, void*);
int wm_mmq_q8p(const uint8_t*, const int8_t*, const float*, float*, int, int, int, void*);
int wm_quantize_x_q8(const float*, int8_t*, float*, int, void*);
}
#define CK(x) do { int r_ = (int) (x); if (r_) { printf("%s: %d\n", #x, r_); exit(1); } } while (0)
int main() {
    const int NK = 8, NV = 16, LD = 6272, K = 2048; std::mt19937 r(3); std::normal_distribution<float> nd;
    auto up = [&](size_t n, float sc) { std::vector<float> v(n); for (auto& f : v) f = nd(r) * sc; float* d; CK(cudaMalloc(&d, n * 4)); CK(cudaMemcpy(d, v.data(), n * 4, cudaMemcpyHostToDevice)); return d; };
    for (int t : {512, 1024, 2048}) {
        float *p = up((size_t) t * LD, 1.f), *cw = up(4 * 4096, .3f), *cs = up(3 * 4096, .3f), *A = up(NK, 1.f), *dt = up(NK, 1.f), *nm = up(128, 1.f), *S = up((size_t) NV * 128 * 128, .01f), *o = up((size_t) t * 2048, 0.f), *x = up((size_t) t * K, 1.f), *y = up((size_t) t * LD, 0.f);
        std::vector<uint8_t> wh((size_t) LD * K / 32 * 34); for (auto& b : wh) b = r() & 63; uint8_t* w; CK(cudaMalloc(&w, wh.size())); CK(cudaMemcpy(w, wh.data(), wh.size(), cudaMemcpyHostToDevice));
        int8_t* xq; float* xd; CK(cudaMalloc(&xq, (size_t) t * K)); CK(cudaMalloc(&xd, (size_t) t * K / 32 * 4 + 64)); std::vector<int8_t> qh((size_t) t * K); for (auto& b : qh) b = (int8_t) (r() % 255 - 127); CK(cudaMemcpy(xq, qh.data(), qh.size(), cudaMemcpyHostToDevice));
        std::vector<float> dh((size_t) t * K / 32, .01f); CK(cudaMemcpy(xd, dh.data(), dh.size() * 4, cudaMemcpyHostToDevice));
        cudaStream_t s0, s1; CK(cudaStreamCreate(&s0)); CK(cudaStreamCreate(&s1));
        auto rec = [&](cudaStream_t s) { CK(wm_gdn_seq(p, p + 4096, p + 6144, p + 6160, LD, cw, cs, A, dt, nm, S, o, 2048, 1e-6f, NK, NV, t, s)); };
        auto dense = [&](cudaStream_t s) { CK(wm_mmq_q8p(w, xq, xd, y, LD, K, t, s)); };
        auto time = [&](auto body) { cudaEvent_t a, b, c; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); CK(cudaEventCreate(&c)); std::vector<float> v;
            for (int i = 0; i < 25; ++i) { CK(cudaDeviceSynchronize()); CK(cudaEventRecord(a, s0)); CK(cudaStreamWaitEvent(s1, a, 0)); body(); CK(cudaEventRecord(b, s0)); CK(cudaEventRecord(c, s1)); CK(cudaEventSynchronize(b)); CK(cudaEventSynchronize(c)); float m, n; CK(cudaEventElapsedTime(&m, a, b)); CK(cudaEventElapsedTime(&n, a, c)); if (i > 4) v.push_back(std::max(m, n) * 1e3f); }
            std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        const float a = time([&] { rec(s0); }), b = time([&] { dense(s0); }), c = time([&] { rec(s0), dense(s0); }), d = time([&] { rec(s0), dense(s1); }), e = time([&] { dense(s1), rec(s0); });
        printf("%4d rows: recurrence %6.0f us, projection %6.0f, one behind the other %6.0f, at once %6.0f (projection launched first %6.0f): saves %4.0f us, %3.0f %% of the projection\n", t, a, b, c, d, e, c - std::min(d, e), 100 * (c - std::min(d, e)) / b);
    }
}
