// T094: the P5000 candidates moe_q6pl_k<NT, FS> (pf_late.cuh) against the production gate/up kernel moe_q6pf_k<true, 8>, on
// made-up experts at the engine's shape (256 rows of 2048 weights per card, 8 experts per token, uneven). Each candidate runs
// between two production runs: production time / candidate time, median of 9, and whether the outputs are bitwise equal.
// build: nvcc -O3 -std=c++17 -arch=sm_61 -Xcompiler -mno-avx -o target/pf_bench bench/kern/pf_bench.cu
// run:   target/pf_bench        (on a P5000 with production off; pass: x1.05 at 1024 rows, no loss at 256)
#include "../../crates/wm-cuda/kernels/prefill.cu"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
extern "C" int wm_act_passes() { return 1; }
extern "C" int wm_act_np_at(const void*, const char*) { return 1; }
extern "C" int wm_act_np(const void*) { return 1; }
extern "C" int wm_act_fixed() { return 0; }
namespace {
#include "pf_late.cuh"
}
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
template <class T> static T* up(const std::vector<T>& h) { T* d; CK(cudaMalloc(&d, h.size() * sizeof(T))); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
int main() {
    constexpr int FF = 256, DIM = 2048, NE = 256;
    std::mt19937 g(1);
    auto weights = [&] {
        std::vector<uint8_t> w((size_t) NE * FF * GB8);
        for (auto& v : w) v = g();
        for (size_t b = 0; b < (size_t) NE * FF; ++b) for (int i = 0; i < 8; ++i) { const uint16_t d = 0x1000 + g() % 0x800; memcpy(&w[b * GB8 + 1664 + 2 * i], &d, 2); }
        return up(w);
    };
    uint8_t *gate = weights(), *upw = weights();
    cudaDeviceProp dp; CK(cudaGetDeviceProperties(&dp, 0)); printf("%s, %d SMs\n", dp.name, dp.multiProcessorCount);
    for (int t : {128, 256, 512, 1024, 2048}) {
        std::vector<int> ids(t * 8), offs(NE + 1, 0), perm(t * 8);
        for (int r = 0; r < t; ++r) for (int s = 0; s < 8;) { const double v = g() % 100000 / 1e5; const int e = (int) (v * v * NE); if (std::find(&ids[r * 8], &ids[r * 8] + s, e) == &ids[r * 8] + s) ids[r * 8 + s++] = e; }
        for (int i : ids) ++offs[i + 1];
        for (int e = 0; e < NE; ++e) offs[e + 1] += offs[e];
        { auto o = offs; for (int p = 0; p < t * 8; ++p) perm[o[ids[p]]++] = p; }
        const size_t n = (size_t) t * DIM, ny = (size_t) t * 8 * FF;
        std::vector<int8_t> p1(n), p2(n); std::vector<float> sd(n / 32);
        for (auto& v : p1) v = (int8_t) (g() % 255 - 127);
        for (auto& v : p2) v = (int8_t) g();
        for (auto& v : sd) v = (g() % 1000 + 1) * 1e-7f;
        int8_t *q1 = up(p1), *q2 = up(p2); float *d2 = up(sd), *y; int *of = up(offs), *pe = up(perm); CK(cudaMalloc(&y, ny * 4));
        struct Tl { int2* t; int* n; int mt; } tl[17] = {};
        for (int nt : {8, 12, 16}) {
            std::vector<int2> v; for (int e = 0; e < NE; ++e) for (int b = offs[e]; b < offs[e + 1]; b += nt) v.push_back(make_int2(e, b));
            tl[nt] = {up(v), up(std::vector<int>{(int) v.size()}), (int) v.size()};
        }
#define L(K, NT) [&] { K<<<dim3(FF / 64, tl[NT].mt), 256>>>(gate, upw, of, pe, tl[NT].t, tl[NT].n, q1, q2, d2, y, FF, DIM); }
        std::function<void()> base = L((moe_q6pf_k<true, 8>), 8);
        struct Cand { const char* name; std::function<void()> f; };
        const std::vector<Cand> cs = {{"16 pairs, step 2", L((moe_q6pl_k<16, 2>), 16)}, {"16, 3", L((moe_q6pl_k<16, 3>), 16)}, {"12, 2", L((moe_q6pl_k<12, 2>), 12)}, {"8, 2", L((moe_q6pl_k<8, 2>), 8)}};
        auto us = [&](const std::function<void()>& f, int k) { CK(cudaDeviceSynchronize()); const auto a = std::chrono::steady_clock::now(); for (int i = 0; i < k; ++i) f(); CK(cudaDeviceSynchronize()); return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / k; };
        auto snap = [&](const std::function<void()>& f) { std::vector<float> h(ny); CK(cudaMemset(y, 0xff, ny * 4)); f(); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h.data(), y, ny * 4, cudaMemcpyDeviceToHost)); return h; };
        const auto ref = snap(base); us(base, 8); const int k = std::max(2, (int) (8000 / us(base, 4)));
        printf("rows %5d  production %8.1f us", t, us(base, k));
        for (auto& c : cs) {
            const auto h = snap(c.f); std::vector<double> r; double b0 = us(base, k);
            for (int i = 0; i < 9; ++i) { const double v = us(c.f, k), b1 = us(base, k); r.push_back((b0 + b1) / 2 / v); b0 = b1; }
            std::sort(r.begin(), r.end()); printf(" | %s x%.3f %s", c.name, r[4], memcmp(h.data(), ref.data(), ny * 4) ? "DIFF" : "=");
        }
        printf("\n"); fflush(stdout);
        for (void* q : {(void*) q1, (void*) q2, (void*) d2, (void*) y, (void*) of, (void*) pe}) CK(cudaFree(q));
        for (int nt : {8, 12, 16}) { CK(cudaFree(tl[nt].t)); CK(cudaFree(tl[nt].n)); }
    }
}
