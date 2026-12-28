// AQ5: the expert block of a decode window, Q8_0 against Q6_K: the engine's kernels on 12 layers (cold in L2) of a graph; rows that choose experts of their own, or all the same ones (SAME=1).
//   nvcc -O3 -std=c++17 -arch=sm_75 -o target/q8_bench bench/kern/q8_expert_bench.cu crates/wm-cuda/kernels/moe_q8.cu crates/wm-cuda/kernels/moe_q6k.cu
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { auto r_ = (x); if (r_ != cudaSuccess) { printf("%d %s: %s\n", __LINE__, #x, cudaGetErrorString((cudaError_t) r_)); exit(1); } } while (0)
#define OK(x) do { int r_ = (x); if (r_ != 0) { printf("%d %s: %d\n", __LINE__, #x, r_); exit(1); } } while (0)
extern "C" {
int wm_moe_gate_up_q6k_pt(const void*, const void*, const int*, const float*, float*, int, int, int, int, void*);
int wm_moe_down_q6k_pt(const void*, const int*, const float*, const float*, float*, int, int, int, int, void*);
int wm_moe_gate_up_q8(const void*, size_t, const int*, const float*, float*, int, int, int, int, void*);
int wm_moe_down_q8(const void*, size_t, const int*, const float*, const float*, float*, int, int, int, int, void*);
void wm_moe_reg(int on);
}
constexpr int D = 2048, FF = 256, L = 12, NE = 256, K = 8, RT = 8;
std::mt19937 rng(5);
template <class T> T* up(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
float* fl(size_t n, float sd) { std::vector<float> v(n); std::normal_distribution<float> g(0, sd); for (auto& x : v) x = g(rng); return up(v); }
uint8_t* raw(size_t bytes) { std::vector<uint64_t> v(bytes / 8 + 1); uint64_t r = rng(); for (auto& x : v) { r = r * 6364136223846793005ull + 1442695040888963407ull; x = (r ^ (r >> 31)) & 0x3f3f3f3f3f3f3f3full; } return (uint8_t*) up(v); }
template <class F> double us(F f, cudaStream_t s) {
    cudaGraph_t g; cudaGraphExec_t e; CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal)); for (int l = 0; l < L; ++l) f(l); CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&e, g, 0));
    std::vector<float> v; cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int i = 0; i < 43; ++i) { CK(cudaEventRecord(a, s)); CK(cudaGraphLaunch(e, s)); CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b)); float m; CK(cudaEventElapsedTime(&m, a, b)); if (i > 2) v.push_back(m * 1e3 / L); }
    CK(cudaGraphExecDestroy(e)); CK(cudaGraphDestroy(g)); std::sort(v.begin(), v.end()); return v[v.size() / 2];
}
int main() {
    cudaStream_t s; CK(cudaStreamCreate(&s)); const size_t blob = 3 * (size_t) FF * D / 32 * 34, q6 = (size_t) FF * D / 256 * 210;
    uint8_t *g6[L], *u6[L], *d6[L], *e8[L]; for (int l = 0; l < L; ++l) { g6[l] = raw(q6 * NE); u6[l] = raw(q6 * NE); d6[l] = raw(q6 * NE); e8[l] = raw(blob * NE); }
    float *x = fl(RT * D, 1), *a = fl(RT * K * FF, 0.3f), *w = fl(RT * K, 0.1f), *y = fl(RT * D, 1); int* ids[L];
    printf("us per layer: gate/up, down\nrows   Q6_K           Q8_0           Q8_0 plain\n");
    for (int t = 1; t <= RT; ++t) {
        for (int l = 0; l < L; ++l) { static const bool same = getenv("SAME") != nullptr; std::vector<int> id, all(NE); for (int i = 0; i < NE; ++i) all[i] = i; for (int r = 0; r < t; ++r) { if (!same || r == 0) std::shuffle(all.begin(), all.end(), rng); else std::shuffle(all.begin(), all.begin() + K, rng); id.insert(id.end(), all.begin(), all.begin() + K); } ids[l] = up(id); }
        wm_moe_reg(1);
        const double p = us([&](int l) { OK(wm_moe_gate_up_q6k_pt(g6[l], u6[l], ids[l], x, a, FF, D, K, t, s)); }, s), q = us([&](int l) { OK(wm_moe_down_q6k_pt(d6[l], ids[l], w, a, y, FF, D, K, t, s)); }, s);
        auto gu = [&](int l) { OK(wm_moe_gate_up_q8(e8[l], blob, ids[l], x, a, FF, D, K, t, s)); }; auto dn = [&](int l) { OK(wm_moe_down_q8(e8[l], blob, ids[l], w, a, y, FF, D, K, t, s)); };
        const double b = us(gu, s), c = us(dn, s); wm_moe_reg(0); const double e = us(gu, s), f = us(dn, s);
        printf("%d   %6.1f %6.1f  %6.1f %6.1f  %6.1f %6.1f\n", t, p, q, b, c, e, f); for (int* i : ids) CK(cudaFree(i));
    }
}
