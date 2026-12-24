// T113: the gated add behind the experts' down kernel merged into it, against the two launches the engine made before. The engine's own C entry points,
// weights per layer (cold in L2, as in decode); every output compared bitwise, then each chain timed as one captured graph.
//   build: bench/kern/half_bench.sh      run: target/half_bench [repeats]
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { auto r_ = (x); if (r_ != cudaSuccess) { printf("%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString((cudaError_t) r_)); exit(1); } } while (0)
#define OK(x) do { int r_ = (x); if (r_ != 0) { printf("%s:%d %s: %d\n", __FILE__, __LINE__, #x, r_); exit(1); } } while (0)
extern "C" {
int wm_moe_down_q6k_pt(const void* down, const int* ids, const float* w, const float* a, float* y, int ff, int dim, int k, int t, void* s);
int wm_gated_add_rows(float* y, const float* x, const float* lg, int rr, int ne, int t, float* put, void* s);
int wm_moe_down_add_q6k_pt(const void* down, const int* ids, const float* w, const float* a, float* y, int ff, int dim, int k, int t, const float* o, const float* lg, int rr, int ne, float* put, void* s);
}
constexpr int D = 2048, H = 4 * D, R = 256, HC = 4, L = 24, NE = 256, RR = NE + 1, K = 8, RT = 4;
std::mt19937 rng(5);
template <class T> T* up(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
float* fl(size_t n, float mean, float sd) { std::vector<float> v(n); std::normal_distribution<float> g(mean, sd); for (auto& x : v) x = g(rng); return up(v); }
uint16_t scale() { return 0x1800 + rng() % 0x0800; }
uint8_t* q8(size_t n, bool planes) { std::vector<uint8_t> v(n / 32 * 34); for (size_t i = 0; i + 4 <= v.size(); i += 4) { uint32_t r = rng(); memcpy(&v[i], &r, 4); }
    for (size_t i = 0; i < n / 32; ++i) { const uint16_t d = scale(); memcpy(planes ? &v[n + i * 2] : &v[i * 34], &d, 2); } return up(v); }
uint8_t* q6(size_t blocks) {   // groups of 8 blocks: bodies of 208 bytes, then the 8 scales
    std::vector<uint8_t> v(blocks / 8 * 1680); for (size_t i = 0; i + 4 <= v.size(); i += 4) { uint32_t r = rng(); memcpy(&v[i], &r, 4); }
    for (size_t g = 0; g < blocks / 8; ++g) for (int j = 0; j < 8; ++j) { const uint16_t d = 0x1000 + rng() % 0x0400; memcpy(&v[g * 1680 + 1664 + 2 * j], &d, 2); } return up(v); }
size_t diff(const void* a, const void* b, size_t bytes) { std::vector<uint32_t> u(bytes / 4), v(bytes / 4); CK(cudaMemcpy(u.data(), a, bytes, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(v.data(), b, bytes, cudaMemcpyDeviceToHost));
    size_t n = 0; for (size_t i = 0; i < u.size(); ++i) n += u[i] != v[i]; return n; }
template <class F> double us(F f, int reps, cudaStream_t s) {
    cudaGraph_t g; cudaGraphExec_t e; CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal)); for (int l = 0; l < L; ++l) f(l); CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&e, g, 0));
    std::vector<float> v; cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int i = 0; i < reps + 3; ++i) { CK(cudaEventRecord(a, s)); CK(cudaGraphLaunch(e, s)); CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b)); float m; CK(cudaEventElapsedTime(&m, a, b)); if (i > 2) v.push_back(m * 1e3f / L); }
    CK(cudaGraphExecDestroy(e)); CK(cudaGraphDestroy(g)); std::sort(v.begin(), v.end()); return v[v.size() / 2];
}
int main(int argc, char** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 60; cudaStream_t s; CK(cudaStreamCreate(&s)); size_t bad = 0, cmp = 0;
    struct Lay { uint8_t *dn, *wd, *wi, *wu; int* ids; float *w, *nw; } y[L];
    for (int l = 0; l < L; ++l) {
        std::vector<int> id(RT * K); for (int t = 0; t < RT; ++t) for (int j = 0; j < K; ++j) id[t * K + j] = (int) (rng() % 32) * 8 + j;
        y[l] = Lay{q6((size_t) NE * D), q8((size_t) R * H, true), q8((size_t) HC * H, false), q8((size_t) R * H, true), up(id), fl(RT * K, 0.12f, 0.02f), fl(H, 0.7f, 0.1f)};
    }
    float *a = fl(RT * K * 256, 0.f, 0.3f), *o = fl(RT * D, 0.f, 1.f), *r = fl(RT * D, 0.f, 1.f), *lg = fl(RT * RR, 0.f, 2.f), *y0 = fl(RT * D, 0.f, 1.f), *y1 = fl(RT * D, 0.f, 1.f), *p0 = fl(RT * D, 0.f, 1.f), *p1 = fl(RT * D, 0.f, 1.f);
    for (int t = 1; t <= RT; ++t) for (int l = 0; l < L; ++l) {
        OK(wm_moe_down_q6k_pt(y[l].dn, y[l].ids, y[l].w, a, y0, 256, D, K, t, s)); OK(wm_gated_add_rows(y0, o, lg, RR, NE, t, p0, s));
        OK(wm_moe_down_add_q6k_pt(y[l].dn, y[l].ids, y[l].w, a, y1, 256, D, K, t, o, lg, RR, NE, p1, s)); CK(cudaStreamSynchronize(s));
        bad += diff(y0, y1, t * D * 4) + diff(p0, p1, t * D * 4) + diff(y1, p1, t * D * 4); cmp += 3;
    }
    printf("T113: %zu comparisons, %zu values differ\n", cmp, bad);
    for (int t = 1; t <= RT; ++t) {
        auto f = [&](int l) { OK(wm_moe_down_q6k_pt(y[l].dn, y[l].ids, y[l].w, a, y0, 256, D, K, t, s)); OK(wm_gated_add_rows(y0, o, lg, RR, NE, t, p0, s)); };
        auto g = [&](int l) { OK(wm_moe_down_add_q6k_pt(y[l].dn, y[l].ids, y[l].w, a, y1, 256, D, K, t, o, lg, RR, NE, p1, s)); };
        auto d = [&](int l) { OK(wm_moe_down_q6k_pt(y[l].dn, y[l].ids, y[l].w, a, y0, 256, D, K, t, s)); };
        const double x0 = us(f, reps, s), x1 = us(g, reps, s), x2 = us(d, reps, s), x3 = us(g, reps, s), x4 = us(f, reps, s);
        printf("T %d: down %.2f us, with the gated add %.2f / %.2f, merged %.2f / %.2f: %+.2f us per layer\n", t, x2, x0, x4, x1, x3, (x1 + x3 - x0 - x4) / 2);
    }
    return bad != 0;
}
