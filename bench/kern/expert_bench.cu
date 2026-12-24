// The routed experts of a decode window: how much of the weights that rows share is read once? The engine's own kernels with the expert choices of real
// windows (WM_ROUTE_DUMP), with rows that share all their experts and with rows that share none; weights per layer (cold in L2).
//   build: bench/kern/expert_bench.sh      run: target/expert_bench <routes.bin> [repeats]
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>
#define CK(x) do { auto r_ = (x); if (r_ != cudaSuccess) { printf("%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString((cudaError_t) r_)); exit(1); } } while (0)
#define OK(x) do { int r_ = (x); if (r_ != 0) { printf("%s:%d %s: %d\n", __FILE__, __LINE__, #x, r_); exit(1); } } while (0)
extern "C" {
int wm_moe_gate_up_q6k_pt(const void* gate, const void* up, const int* ids, const float* x, float* a, int ff, int dim, int k, int t, void* s);
int wm_moe_down_q6k_pt(const void* down, const int* ids, const float* w, const float* a, float* y, int ff, int dim, int k, int t, void* s);
void wm_moe_reg(int on);
int wm_moe_down_add_q6k_pt(const void* down, const int* ids, const float* w, const float* a, float* y, int ff, int dim, int k, int t, const float* o, const float* lg, int rr, int ne, float* put, void* s);
}
constexpr int D = 2048, FF = 256, L = 12, NE = 256, RR = NE + 1, K = 8, RT = 8;
std::mt19937 rng(5);
template <class T> T* up(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
float* fl(size_t n, float mean, float sd) { std::vector<float> v(n); std::normal_distribution<float> g(mean, sd); for (auto& x : v) x = g(rng); return up(v); }
uint8_t* q6(size_t blocks) {   // groups of 8 blocks: bodies of 208 bytes, then the 8 scales
    std::vector<uint8_t> v(blocks / 8 * 1680); uint64_t r = rng(); for (size_t i = 0; i + 8 <= v.size(); i += 8) { r = r * 6364136223846793005ull + 1442695040888963407ull; const uint64_t z = r ^ (r >> 29); memcpy(&v[i], &z, 8); }
    for (size_t g = 0; g < blocks / 8; ++g) for (int j = 0; j < 8; ++j) { const uint16_t d = 0x1000 + rng() % 0x0400; memcpy(&v[g * 1680 + 1664 + 2 * j], &d, 2); } return up(v); }
size_t diff(const void* a, const void* b, size_t bytes) { std::vector<uint32_t> u(bytes / 4), v(bytes / 4); CK(cudaMemcpy(u.data(), a, bytes, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(v.data(), b, bytes, cudaMemcpyDeviceToHost));
    size_t n = 0; for (size_t i = 0; i < u.size(); ++i) n += u[i] != v[i]; return n; }
template <class F> double us(F f, int reps, cudaStream_t s) {
    cudaGraph_t g; cudaGraphExec_t e; CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal)); for (int l = 0; l < L; ++l) f(l); CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&e, g, 0));
    std::vector<float> v; cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int i = 0; i < reps + 3; ++i) { CK(cudaEventRecord(a, s)); CK(cudaGraphLaunch(e, s)); CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b)); float m; CK(cudaEventElapsedTime(&m, a, b)); if (i > 2) v.push_back(m * 1e3f / L); }
    CK(cudaGraphExecDestroy(e)); CK(cudaGraphDestroy(g)); std::sort(v.begin(), v.end()); return v[v.size() / 2];
}
// the windows of a route dump: runs of records of one layer and card at consecutive positions -> [t] -> list of t x 8 ids
std::vector<std::vector<std::vector<int>>> routes(const char* path) {
    struct R { uint32_t pos; uint16_t layer, card; int32_t id[8]; float w[8]; uint32_t n; float a, b; }; static_assert(sizeof(R) == 84, "record");
    std::vector<std::vector<std::vector<int>>> out(RT + 1); FILE* f = fopen(path, "rb"); if (!f) { printf("no %s\n", path); exit(1); } std::vector<R> v; R r; while (fread(&r, sizeof r, 1, f) == 1) v.push_back(r); fclose(f);
    for (size_t i = 0, j; i < v.size(); i = j) { j = i + 1; while (j < v.size() && v[j].layer == v[i].layer && v[j].card == v[i].card && v[j].pos == v[j - 1].pos + 1) ++j;
        if (j - i <= RT && v[i].card == 0) { std::vector<int> id; for (size_t q = i; q < j; ++q) id.insert(id.end(), v[q].id, v[q].id + 8); out[j - i].push_back(id); } }
    return out;
}
int main(int argc, char** argv) {
    auto rt = routes(argv[1]); const int reps = argc > 2 ? atoi(argv[2]) : 40; cudaStream_t s; CK(cudaStreamCreate(&s));
    struct Lay { uint8_t *g, *u, *d; } y[L]; for (auto& q : y) q = Lay{q6((size_t) NE * FF * 8), q6((size_t) NE * FF * 8), q6((size_t) NE * D)};
    float *x = fl(RT * D, 0.f, 1.f), *a = fl(RT * K * FF, 0.f, 0.3f), *w = fl(RT * K, 0.12f, 0.02f), *o = fl(RT * D, 0.f, 1.f), *lg = fl(RT * RR, 0.f, 2.f), *yo = fl(RT * D, 0.f, 1.f), *p = fl(RT * D, 0.f, 1.f);
    int* ids[L]; for (auto& q : ids) CK(cudaMalloc(&q, RT * K * 4));
    float *a1 = fl(RT * K * FF, 0.f, 0.3f), *y1 = fl(RT * D, 0.f, 1.f), *p1 = fl(RT * D, 0.f, 1.f); size_t bad = 0, cmp = 0;
    for (int t = 1; t <= RT; ++t) {
        for (int mode = 0; mode < 3; ++mode) {   // real windows; the same experts in every row, other slots; no expert twice
            double nd = 0;
            for (int l = 0; l < L; ++l) {
                std::vector<int> id(t * K); auto& W = rt[t];
                if (mode == 0 && !W.empty()) id = W[rng() % W.size()];
                else { std::vector<int> all(NE); for (int i = 0; i < NE; ++i) all[i] = i; std::shuffle(all.begin(), all.end(), rng); for (int r = 0; r < t; ++r) { std::vector<int> q(all.begin() + (mode == 1 ? 0 : r * K), all.begin() + (mode == 1 ? K : r * K + K)); std::shuffle(q.begin(), q.end(), rng); std::copy(q.begin(), q.end(), id.begin() + r * K); } }
                nd += std::set<int>(id.begin(), id.end()).size(); CK(cudaMemcpy(ids[l], id.data(), id.size() * 4, cudaMemcpyHostToDevice));
            }
            nd /= L;
            for (int l = 0; l < L; ++l) {   // bitwise against the kernels before
                float* A[2] = {a, a1}; float* Y[2] = {yo, y1}; float* P[2] = {p, p1};
                for (int v = 0; v < 2; ++v) { wm_moe_reg(v); OK(wm_moe_gate_up_q6k_pt(y[l].g, y[l].u, ids[l], x, A[v], FF, D, K, t, s)); OK(wm_moe_down_add_q6k_pt(y[l].d, ids[l], w, a, Y[v], FF, D, K, t, o, lg, RR, NE, P[v], s)); }
                CK(cudaStreamSynchronize(s)); bad += diff(a, a1, t * K * FF * 4) + diff(yo, y1, t * D * 4) + diff(p, p1, t * D * 4);
                for (int v = 0; v < 2; ++v) { wm_moe_reg(v); OK(wm_moe_down_q6k_pt(y[l].d, ids[l], w, a, Y[v], FF, D, K, t, s)); } CK(cudaStreamSynchronize(s)); bad += diff(yo, y1, t * D * 4); cmp += 4;
            }
            auto gu = [&](int l) { OK(wm_moe_gate_up_q6k_pt(y[l].g, y[l].u, ids[l], x, a, FF, D, K, t, s)); };
            auto dn = [&](int l) { OK(wm_moe_down_add_q6k_pt(y[l].d, ids[l], w, a, yo, FF, D, K, t, o, lg, RR, NE, p, s)); };
            double u[2] = {}, d[2] = {}; for (int v : {0, 1, 1, 0}) { wm_moe_reg(v); u[v] += us(gu, reps, s) / 2; d[v] += us(dn, reps, s) / 2; }
            printf("T %d %-12s %4.1f experts: gate/up %5.1f -> %5.1f us, down %5.1f -> %5.1f us, both %+5.1f us (new: %3.0f and %3.0f GB/s of distinct weights)\n", t, mode == 0 ? "real" : mode == 1 ? "all shared" : "none shared",
                   nd, u[0], u[1], d[0], d[1], u[1] + d[1] - u[0] - d[0], nd * 2 * FF * 8 * 210 / u[1] / 1e3, nd * D * 210 / d[1] / 1e3);
        }
    }
    printf("%zu comparisons, %zu values differ\n", cmp, bad); return bad != 0;
}
