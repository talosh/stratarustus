// T124: the expert block of a verify window (router, routing, experts, shared expert beside them, gated sum) as the engine launched it before, against the
// chain of T124: router, shared gate/up and routing in one launch, the shared down on the SMs the experts' gate/up leaves free. L layers with their own weights, cold in L2 as in decode; the engine's own C entry points; every output bitwise.
//   build: bench/kern/chain_bench.sh      run: target/chain_bench [layers] [repeats]
#include <cuda_fp16.h>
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
int wm_f32_matvec_t(const float* w, const float* x, float* y, int rows, int k, int t, void* s);
int wm_f32_matvec(const float* w, const float* x, float* y, int rows, int k, void* s);
int wm_moe_route_rows(const float* logits, int rr, int n_exp, int k, int* ids, float* w, int t, void* s);
int wm_q8_planes_matvec_x(const uint8_t* w, const uint8_t* gate, const float* x, float* y, int rows, int k, int t, void* s);
int wm_moe_gate_up_q6k_pt(const void* gate, const void* up, const int* ids, const float* x, float* a, int ff, int dim, int k, int t, void* s);
int wm_moe_down_add_q6k_pt(const void* down, const int* ids, const float* w, const float* a, float* y, int ff, int dim, int k, int t, const float* o, const float* lg, int rr, int ne, float* put, void* s);
int wm_moe_head_win(const float* wr, const void* wg, const void* wu, const float* x, float* lg, float* sa, int* ids, float* w, int* cnt, int dim, int t, void* s);
int wm_moe_gate_up_sh_q6k_pt(const void* gate, const void* up, const int* ids, const float* x, float* a, int ff, int dim, int t, const void* sd, const float* sa, float* o, void* s);
}
constexpr int D = 2048, FF = 256, NE = 256, RR = 257, RT = 8;
std::mt19937 rng(11);
template <class T> T* dev(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> T* up(const std::vector<T>& v) { T* p = dev<T>(v.size()); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
std::vector<float> nrm(size_t n, float sd) { std::vector<float> v(n); std::normal_distribution<float> g(0.f, sd); for (auto& x : v) x = g(rng); return v; }
uint16_t fp16(float f) { const __half h = __float2half_rn(f); uint16_t u; memcpy(&u, &h, 2); return u; }
uint8_t* q6(size_t groups) {   // groups of 8 blocks: bodies, then their d
    std::vector<uint8_t> v(groups * 1680); for (size_t i = 0; i < v.size(); i += 4) { const uint32_t r = rng(); memcpy(&v[i], &r, 4); }
    for (size_t g = 0; g < groups; ++g) for (int i = 0; i < 8; ++i) { const uint16_t h = fp16(2e-5f * (1 + (rng() & 7))); memcpy(&v[g * 1680 + 1664 + 2 * i], &h, 2); }
    return up(v);
}
uint8_t* q8(int rows, int k) {
    std::vector<uint8_t> v((size_t) rows * (k / 32) * 34); for (size_t i = 0; i < (size_t) rows * k; ++i) v[i] = (uint8_t) (int8_t) (rng() % 255 - 127);
    for (int i = 0; i < rows * (k / 32); ++i) { const uint16_t h = fp16(2e-4f * (1 + (rng() & 3))); memcpy(&v[(size_t) rows * k + 2 * i], &h, 2); }
    return up(v);
}
struct Out { float *lg, *sa, *o, *w, *act, *y, *put; int* ids; };
struct Lay { uint8_t *g, *u, *d, *sg, *su, *sd; float* wr; };
size_t diff(const void* a, const void* b, size_t bytes) { std::vector<uint32_t> u(bytes / 4), v(bytes / 4); CK(cudaMemcpy(u.data(), a, bytes, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(v.data(), b, bytes, cudaMemcpyDeviceToHost)); size_t n = 0; for (size_t i = 0; i < u.size(); ++i) n += u[i] != v[i]; return n; }
int main(int argc, char** argv) {
    const int L = argc > 1 ? atoi(argv[1]) : 12, reps = argc > 2 ? atoi(argv[2]) : 40; cudaStream_t s, s2; CK(cudaStreamCreate(&s)); CK(cudaStreamCreate(&s2));
    std::vector<Lay> y(L); for (auto& l : y) l = Lay{q6(NE * FF), q6(NE * FF), q6(NE * D / 8), q8(256, D), q8(256, D), q8(D, 256), up(nrm((size_t) RR * D, 0.02f))};
    auto out = [&] { return Out{dev<float>(RT * RR), dev<float>(RT * 256), dev<float>(RT * D), dev<float>(RT * 8), dev<float>(RT * 8 * FF), dev<float>(RT * D), dev<float>(RT * D), dev<int>(RT * 8)}; };
    Out a = out(), b = out(); int* cnt = dev<int>(1); std::vector<float> h = nrm(RT * D, 1.f); for (int t = 1; t < RT; ++t) for (int i = 0; i < D; ++i) h[t * D + i] = 0.55f * h[i] + 0.83f * h[t * D + i]; float* x = up(h);   // rows alike: they share experts
    cudaEvent_t f0, f1; CK(cudaEventCreate(&f0)); CK(cudaEventCreate(&f1));
    auto before = [&](int l, int t, bool fork) {
        Lay& w = y[l]; cudaStream_t q = fork ? s2 : s; if (fork) { CK(cudaEventRecord(f0, s)); CK(cudaStreamWaitEvent(q, f0, 0)); }
        OK(wm_q8_planes_matvec_x(w.su, w.sg, x, a.sa, 256, D, t, q)); OK(wm_q8_planes_matvec_x(w.sd, nullptr, a.sa, a.o, D, 256, t, q)); if (fork) CK(cudaEventRecord(f1, q));
        OK(t > 1 ? wm_f32_matvec_t(w.wr, x, a.lg, RR, D, t, s) : wm_f32_matvec(w.wr, x, a.lg, RR, D, s)); OK(wm_moe_route_rows(a.lg, RR, NE, 8, a.ids, a.w, t, s));
        OK(wm_moe_gate_up_q6k_pt(w.g, w.u, a.ids, x, a.act, FF, D, 8, t, s)); if (fork) CK(cudaStreamWaitEvent(s, f1, 0));
        OK(wm_moe_down_add_q6k_pt(w.d, a.ids, a.w, a.act, a.y, FF, D, 8, t, a.o, a.lg, RR, NE, a.put, s));
    };
    int apart = 0;
    auto head = [&](int l, int t) { Lay& w = y[l]; OK(wm_moe_head_win(w.wr, w.sg, w.su, x, b.lg, b.sa, b.ids, b.w, cnt, D, t, s)); };
    auto gu = [&](int l, int t) {
        Lay& w = y[l]; const int r = wm_moe_gate_up_sh_q6k_pt(w.g, w.u, b.ids, x, b.act, FF, D, t, w.sd, b.sa, b.o, s); apart = r == 100; if (r != 100) { OK(r); return; }
        OK(wm_q8_planes_matvec_x(w.sd, nullptr, b.sa, b.o, D, 256, t, s)); OK(wm_moe_gate_up_q6k_pt(w.g, w.u, b.ids, x, b.act, FF, D, 8, t, s));
    };
    auto dn = [&](int l, int t) { OK(wm_moe_down_add_q6k_pt(y[l].d, b.ids, b.w, b.act, b.y, FF, D, 8, t, b.o, b.lg, RR, NE, b.put, s)); };
    auto after = [&](int l, int t) { head(l, t); gu(l, t); dn(l, t); };
    size_t bad = 0, cmp = 0;
    for (int t = 1; t <= RT; ++t) for (int l = 0; l < L; ++l) {
        before(l, t, false); after(l, t); CK(cudaStreamSynchronize(s)); size_t n[9] = {diff(a.o, b.o, t * D * 4), diff(a.lg, b.lg, t * RR * 4), diff(a.sa, b.sa, t * 1024), diff(a.ids, b.ids, t * 32), diff(a.w, b.w, t * 32), diff(a.act, b.act, t * 8 * FF * 4), diff(a.y, b.y, t * D * 4), diff(a.put, b.put, t * D * 4), diff(a.y, b.put, t * D * 4)};
        for (size_t k : n) bad += k; cmp += 9; if (l == 0 && (n[0] | n[1] | n[2] | n[3] | n[4] | n[5] | n[6] | n[7])) printf("T %d: differ: shared down %zu, logits %zu, shared %zu, ids %zu, weights %zu, gate/up %zu, y %zu, put %zu\n", t, n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7]);
    }
    printf("%zu comparisons, %zu values differ\n", cmp, bad);
    auto graph = [&](auto&& f) {
        cudaGraph_t g; cudaGraphExec_t e; CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal)); for (int l = 0; l < L; ++l) f(l); CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&e, g, 0)); std::vector<float> v; cudaEvent_t p, q; CK(cudaEventCreate(&p)); CK(cudaEventCreate(&q));
        for (int i = 0; i < reps + 3; ++i) { CK(cudaEventRecord(p, s)); CK(cudaGraphLaunch(e, s)); CK(cudaEventRecord(q, s)); CK(cudaEventSynchronize(q)); float ms; CK(cudaEventElapsedTime(&ms, p, q)); if (i > 2) v.push_back(ms * 1e3f / L); }
        CK(cudaGraphExecDestroy(e)); CK(cudaGraphDestroy(g)); std::sort(v.begin(), v.end()); return (double) v[v.size() / 2];
    };
    for (int t = 1; t <= RT; ++t) {
        double nd = 0; for (int l = 0; l < L; ++l) { head(l, t); CK(cudaStreamSynchronize(s)); int id[64]; CK(cudaMemcpy(id, b.ids, t * 32, cudaMemcpyDeviceToHost)); nd += std::set<int>(id, id + t * 8).size() / (double) L; }
        const double o0 = graph([&](int l) { before(l, t, true); }), n0 = graph([&](int l) { after(l, t); }), n1 = graph([&](int l) { after(l, t); }), o1 = graph([&](int l) { before(l, t, true); });
        printf("T %d, %4.1f experts: before %6.2f / %6.2f us per layer, chain %6.2f / %6.2f: %+.2f us (head %.2f, gate/up %s %.2f, down %.2f)\n", t, nd, o0, o1, n0, n1, (n0 + n1 - o0 - o1) / 2, graph([&](int l) { head(l, t); }), apart ? "after the shared down" : "with the shared down", graph([&](int l) { gu(l, t); }), graph([&](int l) { dn(l, t); }));
    }
    return bad != 0;
}
