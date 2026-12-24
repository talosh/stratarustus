// T111 / T112: the recurrent mixer of a verify window with its small steps merged into the big ones, against the launches the engine made
// before. Calls the engine's own C entry points. 30 layers with their own weights and states (cold in L2, as in decode); random window sizes and
// kept rows; outputs, exchange slots and settled states compared bitwise after every window; then each chain timed as one captured graph.
//   build: bench/kern/fuse_bench.sh      run: target/fuse_bench [windows] [repeats]
#include <cuda_runtime.h>
#include <cuda_fp16.h>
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
int wm_quantize_x_q8(const float* x, int8_t* xq, float* xd, int k, void* s);
int wm_q8_planes_matvec_x(const uint8_t* w, const uint8_t* gate, const float* x, float* y, int rows, int k, int t, void* s);
int wm_q8_planes_matvec_t(const uint8_t* w, const int8_t* xq, const float* xd, float* y, int rows, int k, int t, void* s);
int wm_q8_planes_rows_put(const uint8_t* w, const float* x, const int8_t* xq, const float* xd, float* y, float* put, int rows, int k, int t, void* s);
int wm_q8_planes_rows_conv(const uint8_t* w, const float* x, const int8_t* xq, const float* xd, float* y, int rows, int k, int t, const float* conv_w, const float* conv, float* log, size_t bank,
                           const int* ctl, int C, void* s);
int wm_copy_f32(float* d, const float* s, int n, void* st);
int wm_gdn_window(const float* p, int ld, int zo, int bo, int ao, const float* conv_w, float* conv, float* c, const float* A, const float* dt_bias, const float* norm, float* S, float* o, int ldo, float eps, int nk,
                  int nv, int t, float* hist, float* lk, float* ld_, float* ldc, float* S0, void* s);
int wm_gdn_replay(float* S, float* conv, int nk, int nv, int keep, float* hist, float* lk, float* ld_, float* ldc, float* S0, void* s);
size_t wm_gdn_log_values(int nk, int nv);
size_t wm_gdn_bank_values(int nk, int nv);
int wm_gdn_window2(const float* p, int ld, int zo, int bo, int ao, const float* A, const float* dt_bias, const float* norm, float* S, int8_t* xq, float* xd, float eps, int nk, int nv, int t, float* log, const int* ctl, void* s);
int wm_gdn_settle(float* S, float* conv, int nk, int nv, const float* log, int bank, int rows, void* s);
}
constexpr int NK = 8, NV = 16, C = 128 * (2 * NK + NV), D = 2048, L = 30, PR = C + D + 2 * NV, RT = 8;
std::mt19937 rng(7);
template <class T> T* dev(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
float* devr(size_t n, float mean, float sd) { std::vector<float> v(n); std::normal_distribution<float> g(mean, sd); for (auto& x : v) x = g(rng); float* p = dev<float>(n); CK(cudaMemcpy(p, v.data(), n * 4, cudaMemcpyHostToDevice)); return p; }
uint8_t* planes(int rows, int k, float scale) {   // int8 weights, then half scales
    std::vector<uint8_t> v((size_t) rows * k + (size_t) rows * (k / 32) * 2); for (size_t i = 0; i < (size_t) rows * k; i += 4) { uint32_t r = rng(); memcpy(&v[i], &r, 4); }
    auto* h = (uint16_t*) (v.data() + (size_t) rows * k); for (size_t i = 0; i < (size_t) rows * (k / 32); ++i) { const __half f = __float2half_rn(scale * (0.5f + (rng() & 1023) / 1024.f)); memcpy(h + i, &f, 2); }
    uint8_t* p = dev<uint8_t>(v.size()); CK(cudaMemcpy(p, v.data(), v.size(), cudaMemcpyHostToDevice)); return p;
}
struct Old { float *conv, *S, *hist, *k, *d, *dc, *S0, *c; };
struct New { float *conv, *S, *log; };
struct Lay { uint8_t *in, *out; float *cw, *A, *dt, *norm; Old o; New n; };
Lay lay[L]; float *x, *big, *core, *oo, *os, *no, *ns, *xd, *nd; int8_t *xq, *nq; int* ctl; size_t BANK;
void old_chain(int l, int t, cudaStream_t s) {
    Lay& y = lay[l]; int r = wm_q8_planes_matvec_x(y.in, nullptr, x, big, PR, D, t, s); if (r == 100) { OK(wm_quantize_x_q8(x, xq, xd, t * D, s)); r = wm_q8_planes_matvec_t(y.in, xq, xd, big, PR, D, t, s); } OK(r);
    const bool g = t > 1; Old& o = y.o;
    OK(wm_gdn_window(big, PR, C, C + D, C + D + NV, y.cw, o.conv, o.c, y.A, y.dt, y.norm, o.S, core, D, 1e-6f, NK, NV, t, g ? o.hist : nullptr, g ? o.k : nullptr, g ? o.d : nullptr, g ? o.dc : nullptr, g ? o.S0 : nullptr, s));
    r = wm_q8_planes_matvec_x(y.out, nullptr, core, oo, D, D, t, s); if (r == 100) { OK(wm_quantize_x_q8(core, xq, xd, t * D, s)); r = wm_q8_planes_matvec_t(y.out, xq, xd, oo, D, D, t, s); } OK(r);
    OK(wm_copy_f32(os, oo, t * D, s));
}
void new_chain(int l, int t, cudaStream_t s) {
    Lay& y = lay[l]; New& n = y.n; const bool q = t > 2; if (q) OK(wm_quantize_x_q8(x, nq, nd, t * D, s));
    OK(wm_q8_planes_rows_conv(y.in, q ? nullptr : x, nq, nd, big, PR, D, t, y.cw, n.conv, n.log, BANK, ctl, C, s));
    OK(wm_gdn_window2(big, PR, C, C + D, C + D + NV, y.A, y.dt, y.norm, n.S, nq, nd, 1e-6f, NK, NV, t, n.log, ctl, s));
    OK(wm_q8_planes_rows_put(y.out, nullptr, nq, nd, no, ns, D, D, t, s));
}
size_t diff(const void* a, const void* b, size_t bytes) { std::vector<uint32_t> u(bytes / 4), v(bytes / 4); CK(cudaMemcpy(u.data(), a, bytes, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(v.data(), b, bytes, cudaMemcpyDeviceToHost)); size_t n = 0; for (size_t i = 0; i < u.size(); ++i) n += u[i] != v[i]; return n; }
template <class F> double graph_us(F f, int reps, cudaStream_t s) {
    cudaGraph_t g; cudaGraphExec_t e; CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal)); for (int l = 0; l < L; ++l) f(l); CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&e, g, 0));
    std::vector<float> v; cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    static int tag = 1 << 20; int c4[4]; CK(cudaMemcpy(c4, ctl, 16, cudaMemcpyDeviceToHost));
    for (int i = 0; i < reps + 3; ++i) { c4[3] = ++tag; CK(cudaMemcpyAsync(ctl, c4, 16, cudaMemcpyHostToDevice, s)); CK(cudaEventRecord(a, s)); CK(cudaGraphLaunch(e, s)); CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms, a, b)); if (i > 2) v.push_back(ms * 1e3f / L); }
    CK(cudaGraphExecDestroy(e)); CK(cudaGraphDestroy(g)); std::sort(v.begin(), v.end()); return v[v.size() / 2];
}
int main(int argc, char** argv) {
    const int windows = argc > 1 ? atoi(argv[1]) : 60, reps = argc > 2 ? atoi(argv[2]) : 60; cudaStream_t s; CK(cudaStreamCreate(&s)); BANK = wm_gdn_bank_values(NK, NV);
    for (auto& y : lay) {
        y.in = planes(PR, D, 2e-4f); y.out = planes(D, D, 2e-4f); y.cw = devr(4 * C, 0.f, 0.5f); y.A = devr(NV, -0.03f, 0.01f); y.dt = devr(NV, 0.f, 1.f); y.norm = devr(128, 1.f, 0.1f);
        y.o = Old{dev<float>(3 * C), dev<float>(NV * 16384), dev<float>(11 * C), dev<float>(8 * NK * 128), dev<float>(8 * NV * 128), dev<float>(8 * NV), dev<float>(NV * 16384), dev<float>(8 * C)};
        y.n = New{dev<float>(3 * C), dev<float>(NV * 16384), dev<float>(wm_gdn_log_values(NK, NV))};
    }
    x = dev<float>(RT * D); big = dev<float>(RT * PR); core = dev<float>(RT * D); oo = dev<float>(RT * D); os = dev<float>(RT * D); no = dev<float>(RT * D); ns = dev<float>(RT * D); xd = dev<float>(RT * D / 32); nd = dev<float>(RT * D / 32); xq = dev<int8_t>(RT * D); nq = dev<int8_t>(RT * D); ctl = dev<int>(4);
    int bank = -1, kept = 0; size_t bad = 0, cmp = 0; std::vector<float> h(RT * D); std::normal_distribution<float> g(0.f, 1.f);
    for (int w = 0; w < windows; ++w) {
        const int t = 1 + (w < 8 ? w : rng() % 8), keep = 1 + rng() % t; const int cur = bank < 0 ? 0 : 1 - bank, c[4] = {cur, bank < 0 ? 0 : kept, bank < 0 ? -1 : kept, 1000 + w};
        CK(cudaMemcpy(ctl, c, 16, cudaMemcpyHostToDevice)); size_t b0 = bad;
        for (int l = 0; l < L; ++l) {   // every layer its own input
            for (auto& v : h) v = g(rng); CK(cudaMemcpy(x, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
            old_chain(l, t, s); CK(cudaStreamSynchronize(s)); new_chain(l, t, s); CK(cudaStreamSynchronize(s));
            bad += diff(oo, no, t * D * 4) + diff(os, ns, t * D * 4); cmp += 2;
            if (keep < t) OK(wm_gdn_replay(lay[l].o.S, lay[l].o.conv, NK, NV, keep, lay[l].o.hist, lay[l].o.k, lay[l].o.d, lay[l].o.dc, lay[l].o.S0, s));
        }
        bank = cur, kept = rng() % 6 ? keep : keep;
        if (rng() % 3 == 0) {   // settle, compare the states, go on from the settled ones
            for (auto& y : lay) { OK(wm_gdn_settle(y.n.S, y.n.conv, NK, NV, y.n.log, bank, kept, s)); CK(cudaStreamSynchronize(s)); bad += diff(y.o.S, y.n.S, NV * 16384 * 4) + diff(y.o.conv, y.n.conv, 3 * C * 4); cmp += 2; }
            bank = -1;
        }
        if (bad != b0) printf("window %d: %d rows, %d kept: %zu values differ\n", w, t, keep, bad - b0);
    }
    printf("%zu comparisons, %zu values differ\n", cmp, bad);
    for (int t : {1, 2, 3, 4, 5, 6, 8}) {
        const int k = t > 1 ? t - 1 : 1, c[4] = {0, k, k, 0}; CK(cudaMemcpy(ctl, c, 16, cudaMemcpyHostToDevice));
        auto o = [&](int l) { old_chain(l, t, s); }; auto n = [&](int l) { new_chain(l, t, s); };
        auto r = [&](int l) { Old& y = lay[l].o; OK(wm_gdn_replay(y.S, y.conv, NK, NV, k, y.hist, y.k, y.d, y.dc, y.S0, s)); };
        const double a = graph_us(o, reps, s), b = graph_us(n, reps, s), b2 = graph_us(n, reps, s), a2 = graph_us(o, reps, s), rp = t > 1 ? graph_us(r, reps, s) : 0;
        printf("T %d: before %.2f / %.2f us per layer, merged %.2f / %.2f: %+.2f us; a replay before took %.2f\n", t, a, a2, b, b2, (b + b2 - a - a2) / 2, rp);
    }
    // the steps alone, T rows, one row fewer kept before: input side, core, output side
    for (int t : {2, 3, 4, 6}) {
        const int k = t - 1, c[4] = {0, k, k, 0}; CK(cudaMemcpy(ctl, c, 16, cudaMemcpyHostToDevice)); const bool q = t > 2;
        const double i0 = graph_us([&](int l) { int r = wm_q8_planes_matvec_x(lay[l].in, nullptr, x, big, PR, D, t, s); if (r == 100) { OK(wm_quantize_x_q8(x, xq, xd, t * D, s)); OK(wm_q8_planes_matvec_t(lay[l].in, xq, xd, big, PR, D, t, s)); } }, reps, s);
        const double i1 = graph_us([&](int l) { if (q) OK(wm_quantize_x_q8(x, nq, nd, t * D, s)); OK(wm_q8_planes_rows_conv(lay[l].in, q ? nullptr : x, nq, nd, big, PR, D, t, lay[l].cw, lay[l].n.conv, lay[l].n.log, BANK, ctl, C, s)); }, reps, s);
        const double g0 = graph_us([&](int l) { Lay& y = lay[l]; Old& o = y.o; OK(wm_gdn_window(big, PR, C, C + D, C + D + NV, y.cw, o.conv, o.c, y.A, y.dt, y.norm, o.S, core, D, 1e-6f, NK, NV, t, o.hist, o.k, o.d, o.dc, o.S0, s)); }, reps, s);
        const double g1 = graph_us([&](int l) { Lay& y = lay[l]; OK(wm_gdn_window2(big, PR, C, C + D, C + D + NV, y.A, y.dt, y.norm, y.n.S, nq, nd, 1e-6f, NK, NV, t, y.n.log, ctl, s)); }, reps, s);
        const double o0 = graph_us([&](int l) { int r = wm_q8_planes_matvec_x(lay[l].out, nullptr, core, oo, D, D, t, s); if (r == 100) { OK(wm_quantize_x_q8(core, xq, xd, t * D, s)); OK(wm_q8_planes_matvec_t(lay[l].out, xq, xd, oo, D, D, t, s)); } OK(wm_copy_f32(os, oo, t * D, s)); }, reps, s);
        const double o1 = graph_us([&](int l) { OK(wm_q8_planes_rows_put(lay[l].out, nullptr, nq, nd, no, ns, D, D, t, s)); }, reps, s);
        printf("T %d: input projection %.2f -> %.2f with the conv, core %.2f (conv + core) -> %.2f, output %.2f (with its copy) -> %.2f\n", t, i0, i1, g0, g1, o0, o1);
    }
    return bad != 0;
}
