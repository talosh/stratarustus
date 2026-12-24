// T115 / T118: the exchange between two cards, as the engine runs it 80 times per window: GatedResidual -> output projection (partial also stored in the
// other card's memory) -> receive and inject -> next GatedResidual. Three ways, the same numbers: events between the cards; the injection starts at once and
// waits for the values themselves (WM_XSPIN=1); the output projection waits and injects (WM_XSPIN=2); and each card computes half of the GatedResidual (T119,
// WM_GR_SPLIT=1). Two linked cards; every step's weights are its own.
// Compares the residuals of both cards and all ways bitwise, single launches and one captured two-card graph, then times the graphs.
//   build: bench/kern/spin_bench.sh      run: target/spin_bench [repeats]
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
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
int wm_q8_planes_rows_put(const uint8_t* w, const float* x, const int8_t* xq, const float* xd, float* y, float* put, int rows, int k, int t, void* s);
int wm_add_inject_rows(float* h, const float* o, const float* r, const float* inj, int t, void* s);
int wm_hc_gr_a(const float* h, const float* nw, const void* wd, const void* wi, float* pre_p, float* inj_p, float* rstd, int t, float eps, int planes, void* s);
int wm_hc_gr_b(const float* h, const float* nw, const float* rstd, const float* pre_p, const float* inj_p, float* inj, const void* wu, float* x, int t, int planes, void* s);
int wm_xspin_clear(float* p, int n, void* s);
int wm_hc_gr_slot();
int wm_hc_gr_split(const float* h, const float* nw, const void* wd, const void* wi, const void* wu, float* pre_p, float* inj_p, float* rstd, float* inj, float* x, int t, float eps, int planes, int card,
                   const int* ctl, int e, long long* put, const long long* rx, int* late, void* s);
int wm_add_inject_spin(float* h, const float* o, float* r, const float* inj, int t, int* late, void* s);
int wm_q8_planes_rows_inj(const uint8_t* w, const float* x, const int8_t* xq, const float* xd, float* put, float* rx, float* h, const float* inj, int* late, int rows, int k, int t, void* s);
}
constexpr int D = 2048, H = 4 * D, R = 256, HC = 4, N = 40, RT = 8;
const int L2 = 2 * N * (getenv("LOOPS") ? atoi(getenv("LOOPS")) : 1);   // exchanges per chain
std::mt19937 rng(5);
template <class T> T* up(const std::vector<T>& v) { T* p; CK(cudaMalloc(&p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
std::vector<float> fl(size_t n, float mean, float sd) { std::vector<float> v(n); std::normal_distribution<float> g(mean, sd); for (auto& x : v) x = g(rng); return v; }
std::vector<uint8_t> q8(size_t n, bool planes, int e) { std::vector<uint8_t> v(n / 32 * 34); for (size_t i = 0; i + 4 <= v.size(); i += 4) { uint32_t r = rng(); memcpy(&v[i], &r, 4); }
    for (size_t i = 0; i < n / 32; ++i) { const uint16_t d = e + rng() % 0x0400; memcpy(planes ? &v[n + i * 2] : &v[i * 34], &d, 2); } return v; }
struct Lay { uint8_t *wd, *wi, *wu, *wo; float* nw; };
struct Card { Lay y[N]; float *h, *o, *x, *inj, *pre, *ip, *rs, *xd, *rx, *ev; int *late, *ctl; long long* gr; int8_t* xq; cudaStream_t s; cudaEvent_t ready; } C[2];   // rx, ev: what the other card writes (two slots each)
int T, WAY; size_t bad = 0, cmp = 0;
// WAY 0: events. 1: an injection that waits (T115). 2: the producer injects (T118). 3: 2 and split GatedResiduals (T119)
void chain() {
    const bool spin = WAY > 0;
    for (int i = 0; i < L2; ++i) {
        for (int c : {0, 1}) {
            CK(cudaSetDevice(c)); Card& k = C[c]; Lay& y = k.y[i % N]; const int prev = i & 1 ? 0 : 1; void* s = k.s;   // the slot of the exchange before this step
            float* r = (spin ? k.rx : k.ev) + prev * RT * D;
            if (i && WAY == 0) OK(wm_add_inject_rows(k.h, k.o, r, k.inj, T, s));
            if (i && WAY == 1) OK(wm_add_inject_spin(k.h, k.o, r, k.inj, T, k.late, s));
            const size_t gs = (size_t) wm_hc_gr_slot() * (i & 1);
            if (WAY == 3) OK(wm_hc_gr_split(k.h, y.nw, y.wd, y.wi, y.wu, k.pre, k.ip, k.rs, k.inj, k.x, T, 1e-6f, 1, c, k.ctl, i % 256, C[1 - c].gr + gs, k.gr + gs, k.late, s));
            else { OK(wm_hc_gr_a(k.h, y.nw, y.wd, y.wi, k.pre, k.ip, k.rs, T, 1e-6f, 1, s)); OK(wm_hc_gr_b(k.h, y.nw, k.rs, k.pre, k.ip, k.inj, y.wu, k.x, T, 1, s)); }
            const bool last = i == L2 - 1; Card& z = C[1 - c]; float* put = (spin && !last ? z.rx : z.ev) + (i & 1) * RT * D;
            if (T > 2) OK(wm_quantize_x_q8(k.x, k.xq, k.xd, T * D, s));
            if (WAY >= 2 && !last) OK(wm_q8_planes_rows_inj(y.wo, T > 2 ? nullptr : k.x, k.xq, k.xd, put, k.rx + (i & 1) * RT * D, k.h, k.inj, k.late, D, D, T, s));
            else OK(wm_q8_planes_rows_put(y.wo, T > 2 ? nullptr : k.x, k.xq, k.xd, k.o, put, D, D, T, s));
            if (!spin || last) CK(cudaEventRecord(k.ready, k.s));
        }
        if (!spin || i == L2 - 1) for (int c : {0, 1}) { CK(cudaSetDevice(c)); CK(cudaStreamWaitEvent(C[c].s, C[1 - c].ready, 0)); }
    }
    for (int c : {0, 1}) { CK(cudaSetDevice(c)); OK(wm_add_inject_rows(C[c].h, C[c].o, C[c].ev + RT * D, C[c].inj, T, C[c].s)); }   // the last exchange as before
}
void init(const std::vector<float>& h) { static int tag = 0; ++tag; for (int c : {0, 1}) { CK(cudaSetDevice(c)); CK(cudaMemcpy(C[c].h, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(C[c].ctl + 3, &tag, 4, cudaMemcpyHostToDevice)); CK(cudaDeviceSynchronize()); } }
std::vector<uint32_t> state(int c) { CK(cudaSetDevice(c)); CK(cudaStreamSynchronize(C[c].s)); std::vector<uint32_t> v(T * H); CK(cudaMemcpy(v.data(), C[c].h, v.size() * 4, cudaMemcpyDeviceToHost)); return v; }
void check(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, const char* what, int c) { ++cmp; size_t n = 0; for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i]; bad += n; if (n) { printf("\n   T %d %s card %d: %zu of %zu differ:", T, what, c, n, a.size());
    for (int t = 0; t < T; ++t) { size_t m = 0; double e = 0, r = 0; for (int i = 0; i < H; ++i) { float x, y; memcpy(&x, &a[(size_t) t * H + i], 4); memcpy(&y, &b[(size_t) t * H + i], 4); m += a[(size_t) t * H + i] != b[(size_t) t * H + i]; e += (double) (x - y) * (x - y), r += (double) x * x; }
        printf(" row %d: %zu (%.2g)", t, m, sqrt(e / r)); } printf("\n"); } }
int main(int argc, char** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 60; for (int c : {0, 1}) { CK(cudaSetDevice(c)); CK(cudaDeviceEnablePeerAccess(1 - c, 0)); }
    std::vector<std::vector<uint8_t>> wd, wi, wu; std::vector<std::vector<float>> nw; for (int l = 0; l < N; ++l) wd.push_back(q8((size_t) R * H, true, 0x1000)), wi.push_back(q8((size_t) HC * H, false, 0x1000)), wu.push_back(q8((size_t) R * H, true, 0x1800)), nw.push_back(fl(H, 0.7f, 0.1f));
    const auto h0 = fl(RT * H, 0.f, 1.f);
    for (int c : {0, 1}) {   // the GatedResiduals are the same on both cards, the projections each card's own
        CK(cudaSetDevice(c)); Card& k = C[c]; for (int l = 0; l < N; ++l) k.y[l] = Lay{up(wd[l]), up(wi[l]), up(wu[l]), up(q8((size_t) D * D, true, 0x0800)), up(nw[l])};
        auto z = [&](size_t n) { return up(std::vector<float>(n, 0.f)); }; k.h = z(RT * H); k.o = z(RT * D); k.x = z(RT * D); k.inj = z(64); k.pre = z(4 * RT * R); k.ip = z(1024); k.rs = z(64); k.xd = z(RT * D / 32); k.rx = z(2 * RT * D); k.ev = z(2 * RT * D); k.late = (int*) z(1); k.ctl = (int*) z(4); k.gr = (long long*) z(4 * (size_t) wm_hc_gr_slot());
        k.xq = (int8_t*) z(RT * D / 4); CK(cudaStreamCreate(&k.s)); CK(cudaEventCreateWithFlags(&k.ready, cudaEventDisableTiming)); OK(wm_xspin_clear(k.rx, 2 * RT * D, k.s)); CK(cudaStreamSynchronize(k.s));
    }
    auto capture = [&] {   // as the engine's capture_two_card: origin card 0's stream, card 1 forked in and joined
        cudaEvent_t f, j; CK(cudaSetDevice(0)); CK(cudaEventCreateWithFlags(&f, cudaEventDisableTiming)); CK(cudaSetDevice(1)); CK(cudaEventCreateWithFlags(&j, cudaEventDisableTiming)); CK(cudaSetDevice(0));
        CK(cudaStreamBeginCapture(C[0].s, cudaStreamCaptureModeRelaxed)); CK(cudaEventRecord(f, C[0].s)); CK(cudaSetDevice(1)); CK(cudaStreamWaitEvent(C[1].s, f, 0)); chain(); CK(cudaSetDevice(1)); CK(cudaEventRecord(j, C[1].s));
        CK(cudaSetDevice(0)); CK(cudaStreamWaitEvent(C[0].s, j, 0)); cudaGraph_t g; cudaGraphExec_t e; CK(cudaStreamEndCapture(C[0].s, &g)); CK(cudaGraphInstantiate(&e, g, 0)); return e;
    };
    auto timed = [&](cudaGraphExec_t e, int n) { std::vector<float> v; cudaEvent_t a, b; CK(cudaSetDevice(0)); CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        for (int i = 0; i < n + 3; ++i) { init(h0); CK(cudaSetDevice(0)); CK(cudaEventRecord(a, C[0].s)); CK(cudaGraphLaunch(e, C[0].s)); CK(cudaEventRecord(b, C[0].s)); CK(cudaEventSynchronize(b)); float m; CK(cudaEventElapsedTime(&m, a, b)); if (i > 2) v.push_back(m * 1e3f); }
        std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    const char* names[] = {"before", "inject waits", "producer injects", "and split GatedResidual"};
    for (int t = 1; t <= 8; ++t) {
        T = t; WAY = 0; init(h0); chain(); const auto r0 = state(0), r1 = state(1); check(r0, r1, "before", 1); const auto e0 = capture(); timed(e0, 1); check(r0, state(0), "before, graph", 0); check(r0, state(1), "before, graph", 1);
        const float b0 = timed(e0, reps) / L2; printf("T %d: before %.2f us per exchange", t, b0); float us[4] = {};
        for (int w = 1; w <= 3; ++w) {
            WAY = w; init(h0); chain(); check(r0, state(0), names[w], 0); check(r0, state(1), names[w], 1); const auto e = capture(); us[w] = timed(e, reps) / L2; check(r0, state(0), names[w], 2); check(r0, state(1), names[w], 3);
            printf(" | %s %.2f", names[w], us[w]); fflush(stdout); CK(cudaGraphExecDestroy(e));
        }
        const float b1 = timed(e0, reps) / L2; printf(" | before %.2f\n", b1); fflush(stdout); CK(cudaGraphExecDestroy(e0));
        float m = 0; for (auto u : r0) { float f; memcpy(&f, &u, 4); m = std::max(m, fabsf(f)); } if (!(m < 1e6f)) printf("   (values up to %g)\n", m);
    }
    for (int c : {0, 1}) { int late; CK(cudaSetDevice(c)); CK(cudaMemcpy(&late, C[c].late, 4, cudaMemcpyDeviceToHost)); if (late) printf("card %d: a wait ended early\n", c); }
    printf("%zu comparisons, %zu values differ\n", cmp, bad); return bad != 0;
}
