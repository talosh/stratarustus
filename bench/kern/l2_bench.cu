// T103: how much faster are the decode kernels when their weights are already in L2, and can a small touch kernel on a parallel
// branch put them there while the kernel before runs? Production entry points, linked from the engine's kernel archive.
// build: bench/kern/l2_bench.sh
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (cudaError_t) (x); if (e_ != cudaSuccess) { printf("%s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
extern "C" int wm_hc_gr_a(const float* h, const float* nw, const uint8_t* wd, const uint8_t* wi, float* pre_p, float* inj_p, float* rstd, int t, float eps, int planes, void* s);
extern "C" int wm_hc_gr_b(const float* h, const float* nw, const float* rstd, const float* pre_p, const float* inj_p, float* inj, const uint8_t* wu, float* x, int t, int planes, void* s);
extern "C" int wm_q8_planes_matvec_x(const uint8_t* w, const uint8_t* gate, const float* x, float* y, int rows, int k, int t, void* s);
extern "C" int wm_q8_planes_matvec_t(const uint8_t* w, const int8_t* xq, const float* xd, float* y, int rows, int k, int t, void* s);
extern "C" int wm_quantize_x_q8(const float* x, int8_t* xq, float* xd, int n, void* s);
constexpr int D = 2048, H = 8192, R = 256, HC = 4;
// one read per 32-byte sector, cached in L2 only (.cg), the value dropped: LD loads in flight per thread
template <int LD>
__global__ void __launch_bounds__(256) touch_k(const uint8_t* p, size_t n, const uint8_t* p2, unsigned* out) {
    const size_t st = (size_t) gridDim.x * 256; unsigned x = 0;
#pragma unroll 1
    for (int m = 0; m < 2; ++m, p = p2) {
        if (p == nullptr) break;
        for (size_t i = (size_t) blockIdx.x * 256 + threadIdx.x; i < n / 32; i += st * LD) {
            unsigned v[LD];
#pragma unroll
            for (int u = 0; u < LD; ++u) { const size_t j = i + u * st; v[u] = 0; if (j < n / 32) asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v[u]) : "l"(p + j * 32)); }
#pragma unroll
            for (int u = 0; u < LD; ++u) x ^= v[u];
        }
    }
    if (x == 0x12345679u) *out = x;   // keeps the loads
}
__global__ void __launch_bounds__(256) pf_k(const uint8_t* p, size_t n) {
    for (size_t i = (size_t) blockIdx.x * 256 + threadIdx.x; i < n / 32; i += (size_t) gridDim.x * 256) asm volatile("prefetch.global.L2 [%0];" :: "l"(p + i * 32));
}
// a stand-in for the light kernels between the matrices (about `n` steps of arithmetic, no memory)
__global__ void spin_k(int n, float* o) { float a = threadIdx.x; for (int i = 0; i < n; ++i) a = a * 1.0001f + 0.5f; if (a == 1234.5f) *o = a; }
static double med(std::vector<float>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
int main(int argc, char** argv) {
    const int N = 24; int sm; CK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0)); printf("%s, %d SMs\n", pr.name, sm);
    std::mt19937 r(1); auto up = [&](size_t n, int kind) { uint8_t* p; std::vector<uint8_t> v(n / 32 * 34); for (auto& b : v) b = r();
        for (size_t i = 0; i < n / 32; ++i) { uint16_t d = 0x1800 + r() % 0x0800; memcpy(kind ? &v[i * 34] : &v[n + i * 2], &d, 2); } CK(cudaMalloc(&p, v.size())); CK(cudaMemcpy(p, v.data(), v.size(), cudaMemcpyHostToDevice)); return p; };
    const size_t GB = (size_t) R * H / 32 * 34, OUTN = (size_t) 1024 * 4096;   // the GatedResidual matrices; ssm_out's half per card
    struct Set { uint8_t *wd, *wu, *wi, *so; float* nw; } S[N];
    for (auto& s : S) { s.wd = up((size_t) R * H, 0); s.wu = up((size_t) R * H, 0); s.wi = up((size_t) HC * H, 1); s.so = up(OUTN, 0); std::vector<float> g(H, 0.7f); CK(cudaMalloc(&s.nw, H * 4)); CK(cudaMemcpy(s.nw, g.data(), H * 4, cudaMemcpyHostToDevice)); }
    float *h, *pre, *injp, *rstd, *inj, *x, *y, *xd, *o; int8_t* xq; std::vector<float> hh(8 * H); std::normal_distribution<float> nd; for (auto& f : hh) f = nd(r);
    CK(cudaMalloc(&h, hh.size() * 4)); CK(cudaMemcpy(h, hh.data(), hh.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMalloc(&pre, 4 * 8 * R * 4)); CK(cudaMalloc(&injp, 512)); CK(cudaMalloc(&rstd, 512)); CK(cudaMalloc(&inj, 512)); CK(cudaMalloc(&x, 8 * D * 4)); CK(cudaMalloc(&y, 8 * 4096 * 4)); CK(cudaMalloc(&xq, 8 * 4096)); CK(cudaMalloc(&xd, 8 * 128 * 4)); CK(cudaMalloc(&o, 4));
    cudaStream_t q, q2; CK(cudaStreamCreate(&q)); CK(cudaStreamCreate(&q2));
    // mode 0: cold; 1: each set touched just before, serially (the time of the touch is measured apart); 2: touched on a branch beside the kernels before
    auto run = [&](auto body) { cudaGraph_t g; cudaGraphExec_t ge; CK(cudaStreamBeginCapture(q, cudaStreamCaptureModeRelaxed)); for (int i = 0; i < N; ++i) body(i); CK(cudaStreamEndCapture(q, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); std::vector<float> ms; for (int k = 0; k < 41; ++k) { float m; cudaEventRecord(a, q); cudaGraphLaunch(ge, q); cudaEventRecord(b, q); CK(cudaEventSynchronize(b)); cudaEventElapsedTime(&m, a, b); if (k > 5) ms.push_back(m * 1e3f / N); }
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaEventDestroy(a); cudaEventDestroy(b); return med(ms); };
    auto gr = [&](int i, int t) { CK(wm_hc_gr_a(h, S[i].nw, S[i].wd, S[i].wi, pre, injp, rstd, t, 1e-6f, 1, q)); CK(wm_hc_gr_b(h, S[i].nw, rstd, pre, injp, inj, S[i].wu, x, t, 1, q)); };
    auto grx = [&](int i, int t) { CK(wm_hc_gr_a(h, S[i].nw, S[i].wd, S[i].wi, pre, injp, rstd, t, 1e-6f, 1, q)); };
    auto grb = [&](int i, int t) { CK(wm_hc_gr_b(h, S[i].nw, rstd, pre, injp, inj, S[i].wu, x, t, 1, q)); };
    auto so = [&](int i, int t) { int e = wm_q8_planes_matvec_x(S[i].so, nullptr, y, y, 1024, 4096, t, q); if (e == 100) { CK(wm_quantize_x_q8(y, xq, xd, t * 4096, q)); e = wm_q8_planes_matvec_t(S[i].so, xq, xd, y, 1024, 4096, t, q); } CK(e); };
    for (int cta : {sm, 2 * sm, 4 * sm}) printf("touch 2.23 MB x 2 with %3d blocks: ld8 %.1f us, ld4 %.1f, prefetch instr %.1f\n", cta, run([&](int i) { touch_k<8><<<cta, 256, 0, q>>>(S[i].wd, GB, S[i].wu, (unsigned*) o); }), run([&](int i) { touch_k<4><<<cta, 256, 0, q>>>(S[i].wd, GB, S[i].wu, (unsigned*) o); }), run([&](int i) { pf_k<<<cta, 256, 0, q>>>(S[i].wd, GB); pf_k<<<cta, 256, 0, q>>>(S[i].wu, GB); }));
    for (int t : {1, 2, 3, 4}) {
        printf("T %d | down cold %.1f, in L2 %.1f | up cold %.1f, in L2 %.1f | pair cold %.1f, in L2 %.1f | out matvec cold %.1f, in L2 %.1f us\n", t, run([&](int i) { grx(i, t); }), run([&](int) { grx(0, t); }), run([&](int i) { grb(i, t); }), run([&](int) { grb(0, t); }), run([&](int i) { gr(i, t); }), run([&](int) { gr(0, t); }), run([&](int i) { so(i, t); }), run([&](int) { so(0, t); }));
        // a layer-like chain: spin (about 10 us) then the pair; the touch of the pair's weights beside the spin
        for (int sp : {0, 2000}) for (int how : {0, 1, 2, 3}) {
            const double a = run([&](int i) {
                if (how) { cudaEvent_t e; CK(cudaEventCreate(&e)); CK(cudaEventRecord(e, q)); CK(cudaStreamWaitEvent(q2, e, 0));
                    if (how == 1) { touch_k<8><<<2 * sm, 256, 0, q2>>>(S[i].wd, GB, S[i].wu, (unsigned*) o); }
                    if (how == 2) { pf_k<<<2 * sm, 256, 0, q2>>>(S[i].wd, GB); pf_k<<<2 * sm, 256, 0, q2>>>(S[i].wu, GB); }
                    if (how == 3) { touch_k<8><<<sm, 256, 0, q2>>>(S[i].wd, GB, S[i].wu, (unsigned*) o); }
                    CK(cudaEventRecord(e, q2)); if (i == N - 1) CK(cudaStreamWaitEvent(q, e, 0)); }
                if (sp) spin_k<<<16, 256, 0, q>>>(sp, o);
                gr(i, t); });
            printf("   spin %d, %s: %.1f us\n", sp, how == 0 ? "no touch     " : how == 1 ? "touch beside " : how == 2 ? "prefetch instr" : "touch, 1 per SM", a);
        }
        printf("   spin alone %.1f us\n", run([&](int) { spin_k<<<16, 256, 0, q>>>(2000, o); }));
    }
}
