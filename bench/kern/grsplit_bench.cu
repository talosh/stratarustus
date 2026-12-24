// T119: the GatedResidual is computed whole on both cards. What each of its kernels costs with all of its work and with half of it (half the rows of W_down,
// half the columns of W_up), the weights cold: whether each card could do half and send the other its result.
//   build: nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -mno-avx -Icrates/wm-cuda/kernels -o target/grsplit_bench bench/kern/grsplit_bench.cu
#include "../../crates/wm-cuda/kernels/hc_gated_residual.cu"
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>
extern "C" int wm_act_fixed() { return 0; }
extern "C" int wm_act_np_at(const void*, const char*) { return 1; }
#define CK(x) do { auto r_ = (x); if (r_ != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(r_)); exit(1); } } while (0)
constexpr int L = 48, RT = 8;
std::mt19937 rng(3);
template <class V> V* up(const std::vector<V>& v) { V* p; CK(cudaMalloc(&p, v.size() * sizeof(V))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice)); return p; }
uint8_t* q8(size_t n, bool planes) { std::vector<uint8_t> v(n / 32 * 34); for (size_t i = 0; i + 4 <= v.size(); i += 4) { uint32_t r = rng(); memcpy(&v[i], &r, 4); }
    for (size_t i = 0; i < n / 32; ++i) { const uint16_t d = 0x1000 + rng() % 0x0400; memcpy(planes ? &v[n + i * 2] : &v[i * 34], &d, 2); } return up(v); }
float* fl(size_t n, float m, float s) { std::vector<float> v(n); std::normal_distribution<float> g(m, s); for (auto& x : v) x = g(rng); return up(v); }
uint8_t *wd[L], *wi[L], *wu[L]; float *nw[L], *h, *pre, *ip, *rs, *inj, *x;
template <class F> double us(F f, int reps, cudaStream_t s) {
    cudaGraph_t g; cudaGraphExec_t e; CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal)); for (int l = 0; l < L; ++l) f(l); CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&e, g, 0));
    std::vector<float> v; cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int i = 0; i < reps + 3; ++i) { CK(cudaEventRecord(a, s)); CK(cudaGraphLaunch(e, s)); CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b)); float m; CK(cudaEventElapsedTime(&m, a, b)); if (i > 2) v.push_back(m * 1e3f / L); }
    CK(cudaGraphExecDestroy(e)); CK(cudaGraphDestroy(g)); std::sort(v.begin(), v.end()); return v[v.size() / 2];
}
template <int T> void a(int l, int groups, cudaStream_t s) { gr_a2<T, 4><<<dim3(groups, HC), 256, 0, s>>>(h, nw[l], wd[l], wi[l], pre, ip, rs, 1e-6f, GrX{}); }
template <int T> void b(int l, int blocks, cudaStream_t s) { gr_b3<T><<<blocks, 256, 0, s>>>(h, nw[l], rs, pre, ip, inj, wu[l], x, GrX{}); }
template <int T> void run(int reps, cudaStream_t s) {
    const int A = R / 8 + 1, B = D / 8;
    printf("T %d: down %.2f, half %.2f, quarter %.2f | up %.2f, half %.2f, quarter %.2f | both %.2f, both halves %.2f us\n", T, us([&](int l) { a<T>(l, A, s); }, reps, s), us([&](int l) { a<T>(l, A / 2 + 1, s); }, reps, s),
        us([&](int l) { a<T>(l, A / 4 + 1, s); }, reps, s), us([&](int l) { b<T>(l, B, s); }, reps, s), us([&](int l) { b<T>(l, B / 2, s); }, reps, s), us([&](int l) { b<T>(l, B / 4, s); }, reps, s),
        us([&](int l) { a<T>(l, A, s); b<T>(l, B, s); }, reps, s), us([&](int l) { a<T>(l, A / 2 + 1, s); b<T>(l, B / 2, s); }, reps, s)); fflush(stdout);
}
int main(int argc, char** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 40; cudaStream_t s; CK(cudaStreamCreate(&s));
    for (int l = 0; l < L; ++l) wd[l] = q8((size_t) R * H, true), wi[l] = q8((size_t) HC * H, false), wu[l] = q8((size_t) R * H, true), nw[l] = fl(H, 0.7f, 0.1f);
    h = fl(RT * H, 0.f, 1.f); pre = fl(4 * RT * R, 0.f, 1.f); ip = fl(4 * RT * HC, 0.f, 1.f); rs = fl(RT * HC, 1.f, 0.1f); inj = fl(RT * HC, 1.f, 0.1f); x = fl(RT * D, 0.f, 1.f);
    run<1>(reps, s); run<2>(reps, s); run<3>(reps, s); run<4>(reps, s);
}
