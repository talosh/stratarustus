// T039: the f32 router (257 x 2048) of decode, T = 1..8: every weight of a lane requested before the activations are staged.
// 40 cold matrices as one captured graph, time per call, bitwise against production.
// build: nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -mno-avx -o target/rt_bench bench/kern/rt_bench.cu
#include "../../crates/wm-cuda/kernels/elementwise.cu"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { auto r_ = (x); if (r_ != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(r_)); exit(1); } } while (0)
namespace {
// K fixed at 2048: 64 weights per lane, PF of them ahead (64: all). RW rows (warps) per block share x [T][K] in shared memory.
template <int T, int RW, int PF>
__global__ void __launch_bounds__(32 * RW) rt_k(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows) {
    constexpr int K = 2048, N = K / 32;
    __shared__ __align__(16) float xs[T][K];
    const int lane = threadIdx.x, tid = threadIdx.y * 32 + lane, row = blockIdx.x * RW + threadIdx.y;
    const bool on = row < rows;
    const float* wr = w + (size_t) row * K + lane;
    float v[N], s[T];
    if (on)
#pragma unroll
        for (int i = 0; i < PF; ++i) v[i] = __ldg(wr + 32 * i);
    for (int i = tid; i < T * K / 4; i += 32 * RW) ((float4*) xs)[i] = __ldg((const float4*) x + i);
    __syncthreads();
    if (!on) return;
#pragma unroll
    for (int t = 0; t < T; ++t) s[t] = 0.f;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        if (i + PF < N) v[i + PF] = __ldg(wr + 32 * (i + PF));
#pragma unroll
        for (int t = 0; t < T; ++t) s[t] += v[i] * xs[t][32 * i + lane];
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s[t] += __shfl_xor_sync(0xffffffffu, s[t], o);
        if (lane == 0) y[(size_t) t * rows + row] = s[t];
    }
}
constexpr int N = 40, ROWS = 257;
float *W[N], *x, *y[2];
template <class F> float timed(F f, cudaStream_t q) {
    cudaGraph_t g; cudaGraphExec_t ge; CK(cudaStreamBeginCapture(q, cudaStreamCaptureModeRelaxed)); for (int i = 0; i < N; ++i) f(W[i]); CK(cudaStreamEndCapture(q, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); std::vector<float> ms;
    for (int r = 0; r < 60; ++r) { float m; cudaEventRecord(a, q); cudaGraphLaunch(ge, q); cudaEventRecord(b, q); CK(cudaEventSynchronize(b)); cudaEventElapsedTime(&m, a, b); if (r >= 10) ms.push_back(m); }
    std::sort(ms.begin(), ms.end()); cudaGraphExecDestroy(ge); cudaGraphDestroy(g); return ms[ms.size() / 2] * 1e3f / N;
}
template <int T> void bench() {
    cudaStream_t q; CK(cudaStreamCreate(&q)); std::vector<float> a(T * ROWS), b(T * ROWS);
    auto one = [&](const char* n, auto f) {
        f(W[1], y[1]); CK(cudaStreamSynchronize(q)); CK(cudaMemcpy(b.data(), y[1], b.size() * 4, cudaMemcpyDeviceToHost));
        printf("  %s %.2f%s", n, timed([&](float* w) { f(w, y[1]); }, q), memcmp(a.data(), b.data(), a.size() * 4) ? " DIFFERENT" : "");
    };
    if (T == 1) wm_f32_matvec(W[1], x, y[0], ROWS, 2048, q); else wm_f32_matvec_t(W[1], x, y[0], ROWS, 2048, T, q);
    CK(cudaStreamSynchronize(q)); CK(cudaMemcpy(a.data(), y[0], a.size() * 4, cudaMemcpyDeviceToHost));
    printf("T %d, us:", T);
    one("now", [&](float* w, float* o) { if (T == 1) wm_f32_matvec(w, x, o, ROWS, 2048, q); else wm_f32_matvec_t(w, x, o, ROWS, 2048, T, q); });
#define V(RW, PF) one("rw" #RW "/" #PF, [&](float* w, float* o) { rt_k<T, RW, PF><<<(ROWS + RW - 1) / RW, dim3(32, RW), 0, q>>>(w, x, o, ROWS); })
    V(4, 8); V(4, 16); V(4, 32); V(4, 64); V(2, 64); V(1, 64); if (T <= 4) V(8, 16); V(2, 32);
    printf("\n");
}
}  // namespace
int main() {
    std::mt19937 r(1); std::normal_distribution<float> nd;
    auto mk = [&](size_t n) { std::vector<float> v(n); for (auto& f : v) f = nd(r); float* p; CK(cudaMalloc(&p, n * 4)); CK(cudaMemcpy(p, v.data(), n * 4, cudaMemcpyHostToDevice)); return p; };
    for (auto& w : W) w = mk((size_t) ROWS * 2048);
    x = mk(8 * 2048); y[0] = mk(8 * ROWS); y[1] = mk(8 * ROWS);
    bench<1>(); bench<2>(); bench<3>(); bench<4>(); bench<6>();
}
