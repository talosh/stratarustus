// RC2-G8: T-row f32 matvec (the MoE router in verify windows: 257 x 2048 f32, f32_matvec_t_k) on synthetic data:
// candidates that stage the T activation rows in shared memory, checked bitwise against production.
// build: nvcc -O3 -std=c++17 -arch=sm_61 -lineinfo -Wno-deprecated-gpu-targets -o target/rc2/mv_bench bench/kern/mv_bench.cu
#include "../../crates/wm-cuda/kernels/elementwise.cu"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
// S: x [T][k] staged in shared memory once per block of RW rows (warps); per row the same fma chain as f32_matvec_t_k
// (lane-strided i, ascending, `s += w * x`), then the same shuffle tree. UN = unroll of the i loop.
template <int T, int RW, int UN>
__global__ void __launch_bounds__(32 * RW) mv_s_k(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int k) {
    extern __shared__ float xs[];   // [T][k]
    const int tid = threadIdx.y * 32 + threadIdx.x;
    for (int i = tid; i < T * k / 4; i += 32 * RW) ((float4*) xs)[i] = __ldg((const float4*) x + i);
    __syncthreads();
    const int row = blockIdx.x * RW + threadIdx.y;
    if (row >= rows) return;
    const float* wr = w + (size_t) row * k;
    float s[T];
#pragma unroll
    for (int t = 0; t < T; ++t) s[t] = 0.f;
#pragma unroll UN
    for (int i = threadIdx.x; i < k; i += 32) {
        const float wv = ldw(wr + i);
#pragma unroll
        for (int t = 0; t < T; ++t) s[t] += wv * xs[t * k + i];
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s[t] += __shfl_xor_sync(0xffffffffu, s[t], o);
        if (threadIdx.x == 0) y[(size_t) t * rows + row] = s[t];
    }
}
}  // namespace

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

template <int T>
void run(const float* dw, const float* dx, float* dy, float* dref, int rows, int k) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    const size_t ny = (size_t) T * rows;
    static char* flush = nullptr;
    const size_t nfl = 32u << 20;   // 32 MB written before every timed launch: weights come from DRAM, as in the engine
    if (!flush) CK(cudaMalloc(&flush, nfl));
    auto timeit = [&](const char* name, auto launch, bool check) {
        CK(cudaMemset(dy, 0, ny * 4));
        launch(); CK(cudaDeviceSynchronize());
        const int reps = 300;
        std::vector<float> ts(reps);
        for (int i = 0; i < reps; ++i) {
            CK(cudaMemsetAsync(flush, i & 0xff, nfl));
            cudaEventRecord(a);
            launch();
            cudaEventRecord(b);
            CK(cudaEventSynchronize(b));
            cudaEventElapsedTime(&ts[i], a, b);
        }
        std::sort(ts.begin(), ts.end());
        const float ms = ts[reps / 2] * reps;   // median (scaled back to per-launch below)
        const char* ok = "";
        if (check) {
            std::vector<float> p(ny), q(ny);
            CK(cudaMemcpy(p.data(), dy, ny * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(q.data(), dref, ny * 4, cudaMemcpyDeviceToHost));
            ok = memcmp(p.data(), q.data(), ny * 4) == 0 ? " bitwise" : " DIFFERS";
        }
        printf("  T%d %-16s %7.2f us%s\n", T, name, 1e3f * ms / reps, ok);
    };
    timeit("prod t_k", [&] { f32_matvec_t_k<T, float><<<(rows + 3) / 4, dim3(32, 4)>>>(dw, dx, dy, rows, k); }, false);
    CK(cudaMemcpy(dref, dy, ny * 4, cudaMemcpyDeviceToDevice));
    if (T == 1) timeit("prod matvec_k", [&] { f32_matvec_k<float><<<(rows + 3) / 4, dim3(32, 4)>>>(dw, dx, dy, rows, k); }, true);
    const size_t sm = (size_t) T * k * 4;
    if (sm <= 48 * 1024) {
        timeit("S rw4 un8", [&] { mv_s_k<T, 4, 8><<<(rows + 3) / 4, dim3(32, 4), sm>>>(dw, dx, dy, rows, k); }, true);
        timeit("S rw4 un16", [&] { mv_s_k<T, 4, 16><<<(rows + 3) / 4, dim3(32, 4), sm>>>(dw, dx, dy, rows, k); }, true);
        timeit("S rw8 un8", [&] { mv_s_k<T, 8, 8><<<(rows + 7) / 8, dim3(32, 8), sm>>>(dw, dx, dy, rows, k); }, true);
        timeit("S rw8 un16", [&] { mv_s_k<T, 8, 16><<<(rows + 7) / 8, dim3(32, 8), sm>>>(dw, dx, dy, rows, k); }, true);
        timeit("S rw2 un16", [&] { mv_s_k<T, 2, 16><<<(rows + 1) / 2, dim3(32, 2), sm>>>(dw, dx, dy, rows, k); }, true);
    }
}

int main() {
    const int rows = 257, k = 2048;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> w((size_t) rows * k), x((size_t) 8 * k);
    for (auto& v : w) v = nd(rng) * 0.02f;
    for (auto& v : x) v = nd(rng);
    float *dw, *dx, *dy, *dref;
    CK(cudaMalloc(&dw, w.size() * 4)); CK(cudaMalloc(&dx, x.size() * 4)); CK(cudaMalloc(&dy, 8 * rows * 4)); CK(cudaMalloc(&dref, 8 * rows * 4));
    CK(cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    printf("router 257 x 2048 f32 (2.1 MB), median of 300 launches, L2 flushed before each\n");
    run<4>(dw, dx, dy, dref, rows, k);   // warm-up (clocks)
    printf("-- measured --\n");
    run<1>(dw, dx, dy, dref, rows, k);
    run<2>(dw, dx, dy, dref, rows, k);
    run<3>(dw, dx, dy, dref, rows, k);
    run<4>(dw, dx, dy, dref, rows, k);
    run<5>(dw, dx, dy, dref, rows, k);
    return 0;
}
