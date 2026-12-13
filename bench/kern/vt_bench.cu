// T008: verify-window dense matvecs (T rows) on sm_75: grid and load-ahead variants of q8p_t_smem_k, bitwise check, cold L2.
// build: nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -mno-avx -o target/vt_bench bench/kern/vt_bench.cu
#include "../../crates/wm-cuda/kernels/q8_0_matvec_dp4a.cu"
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
static char* g_fl;
__global__ void flush_k(char* p, size_t n) { for (size_t i = (size_t) blockIdx.x * 256 + threadIdx.x; i < n / 32; i += (size_t) gridDim.x * 256) if (__ldg(p + i * 32) == 77) p[0] = 1; }
template <class F> double med(F f, int n = 31) {
    std::vector<double> v;
    for (int i = 0; i < n; ++i) { flush_k<<<2048, 256>>>(g_fl, 32u << 20);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); cudaEventRecord(a); f(); cudaEventRecord(b); CK(cudaEventSynchronize(b));
        float ms; cudaEventElapsedTime(&ms, a, b); v.push_back(ms * 1e3); cudaEventDestroy(a); cudaEventDestroy(b); }
    std::sort(v.begin(), v.end()); return v[n / 2];
}
template <int T> void run() {
    std::mt19937 g(3); const int SM = sm_count();
    for (auto [rows, k] : {std::pair<int,int>{4608, 2048}, {8704, 2048}, {2048, 4096}, {2048, 1024}, {1024, 2048}}) {
        const int nb = k / 32; const size_t wb = (size_t) rows * k + (size_t) rows * nb * 2; std::vector<uint8_t> hw(wb); for (auto& v : hw) v = g();
        for (size_t i = 0; i < (size_t) rows * nb; ++i) ((uint16_t*) (hw.data() + (size_t) rows * k))[i] = 0x1000 + g() % 0x800;
        std::vector<int8_t> hx(T * k); for (auto& v : hx) v = (int) (g() % 255) - 127; std::vector<float> hd(T * nb); for (auto& v : hd) v = (g() % 1000 + 1) * 1e-5f;
        uint8_t* w; int8_t* x; float *d, *y[2]; CK(cudaMalloc(&w, wb)); CK(cudaMalloc(&x, T * k)); CK(cudaMalloc(&d, T * nb * 4)); for (auto& p : y) CK(cudaMalloc(&p, T * rows * 4));
        CK(cudaMemcpy(w, hw.data(), wb, cudaMemcpyHostToDevice)); CK(cudaMemcpy(x, hx.data(), T * k, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d, hd.data(), T * nb * 4, cudaMemcpyHostToDevice));
        const size_t sm = (size_t) T * k + (size_t) T * nb * 4; const dim3 b2(32, 8); std::vector<float> h0(T * rows), h1(T * rows);
        auto chk = [&]() { CK(cudaMemcpy(h1.data(), y[1], T * rows * 4, cudaMemcpyDeviceToHost)); return memcmp(h0.data(), h1.data(), T * rows * 4) ? "DIFF" : "ok"; };
        const double p = med([&] { q8p_t_smem_k<T><<<min((rows + 7) / 8, SM * 8), b2, sm>>>(w, x, d, y[0], rows, k); });
        CK(cudaMemcpy(h0.data(), y[0], T * rows * 4, cudaMemcpyDeviceToHost));
        printf("T%d %5dx%-5d prod %6.1f us (%3.0f GB/s) |", T, rows, k, p, wb / p / 1e3);
        for (int per : {4, 3}) { const double v = med([&] { q8p_t_smem_k<T><<<min((rows + 7) / 8, SM * per), b2, sm>>>(w, x, d, y[1], rows, k); }); printf(" g%d %5.1f %s", per, v, chk()); }
        for (int per : {8, 4}) {
            double v = med([&] { q8p_t_tu_k<T, 1><<<min((rows + 7) / 8, SM * per), b2, sm>>>(w, x, d, y[1], rows, k); }); printf(" | a1g%d %5.1f %s", per, v, chk());
            v = med([&] { q8p_t_tu_k<T, 2><<<min((rows + 7) / 8, SM * per), b2, sm>>>(w, x, d, y[1], rows, k); }); printf(" a2g%d %5.1f %s", per, v, chk());
            v = med([&] { q8p_t_tu_k<T, 4><<<min((rows + 7) / 8, SM * per), b2, sm>>>(w, x, d, y[1], rows, k); }); printf(" a4g%d %5.1f %s", per, v, chk());
        }
        printf("\n"); cudaFree(w); cudaFree(x); cudaFree(d); cudaFree(y[0]); cudaFree(y[1]);
    }
}
int main() { CK(cudaMalloc(&g_fl, 32u << 20)); printf("SMs %d\n", sm_count()); run<2>(); run<3>(); run<4>(); }
