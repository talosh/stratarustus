// NM115: what threads that wait for a word in host memory cost the kernels beside them. A captured graph of 24 small kernels in a chain (as a window's), timed while P threads of another stream ask for
// 16 bytes of page-locked memory each, again and again, with NAP ns between two questions.
#include <cstdio>
#include <cstdint>
#include <chrono>
#include <vector>
#include <string>
#include <algorithm>
#include <cuda_runtime.h>
__device__ __forceinline__ int4 xload4(const void* p) {
    int4 v;
    __asm__ volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
// a block a row, one thread a warp asks (`each`: how many of the 12 warps)
template <int NAP>
__global__ void __launch_bounds__(384) wait_k(const int4* rx, int mark, int each, int* asked) {
    int n = 0;
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 31 && w < each) {
        const int4* p = rx + blockIdx.x * 384 + threadIdx.x;
        const long long t0 = clock64();
        while (xload4(p).x != mark && clock64() - t0 < 3600000000ll) {
            ++n;
            if (NAP) __nanosleep(NAP);
        }
        atomicAdd(asked, n);
    }
}
__global__ void __launch_bounds__(256) small_k(float* x, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = x[i] * 0.5f + 1.f;
}
template <int NAP> void run(cudaGraphExec_t g, cudaStream_t s, cudaStream_t aside, int4* rx, int* asked, int rows, int each, double base) {
    static int mark = 0;
    std::vector<double> v;
    cudaMemset(asked, 0, 4);
    double span = 0;
    for (int rep = 0; rep < 40; ++rep) {
        ++mark;
        if (rows) wait_k<NAP><<<rows, 384, 0, aside>>>(rx, mark, each, asked);
        const auto w0 = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - w0 < std::chrono::microseconds(60)) ;
        for (int i = 0; i < 5; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            cudaGraphLaunch(g, s); cudaStreamSynchronize(s);
            v.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        for (int i = 0; i < 384 * 16; ++i) ((volatile int4*) rx)[i].x = mark;
        cudaStreamSynchronize(aside);
        span += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - w0).count();
    }
    std::sort(v.begin(), v.end());
    int n = 0; cudaMemcpy(&n, asked, 4, cudaMemcpyDeviceToHost);
    const double m = v[v.size() / 2];
    printf("  %4d threads ask, nap %4d ns: chain %7.1f us (median; 10-90 %%: %6.1f - %6.1f)%s, %6.1f M questions/s\n", rows * each, NAP, m, v[v.size() / 10], v[v.size() * 9 / 10],
           base > 0 ? (std::string(", +") + std::to_string((m / base - 1) * 100).substr(0, 5) + " %").c_str() : "", n / span);
    if (base == 0) (void) 0;
}
int main() {
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); printf("%s\n", p.name);
    cudaStream_t s, aside; cudaStreamCreate(&s); cudaStreamCreate(&aside);
    int4* rx; cudaHostAlloc((void**) &rx, 384 * 16 * 16, cudaHostAllocMapped); for (int i = 0; i < 384 * 16; ++i) rx[i] = make_int4(0, 0, 0, 0);
    int* asked; cudaMalloc((void**) &asked, 4);
    float* x; const int N = 256 * 24; cudaMalloc((void**) &x, N * 4); cudaMemset(x, 0, N * 4);
    cudaGraph_t gr; cudaGraphExec_t g;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed);
    for (int i = 0; i < 24; ++i) small_k<<<24, 256, 0, s>>>(x, N);
    cudaStreamEndCapture(s, &gr); cudaGraphInstantiate(&g, gr, 0);
    for (int i = 0; i < 20; ++i) cudaGraphLaunch(g, s);
    cudaStreamSynchronize(s);
    // base: nobody asks
    std::vector<double> v;
    for (int i = 0; i < 200; ++i) { const auto t0 = std::chrono::steady_clock::now(); cudaGraphLaunch(g, s); cudaStreamSynchronize(s); v.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()); }
    std::sort(v.begin(), v.end()); const double base = v[100];
    printf("  nobody asks: chain of 24 kernels %.1f us (median; 10-90 %%: %.1f - %.1f)\n", base, v[20], v[180]);
    for (int turn = 0; turn < 2; ++turn) {
        run<0>(g, s, aside, rx, asked, 1, 12, base); run<0>(g, s, aside, rx, asked, 3, 12, base); run<0>(g, s, aside, rx, asked, 5, 12, base); run<0>(g, s, aside, rx, asked, 8, 12, base); run<0>(g, s, aside, rx, asked, 16, 12, base);
        run<0>(g, s, aside, rx, asked, 3, 1, base); run<0>(g, s, aside, rx, asked, 16, 1, base);
        run<500>(g, s, aside, rx, asked, 3, 12, base); run<500>(g, s, aside, rx, asked, 16, 12, base); run<2000>(g, s, aside, rx, asked, 16, 12, base);
    }
    return 0;
}
