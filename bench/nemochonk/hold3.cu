// Is it the ballast? A: 48 waiting blocks (no shared memory) + 16 more; then on another stream a kernel of 24 blocks that each need a whole SM; then on a third a plain kernel. Which of them get through?
#include <cstdio>
#include <cstdint>
#include <chrono>
#include <thread>
#include <cuda_runtime.h>
__global__ void __launch_bounds__(128) none_k(const volatile int* go) { const long long t0 = clock64(); while (*go == 0 && clock64() - t0 < 1800000000ll) ; }
__global__ void __launch_bounds__(96) few_k(const volatile int* go, int* sink) {
    __shared__ uint32_t sh[4];
    if (*go == 77) sink[1] = sh[threadIdx.x % 4];
    const long long t0 = clock64();
    while (*go == 0 && clock64() - t0 < 1800000000ll) ;
}
__global__ void __launch_bounds__(1024) whole_k(int* sink, long long cycles) {
    __shared__ uint32_t sh[33 * 256];
    if (cycles < 0) sink[threadIdx.x] = sh[threadIdx.x];
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) ;
}
template <int KB>
__global__ void __launch_bounds__(256) plain_k(int* sink, int n) {
    __shared__ uint32_t sh[KB ? KB * 256 : 1];
    for (int i = threadIdx.x; i < (KB ? KB * 256 : 1); i += 256) sh[i] = i + n;
    __syncthreads();
    if (n == -5) sink[threadIdx.x] = sh[0];
}
cudaStream_t s[5]; int *go, *sink;
double until(cudaStream_t x, double most) {
    const auto t0 = std::chrono::steady_clock::now();
    double ms = 0; bool done = false;
    while (ms < most && !done) { done = cudaStreamQuery(x) == cudaSuccess; ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }
    return done ? ms : -1;
}
template <int KB> void one(const char* what, int none, int few, int whole, bool early) {
    cudaDeviceSynchronize(); *(volatile int*) go = 0;
    if (early && whole) whole_k<<<whole, 1024, 0, s[2]>>>(sink, 90000000ll), std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (none) none_k<<<none, 128, 0, s[0]>>>(go);
    if (few) few_k<<<few, 96, 0, s[1]>>>(go, sink);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    if (!early && whole) whole_k<<<whole, 1024, 0, s[2]>>>(sink, 90000000ll), std::this_thread::sleep_for(std::chrono::milliseconds(1));
    plain_k<KB><<<500, 256, 0, s[3]>>>(sink, 3);
    const double a = until(s[3], 25);
    *(volatile int*) go = 1;
    cudaDeviceSynchronize();
    printf("%-46s waiting blocks %2d + %2d, whole SMs %2d, then a kernel of %2d KB: %s\n", what, none, few, whole, KB, a < 0 ? "STUCK" : "through");
}
int main() {
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); const int n = p.multiProcessorCount;
    printf("%s, %d SMs\n", p.name, n);
    for (auto& x : s) cudaStreamCreate(&x);
    cudaHostAlloc((void**) &go, 64, cudaHostAllocMapped); cudaMalloc((void**) &sink, 1 << 16); *go = 1;
    one<1>("no ballast", n, 0, 0, false); one<12>("no ballast", n, 0, 0, false); one<12>("no ballast", 48, 16, 0, false); one<1>("no ballast", 48, 16, 0, false);
    const int w = n / 3;
    one<1>("ballast there first", n - w, 0, w, true); one<12>("ballast there first", n - w, 0, w, true); one<1>("ballast there first", n - w, 16, w, true); one<12>("ballast there first", n - w, 16, w, true);
    one<1>("ballast comes later", n - w, 0, w, false); one<12>("ballast comes later", n - w, 0, w, false); one<1>("ballast comes later", n - w, 16, w, false); one<12>("ballast comes later", n - w, 16, w, false); one<1>("ballast comes later", 18, 0, w, false); one<1>("ballast comes later", 18, 6, w, false);
    return 0;
}
