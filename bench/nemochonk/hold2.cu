// Can a kernel start while each SM holds a block of another one that waits? By the shared memory both ask for.
#include <cstdio>
#include <cstdint>
#include <chrono>
#include <thread>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); return 1; } } while (0)
template <int KB>
__global__ void __launch_bounds__(256) probe_k(int* sink, int n) {
    __shared__ uint32_t sh[KB ? KB * 256 : 1];
    if (KB) { for (int i = threadIdx.x; i < KB * 256; i += 256) sh[i] = i + n; }
    __syncthreads();
    if (n == -5) sink[threadIdx.x] = sh[(threadIdx.x * 7) % (KB ? KB * 256 : 1)];
}

template <int T, int BYTES>
__global__ void __launch_bounds__(T) wait_k(const volatile int* go, int* sink) {
    __shared__ uint32_t sh[BYTES / 4];
    if (*go == 77) sink[1] = sh[threadIdx.x % (BYTES / 4)];
    const long long t0 = clock64();
    while (*go == 0 && clock64() - t0 < 1800000000ll) ;
}
cudaStream_t a, b; int *go, *sink;
template <int T, int BYTES, int P>
double run(int blocks, int probes) {
    cudaDeviceSynchronize();
    *(volatile int*) go = 0;
    wait_k<T, BYTES><<<blocks, T, 0, a>>>(go, sink);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    const auto t0 = std::chrono::steady_clock::now();
    probe_k<P><<<probes, 256, 0, b>>>(sink, 3);
    double ms = 0; bool done = false;
    while (ms < 25 && !done) { done = cudaStreamQuery(b) == cudaSuccess; ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }
    *(volatile int*) go = 1;
    cudaStreamSynchronize(a); cudaStreamSynchronize(b);
    return done ? ms : -1;
}
template <int T, int BYTES> void size(int sms) { printf(" %d:%s", BYTES, run<T, BYTES, 12>(sms, 1) < 0 ? "stuck" : "ok"); }
template <int T> void sizes(int sms) {
    printf("waiting blocks of %3d threads on every SM, by their bytes of shared memory, a 12 KB kernel behind:", T);
    size<T, 1024>(sms); size<T, 2048>(sms); size<T, 3072>(sms); size<T, 3328>(sms); size<T, 3584>(sms); size<T, 4096>(sms); size<T, 4352>(sms); size<T, 5120>(sms); size<T, 6144>(sms); size<T, 8192>(sms); size<T, 8448>(sms); size<T, 10240>(sms); size<T, 11264>(sms); size<T, 12288>(sms); size<T, 16384>(sms); size<T, 16640>(sms);
    printf("\n");
}
int main() {
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    const int sms = p.multiProcessorCount;
    printf("%s, %d SMs, at most %d KB shared a block\n", p.name, sms, (int) (p.sharedMemPerBlock >> 10));
    CK(cudaStreamCreate(&a)); CK(cudaStreamCreateWithPriority(&b, 0, -1));
    CK(cudaHostAlloc((void**) &go, 64, cudaHostAllocMapped));
    CK(cudaMalloc((void**) &sink, 4096));
    *go = 1;
    run<128, 1024, 12>(1, 1);
    printf("small waiting blocks, a 12 KB kernel behind stuck from:");
    for (int n = sms / 4; n <= sms; ++n) if (run<128, 1024, 12>(n, 1) < 0) { printf(" %d blocks", n); break; }
    printf("\n   ms for 4000 blocks of 12 KB by waiting blocks:");
    for (int n : {0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32}) if (n < sms) printf(" %d: %.2f", n, n ? run<128, 1024, 12>(n, 4000) : run<128, 1024, 12>(1, 4000));
    printf("\n");
    sizes<96>(sms); sizes<128>(sms); sizes<256>(sms); sizes<384>(sms);
    return 0;
}
