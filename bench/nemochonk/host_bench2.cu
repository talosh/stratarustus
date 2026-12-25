// Pulls with few blocks: speed alone, beside DMA, and what they cost kernels that fill the card.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <algorithm>
// B blocks; a thread keeps U loads under way
template <int U> __global__ void pull(uint4* __restrict__ d, const uint4* __restrict__ h, int n) {
    const int step = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += U * step) {
        uint4 v[U];
#pragma unroll
        for (int j = 0; j < U; ++j) if (i + j * step < n) v[j] = h[i + j * step];
#pragma unroll
        for (int j = 0; j < U; ++j) if (i + j * step < n) d[i + j * step] = v[j];
    }
}
__global__ void busy(float* x, int n) { float a = x[threadIdx.x]; for (int i = 0; i < n; ++i) a = fmaf(a, 1.0001f, 0.1f); x[threadIdx.x] = a; }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int c, char** v) {
    cudaSetDevice(atoi(v[1]));
    const size_t big = 256u << 20; const int n = 24576;   // 393 KB
    void *h, *h2; uint4 *d, *d2; float* x;
    cudaHostAlloc(&h, big, 0); cudaHostAlloc(&h2, 64 << 20, 0); memset(h, 1, big); memset(h2, 1, 64 << 20);
    cudaMalloc(&d, big); cudaMalloc(&d2, 64 << 20); cudaMalloc(&x, 1 << 20);
    cudaStream_t s, t, u; cudaStreamCreate(&s); cudaStreamCreate(&t); cudaStreamCreate(&u);
    auto go = [&](int U, int b, int th) { switch (U) { case 1: pull<1><<<b, th, 0, s>>>(d2, (uint4*) h2, n); break; case 4: pull<4><<<b, th, 0, s>>>(d2, (uint4*) h2, n); break; default: pull<8><<<b, th, 0, s>>>(d2, (uint4*) h2, n); } };
    auto load = [&] { for (int i = 0; i < 60; ++i) busy<<<2000, 256, 0, u>>>(x, 2000); };
    cudaDeviceSynchronize(); double a = now(); load(); cudaStreamSynchronize(u); a = now(); load(); cudaStreamSynchronize(u); const double base = now() - a;
    printf("busy alone %.0f us\n", base * 1e6);
    int cf[][3] = {{1, 24, 256}, {1, 8, 256}, {4, 2, 256}, {4, 4, 256}, {8, 1, 256}, {8, 2, 256}, {8, 4, 128}, {8, 4, 64}, {4, 8, 64}, {8, 1, 512}};
    for (auto& f : cf) {
        double al = 1e9, dm = 1e9;
        for (int r = 0; r < 5; ++r) { cudaDeviceSynchronize(); a = now(); go(f[0], f[1], f[2]); cudaStreamSynchronize(s); al = std::min(al, now() - a); }
        for (int r = 0; r < 3; ++r) {
            cudaDeviceSynchronize(); for (size_t o = 0; o + 786432 <= big; o += 786432) cudaMemcpyAsync((char*) d + o, (char*) h + o, 786432, cudaMemcpyHostToDevice, t);
            a = now(); while (now() - a < 0.003) {} a = now(); go(f[0], f[1], f[2]); cudaStreamSynchronize(s); dm = std::min(dm, now() - a);
        }
        cudaDeviceSynchronize(); a = now(); load(); for (int i = 0; i < 20; ++i) go(f[0], f[1], f[2]); cudaStreamSynchronize(s); double p = now() - a; cudaStreamSynchronize(u); double all = now() - a;
        printf("%d loads, %2d blocks of %3d: alone %4.0f us (%.1f GB/s), beside DMA %4.0f us, beside busy kernels %4.0f us, costs them %4.0f us each\n", f[0], f[1], f[2], al * 1e6, n * 16 / al / 1e9, dm * 1e6, p / 20 * 1e6, (all - base) / 20 * 1e6);
    }
}
