// Mean clock of the card between two points of a stream: cards at their power limit (RTX 4000: 125 W) change it all the time, so compare kernels by cycles, not only by time.
#pragma once
#include <cuda_runtime.h>
#include <vector>
__global__ void cyc_k(long long* o) {
    int id; long long g;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
    const long long c = clock64();
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g));
    if (threadIdx.x == 0) o[2 * id] = c, o[2 * id + 1] = g;
    for (const long long t = clock64(); clock64() - t < 4000;) {}   // long enough that every SM gets a block
}
struct Cyc {
    long long* d; int sms;
    Cyc() { cudaDeviceProp p; int g; cudaGetDevice(&g), cudaGetDeviceProperties(&p, g), sms = p.multiProcessorCount, cudaMalloc(&d, 2 * 2 * 256 * 8), cudaMemset(d, 0, 2 * 2 * 256 * 8); }
    void at(int i, cudaStream_t s) { cyc_k<<<sms * 2, 1024, 0, s>>>(d + i * 512); }
    double ghz() {   // call when the stream is empty
        std::vector<long long> h(1024); cudaMemcpy(h.data(), d, 1024 * 8, cudaMemcpyDeviceToHost); double c = 0, t = 0;
        for (int i = 0; i < 256; ++i) if (h[2 * i] && h[512 + 2 * i]) c += h[512 + 2 * i] - h[2 * i], t += h[512 + 2 * i + 1] - h[2 * i + 1];
        return t > 0 ? c / t : 0;
    }
};
