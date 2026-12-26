// NM86: products beside a kernel that reads from host memory, by that kernel's shape: fetch_bench ROWS_OF_MATRIX K
#include "../../crates/wm-cuda/kernels/nemo_chunk.cu"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <atomic>
#include <thread>
extern "C" int nemo_amerge(const float*, float*, uint32_t*, int, int, int, void*) { return 0; }
// threads of a block take 16 bytes each, U loads in flight a thread
template <int U>
__global__ void get_k(uint4* __restrict__ d, const uint4* __restrict__ h, int n) {
    const int per = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += per * U) {
        uint4 v[U];
#pragma unroll
        for (int j = 0; j < U; ++j) if (i + j * per < n) v[j] = h[i + j * per];
#pragma unroll
        for (int j = 0; j < U; ++j) if (i + j * per < n) d[i + j * per] = v[j];
    }
}
// one block that fills an SM: only the first G groups of 32 threads load, W words of 4 each at a time
template <int U, class T>
__global__ void get1_k(T* __restrict__ d, const T* __restrict__ h, int n, int groups) {
    const int per = groups * 32, l = threadIdx.x;
    if (l < per) for (int i = l; i < n; i += per * U) {
        T v[U];
#pragma unroll
        for (int j = 0; j < U; ++j) if (i + j * per < n) v[j] = h[i + j * per];
#pragma unroll
        for (int j = 0; j < U; ++j) if (i + j * per < n) d[i + j * per] = v[j];
    }
    __syncthreads();
}
int main(int c, char** v) {
    const int rows = c > 1 ? atoi(v[1]) : 3072, k = c > 2 ? atoi(v[2]) : 768, T = 1024;
    const size_t MB = 1 << 20, HB = 12 * MB, words = ((size_t) rows * k / 2 + 3) / 4 * 4, pool = (size_t) 1 << 30;
    uint32_t *w, *x4; int* ex; float* y; uint4 *host, *dev;
    cudaMalloc(&w, pool), cudaMalloc(&x4, 6144 * 2 * 1024), cudaMalloc(&ex, 4096), cudaMalloc(&y, 9264 * 4 * 1024), cudaMallocHost(&host, HB), cudaMalloc(&dev, HB);
    std::vector<uint32_t> r(pool / 4); uint32_t z = 7; for (auto& a : r) z = z * 1664525u + 1013904223u, a = (z ^ z >> 13) & 0xbfffbfffu;
    cudaMemcpy(w, r.data(), pool, cudaMemcpyHostToDevice), cudaMemcpy(x4, r.data(), (size_t) T * k * 2, cudaMemcpyHostToDevice); memset(host, 1, HB);
    std::vector<int> e(1024, -3); cudaMemcpy(ex, e.data(), 4096, cudaMemcpyHostToDevice);
    cudaStream_t fs, ps; cudaStreamCreate(&fs), cudaStreamCreate(&ps);
    struct Sh { int blocks, threads, u; } sh[] = {{0, 0, 0}, {8, 256, 1}, {1, 1024, 2}, {1, 0, 99}, {1, 8, 101}, {1, 8, 102}, {1, 8, 104}, {1, 16, 101}, {1, 16, 102}, {1, 4, 104}, {1, 4, 108}, {1, 16, 201}, {1, 16, 202}, {1, 32, 201}, {1, 32, 202}};
    for (auto& s : sh) {
        cudaEvent_t f0, f1; cudaEventCreate(&f0), cudaEventCreate(&f1);
        auto go = [&] {
            if (s.u == 1) get_k<1><<<s.blocks, s.threads, 0, fs>>>(dev, host, HB / 16);
            if (s.u == 2) get_k<2><<<s.blocks, s.threads, 0, fs>>>(dev, host, HB / 16);
            if (s.u == 99) cudaMemcpyAsync(dev, host, HB, cudaMemcpyHostToDevice, fs);
#define G1(U) if (s.u == 100 + U) get1_k<U, uint4><<<1, 1024, 0, fs>>>(dev, host, HB / 16, s.threads);
#define G2(U) if (s.u == 200 + U) get1_k<U, uint2><<<1, 1024, 0, fs>>>((uint2*) dev, (const uint2*) host, HB / 8, s.threads);
            G1(1) G1(2) G1(4) G1(8) G2(1) G2(2)
            if (s.u == 4) get_k<4><<<s.blocks, s.threads, 0, fs>>>(dev, host, HB / 16);
        };
        float alone = 0;
        if (s.blocks) { go(); cudaStreamSynchronize(fs); cudaEventRecord(f0, fs); for (int i = 0; i < 8; ++i) go(); cudaEventRecord(f1, fs); cudaEventSynchronize(f1); cudaEventElapsedTime(&alone, f0, f1); }
        // 60 products while fetches run without a pause
        std::vector<cudaEvent_t> ev(61); for (auto& a : ev) cudaEventCreate(&a);
        cudaStreamSynchronize(ps);
        if (s.blocks) { cudaEventRecord(f0, fs); for (int i = 0; i < 40; ++i) go(); cudaEventRecord(f1, fs); }
        size_t at = 0; cudaEventRecord(ev[0], ps);
        for (int i = 0; i < 60; ++i) { if (at + words > pool / 4) at = 0; nemo_mm(w + at, x4, ex, y, rows, rows, k, T, -3, 1, ps); at += words; cudaEventRecord(ev[i + 1], ps); }
        cudaEventSynchronize(ev[60]); const bool still = s.blocks && cudaEventQuery(f1) == cudaErrorNotReady;
        std::vector<float> ms; for (int i = 5; i < 60; ++i) { float t; cudaEventElapsedTime(&t, ev[i], ev[i + 1]); ms.push_back(t * 1000); }
        float beside = 0; if (s.blocks) cudaEventSynchronize(f1), cudaEventElapsedTime(&beside, f0, f1);
        std::sort(ms.begin(), ms.end()); float sum = 0; for (float x : ms) sum += x;
        printf("fetch by %d x %4d threads, %d loads each: alone %4.2f GB/s, beside products %4.2f; a product %5.0f us (median %5.0f, slowest %5.0f)%s; %s\n", s.blocks, s.threads, s.u, alone ? 8 * HB / alone / 1e6 : 0, beside ? 40 * HB / beside / 1e6 : 0,
               sum / ms.size(), ms[ms.size() / 2], ms.back(), s.blocks && !still ? " (fetches ended first)" : "", cudaGetErrorString(cudaGetLastError()));
    }
}
