// what a window's routing costs: launches one after the other, alone and beside a big 8-bit product on another stream. Built with nemo.cu and nemo_chunk.cu.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <chrono>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
extern "C" {
int nemo_route(const float*, const float*, int*, float*, int, void*);
int nemo_routes(const float*, const float*, int*, float*, int, const float*, const int*, const int*, int*, int*, int*, float*, float*, int*, void*);
int nemo_mul8(const uint32_t*, const uint8_t*, float*, int, uint32_t, int, const uint32_t*, const uint8_t*, float*, int, uint32_t, int, uint32_t*, int, int, void*);
int wm_cc() { int d, a, b; cudaGetDevice(&d); cudaDeviceGetAttribute(&a, cudaDevAttrComputeCapabilityMajor, d); cudaDeviceGetAttribute(&b, cudaDevAttrComputeCapabilityMinor, d); return a * 10 + b; }
}
template <class T> T* dev(size_t n, bool rnd = false) {
    T* p; cudaMalloc(&p, n * sizeof(T)); std::vector<T> v(n);
    for (auto& x : v) x = rnd ? (T) (8.0 * rand() / RAND_MAX - 4.0) : T(0);
    cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice); return p;
}
template <class T> T* host(size_t n) { T* p; cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocMapped); for (size_t i = 0; i < n; ++i) p[i] = T(0); return p; }
int main() {
    const int LAYERS = 28; const size_t BIG = (size_t) 9264 * 3072;
    cudaStream_t a, b; cudaStreamCreateWithPriority(&a, 0, -1); cudaStreamCreateWithPriority(&b, 0, 0);
    float *lg = dev<float>(16 * 512 * LAYERS, true), *bias = dev<float>(512 * LAYERS, false), *w = dev<float>(160), *lat = dev<float>(16 * 768), *y = dev<float>(9264 * 16);
    int *ids = dev<int>(160), *slot = dev<int>(320), *done = dev<int>(1), *step = dev<int>(4), *table = host<int>(512), *ids_h = host<int>(160), *flag = host<int>(1);
    float *w_h = host<float>(160), *lat_h = host<float>(16 * 768);
    int* table_d = dev<int>(512);
    std::vector<int> tv(512); for (int i = 0; i < 512; ++i) table[i] = tv[i] = i % 11 == 0 ? (i | ~0xffff) : (i | (i + 600) << 16);
    cudaMemcpy(table_d, tv.data(), 2048, cudaMemcpyHostToDevice);
    uint32_t* m = dev<uint32_t>(BIG / 4 * 2); uint8_t* sc = dev<uint8_t>(BIG / 16 * 2); uint32_t* p = dev<uint32_t>(16 * 3072);
    auto now = [] { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    for (int beside = 0; beside < 2; ++beside)
        for (int rows : {1, 3, 16})
            for (int kind = 0; kind < 4; ++kind) {
                std::vector<double> v;
                for (int r = 0; r < 60; ++r) {
                    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
                    if (beside) for (int i = 0; i < 6; ++i) nemo_mul8(m + (i % 2) * BIG / 4, sc, y, 9264, 100, 1, nullptr, nullptr, nullptr, 0, 0, 0, p, 3072, 3, a);
                    cudaEventRecord(e0, b);
                    const int N = beside ? 4 : 20;
                    for (int i = 0; i < N; ++i) {
                        const float* l = lg + (size_t) (i % LAYERS) * 16 * 512, *bi = bias + (i % LAYERS) * 512;
                        if (kind == 0) nemo_route(l, bi, ids, w, rows, b);
                        else nemo_routes(l, bi, ids, w, rows, lat, step, kind == 1 ? table_d : table, slot, done, kind == 3 ? ids_h : nullptr, w_h, lat_h, flag, b);
                    }
                    cudaEventRecord(e1, b); cudaStreamSynchronize(b); cudaStreamSynchronize(a);
                    float ms; cudaEventElapsedTime(&ms, e0, e1); v.push_back(ms * 1e3 / N); cudaEventDestroy(e0); cudaEventDestroy(e1);
                }
                std::sort(v.begin(), v.end());
                const char* K[] = {"routing only", "+ places from VRAM, jobs", "+ places from the host", "+ tells the host"};
                printf("%-22s %2d rows  %-26s %6.1f us\n", beside ? "beside the big matrix" : "alone", rows, K[kind], v[v.size() / 2]);
            }
}
