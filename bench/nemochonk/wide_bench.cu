// 8-bit main matrices by rows of a window (NM50): the engine's kernel (four rows, or three of 6144, a read) against `nemo_matvec8w` (up to 16 a read). Each launch another matrix.
// wide_bench [rounds]; build: nvcc -O3 -arch=sm_75 wide_bench.cu ../../crates/wm-cuda/kernels/nemo_chunk.cu -o wide_bench
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
extern "C" int nemo_matvec8(const uint32_t*, const uint8_t*, const float*, float*, int, int, int, uint32_t, int, void*);
extern "C" int nemo_matvec8w(const uint32_t*, const uint8_t*, const float*, float*, int, int, int, uint32_t, int, uint32_t*, void*);
int main(int c, char** v) {
    const int rounds = c > 1 ? atoi(v[1]) : 5;
    // a card's shares, and how many a window has (tv_bench8)
    struct Sh { int rows, k, per; const char* n; } sh[] = {{9264, 3072, 32, "gdp in"}, {3072, 768, 61, "gdp out"}, {2048, 3072, 38, "up"}, {3072, 2048, 38, "down"}, {768, 3072, 30, "lat down"}, {512, 3072, 30, "router"}, {6144, 3072, 3, "up 6144"}, {3072, 6144, 3, "down 6144"}};
    const size_t pool = (size_t) 1500 << 20;
    char* w; float *x, *y; uint32_t* tmp;
    if (cudaMalloc(&w, pool)) return puts("no memory"), 1;
    cudaMalloc(&x, 6144 * 64), cudaMalloc(&y, 9264 * 64), cudaMalloc(&tmp, 6144 * 64);
    std::vector<uint32_t> r(pool / 4); uint32_t z = 1;
    for (auto& a : r) z = z * 1664525u + 1013904223u, a = z ^ z >> 13;
    cudaMemcpy(w, r.data(), pool, cudaMemcpyHostToDevice);
    std::vector<float> h(6144 * 16); for (auto& a : h) z = z * 1664525u + 1013904223u, a = (float) (int) z / 2147483648.f * (1 << (z >> 5 & 3));
    cudaMemcpy(x, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    cudaEvent_t a, b; cudaEventCreate(&a), cudaEventCreate(&b);
    printf("us a product "); for (auto& s : sh) printf("| %-14s", s.n); puts("| ms a window");
    for (int T : {1, 2, 3, 4, 6, 8, 12, 16}) for (int wide = 0; wide < 2; ++wide) {
        double sum = 0; printf("%2d rows %s ", T, wide ? "wide" : "now ");
        for (auto& s : sh) {
            const size_t wb = (size_t) s.rows * s.k, bytes = (wb * 17 / 16 + 4095) / 4096 * 4096; size_t at = 0; std::vector<float> ms;
            std::vector<float> o[2]; for (int i = 0; i < 2; ++i) {   // the same bits?
                cudaMemset(y, 0, 9264 * 64);
                const int e = i ? nemo_matvec8w((uint32_t*) w, (uint8_t*) w + wb, x, y, s.rows, s.k, T, 100u << 23, 1, tmp, 0) : nemo_matvec8((uint32_t*) w, (uint8_t*) w + wb, x, y, s.rows, s.k, T, 100u << 23, 1, 0);
                o[i].resize((size_t) s.rows * T); cudaMemcpy(o[i].data(), y, o[i].size() * 4, cudaMemcpyDeviceToHost); if (e) printf("error %d ", e);
            }
            const bool same = !memcmp(o[0].data(), o[1].data(), o[0].size() * 4);
            const int rep = std::max<int>(4, std::min<size_t>(40, pool / bytes));
            for (int k = -1; k < rounds; ++k) {
                cudaEventRecord(a);
                for (int i = 0; i < rep; ++i) {
                    if (at + bytes > pool) at = 0;
                    const char* m = w + at; at += bytes;
                    wide ? nemo_matvec8w((uint32_t*) m, (uint8_t*) m + wb, x, y, s.rows, s.k, T, 100u << 23, 1, tmp, 0) : nemo_matvec8((uint32_t*) m, (uint8_t*) m + wb, x, y, s.rows, s.k, T, 100u << 23, 1, 0);
                }
                cudaEventRecord(b), cudaEventSynchronize(b); float t; cudaEventElapsedTime(&t, a, b); if (k >= 0) ms.push_back(t * 1e3f / rep);
            }
            std::sort(ms.begin(), ms.end()); sum += ms[ms.size() / 2] * s.per / 1e3; printf("| %6.1f %-7s", ms[ms.size() / 2], same ? "" : "DIFFERS");
        }
        printf("| %.2f\n", sum);
    }
    printf("last error %d\n", (int) cudaGetLastError());
}
