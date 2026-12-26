// products of a prompt chunk by shape: the order in which blocks run (NM57). mm_bench [T]
#include "/nvme/stratarustus-nemo/crates/wm-cuda/kernels/nemo_chunk.cu"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include "mm_new.cuh"
int main(int c, char** v) {
    const int T = c > 1 ? atoi(v[1]) : 256;
    struct Sh { int rows, k, per; const char* n; } sh[] = {{9264, 3072, 32, "gdp in"}, {3072, 768, 61, "gdp out"}, {2048, 3072, 38, "up"}, {3072, 2048, 38, "down"}, {768, 3072, 30, "lat"}, {4096, 3072, 8, "q"}, {3072, 4096, 8, "attn out"}, {640, 3072, 8, "kv"}};
    const size_t pool = (size_t) 3 << 30; uint32_t *w, *x; int* ex; float *y0, *y1;
    if (cudaMalloc(&w, pool)) return puts("no memory"), 1;
    cudaMalloc(&x, 6144 * 2 * 1024), cudaMalloc(&ex, 4096), cudaMalloc(&y0, 9264 * 4 * 1024), cudaMalloc(&y1, 9264 * 4 * 1024);
    std::vector<uint32_t> r(pool / 4); uint32_t z = 7; for (auto& a : r) z = z * 1664525u + 1013904223u, a = (z ^ z >> 13) & 0xbfffbfffu;   // finite halves below 2
    cudaMemcpy(w, r.data(), pool, cudaMemcpyHostToDevice), cudaMemcpy(x, r.data(), 6144 * 2 * 1024, cudaMemcpyHostToDevice);
    std::vector<int> e(1024, -3); cudaMemcpy(ex, e.data(), 4096, cudaMemcpyHostToDevice);
    cudaEvent_t a, b; cudaEventCreate(&a), cudaEventCreate(&b);
    double sum[8] = {};
    for (auto& s : sh) {
        const size_t words = ((size_t) (s.rows + 15) / 16 * 16 * s.k / 2 + 3) / 4 * 4; printf("%-9s %5d x %4d:", s.n, s.rows, s.k);
        for (int V = 0; V < 1 + NEW; ++V) {
            size_t at = 0; std::vector<float> ms;
            for (int i = 0; i < 25; ++i) {   // another matrix each time: the cache must not hold it
                if (at + words > pool / 4) at = 0;
                cudaEventRecord(a);
                if (V == 0) nemo_mm(w + at, x, ex, y0, s.rows, s.rows, s.k, T, -3, 1, 0); else mm_new(V, w + at, x, ex, y1, s.rows, s.rows, s.k, T, -3, 1);
                cudaEventRecord(b), cudaEventSynchronize(b); float t; cudaEventElapsedTime(&t, a, b); ms.push_back(t); at += words;
            }
            std::sort(ms.begin(), ms.end()); sum[V] += ms[12] * s.per; printf(" %7.0f us (%4.1f T/s)", ms[12] * 1000, (double) s.rows * s.k * T / ms[12] / 1e9);
            if (V) { nemo_mm(w, x, ex, y0, s.rows, s.rows, s.k, T, -3, 1, 0), mm_new(V, w, x, ex, y1, s.rows, s.rows, s.k, T, -3, 1); std::vector<uint32_t> p((size_t) s.rows * T), q(p.size()); cudaMemcpy(p.data(), y0, p.size() * 4, cudaMemcpyDeviceToHost), cudaMemcpy(q.data(), y1, q.size() * 4, cudaMemcpyDeviceToHost); printf("%s", p == q ? "" : " DIFFERS"); }
        }
        puts("");
    }
    printf("a chunk's %d rows, all matrices: ", T); for (int V = 0; V < 1 + NEW; ++V) printf(" %.1f ms", sum[V]); printf("; %s\n", cudaGetErrorString(cudaGetLastError()));
}
