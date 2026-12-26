// NM80: the matrices of a chunk by the shape of a block: mmd_bench ROWS
// build: nvcc -O3 -std=c++17 -arch=sm_75 -o mmd_bench mmd_bench.cu
#include "../../crates/wm-cuda/kernels/nemo_chunk.cu"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
extern "C" int nemo_amerge(const float*, float*, uint32_t*, int, int, int, void*) { return 0; }
#define KINDS 6
// R groups of 32 rows by A groups of 64 activation rows a block, a warp each
template <int R, int A>
static void god(const uint32_t* w, const uint32_t* xh, const int* ex, float* y, int ldy, int rows, int k, int t, int wex, int round) {
    mm_k<R, A><<<dim3(blocks(t, 64 * A), blocks(rows, 32 * R)), 32 * R * A>>>((const uint4*) w, (const uint4*) xh, ex, y, ldy, rows, k, t, wex, round);
}
static void run(int V, const uint32_t* w, const uint32_t* x4, const int* ex, float* y, int rows, int k, int t) {
    if (V == 0) nemo_mm(w, x4, ex, y, rows, rows, k, t, -3, 1, 0);
    if (V == 1) god<4, 2>(w, x4, ex, y, rows, rows, k, t, -3, 1);
    if (V == 2) god<8, 1>(w, x4, ex, y, rows, rows, k, t, -3, 1);
    if (V == 3) god<4, 1>(w, x4, ex, y, rows, rows, k, t, -3, 1);
    if (V == 4) god<2, 2>(w, x4, ex, y, rows, rows, k, t, -3, 1);
    if (V == 5) god<2, 1>(w, x4, ex, y, rows, rows, k, t, -3, 1);
}
int main(int c, char** v) {
    const int T = c > 1 ? atoi(v[1]) : 1024;
    struct Sh { int rows, k, per; const char* n; } sh[] = {{9264, 3072, 32, "gdp in"}, {3072, 768, 61, "gdp out"}, {2048, 3072, 38, "up"}, {3072, 2048, 38, "down"}, {768, 3072, 30, "lat"}, {4096, 3072, 9, "q"}, {3072, 4096, 17, "attn out"}, {640, 3072, 9, "kv"}};
    const size_t pool = (size_t) 3 << 30; uint32_t *w, *x4; int* ex; float *y0, *y1;
    if (cudaMalloc(&w, pool)) return puts("no memory"), 1;
    cudaMalloc(&x4, 6144 * 2 * 1024), cudaMalloc(&ex, 4096), cudaMalloc(&y0, 9264 * 4 * 1024), cudaMalloc(&y1, 9264 * 4 * 1024);
    std::vector<uint32_t> r(pool / 4); uint32_t z = 7; for (auto& a : r) z = z * 1664525u + 1013904223u, a = (z ^ z >> 13) & 0xbfffbfffu;   // finite halves below 2
    cudaMemcpy(w, r.data(), pool, cudaMemcpyHostToDevice);
    std::vector<int> e(1024, -3); cudaMemcpy(ex, e.data(), 4096, cudaMemcpyHostToDevice);
    cudaEvent_t a, b; cudaEventCreate(&a), cudaEventCreate(&b);
    double sum[8] = {};
    for (auto& s : sh) {
        std::vector<uint32_t> h((size_t) T * s.k / 2);
        for (size_t i = 0; i < h.size(); ++i) h[i] = r[i + 12345];
        cudaMemcpy(x4, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        const size_t words = ((size_t) (s.rows + 15) / 16 * 16 * s.k / 2 + 3) / 4 * 4; printf("%-9s %5d x %4d:", s.n, s.rows, s.k);
        for (int V = 0; V < KINDS; ++V) {
            size_t at = 0; std::vector<float> ms;
            for (int i = 0; i < 25; ++i) {   // another matrix each time: the cache must not hold it
                if (at + words > pool / 4) at = 0;
                cudaEventRecord(a), run(V, w + at, x4, ex, V ? y1 : y0, s.rows, s.k, T), cudaEventRecord(b), cudaEventSynchronize(b);
                float t; cudaEventElapsedTime(&t, a, b); ms.push_back(t); at += words;
            }
            std::sort(ms.begin(), ms.end()); sum[V] += ms[12] * s.per; printf(" %6.0f us (%4.1f)", ms[12] * 1000, (double) s.rows * s.k * T / ms[12] / 1e9);
            if (V) {
                run(0, w, x4, ex, y0, s.rows, s.k, T), run(V, w, x4, ex, y1, s.rows, s.k, T);
                std::vector<uint32_t> p((size_t) s.rows * T), q(p.size()); cudaMemcpy(p.data(), y0, p.size() * 4, cudaMemcpyDeviceToHost), cudaMemcpy(q.data(), y1, p.size() * 4, cudaMemcpyDeviceToHost);
                size_t off = 0; for (size_t i = 0; i < p.size(); ++i) off += p[i] != q[i]; if (off) printf(" %zu OFF", off);
            }
        }
        puts("");
    }
    printf("%d rows, all matrices:", T); for (int V = 0; V < KINDS; ++V) printf(" %.1f ms", sum[V]); printf("; %s\n", cudaGetErrorString(cudaGetLastError()));
}
