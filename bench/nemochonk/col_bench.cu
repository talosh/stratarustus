// A card reads scattered columns (408 bytes: 768 4-bit codes + 24 scales) of experts' second matrices from page-locked RAM. How fast, and what do kernels that fill the card lose?
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <algorithm>
#include <random>
// a block per run of columns; 26 threads of 16 bytes a column (408 -> 416), C columns under way in a block
template <int C> __global__ void cols(const unsigned char* __restrict__ h, const unsigned* __restrict__ at, unsigned char* __restrict__ o, int n) {
    const int c = threadIdx.x / 26, j = threadIdx.x % 26;
    for (int i = blockIdx.x * C + c; i < n; i += gridDim.x * C) {
        const uint4 v = *(const uint4*) (h + (size_t) at[i] * 416 + 16 * j);
        *(uint4*) (o + (size_t) i * 416 + 16 * j) = v;
    }
}
template <int C> __global__ void cols2(const unsigned char* __restrict__ h, const unsigned* __restrict__ at, unsigned char* __restrict__ o, int n) {   // two columns a thread under way
    const int c = threadIdx.x / 26, j = threadIdx.x % 26, st = gridDim.x * C;
    for (int i = blockIdx.x * C + c; i < n; i += 2 * st) {
        const uint4 v = *(const uint4*) (h + (size_t) at[i] * 416 + 16 * j); uint4 w = v; if (i + st < n) w = *(const uint4*) (h + (size_t) at[i + st] * 416 + 16 * j);
        *(uint4*) (o + (size_t) i * 416 + 16 * j) = v; if (i + st < n) *(uint4*) (o + (size_t) (i + st) * 416 + 16 * j) = w;
    }
}
__global__ void stream(const float4* __restrict__ w, float* o, int n) { float s = 0; for (int i = blockIdx.x * 128 + threadIdx.x; i < n; i += gridDim.x * 128) { const float4 v = w[i]; s += v.x + v.y * v.z + v.w; } o[threadIdx.x] = s; }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int c, char** v) {
    cudaSetDevice(atoi(v[1])); const size_t big = (size_t) 2 << 30; void* h; cudaHostAlloc(&h, big, 0); memset(h, 3, big);
    std::mt19937 g(1); unsigned char *o, *d; unsigned* at; float *vr, *so; const int nv = 7 << 20 >> 4;   // a trunk matrix of 7 MB
    cudaMalloc(&o, 64 << 20); cudaMalloc(&d, 256 << 20); cudaMalloc(&at, 1 << 20); cudaMalloc(&vr, 1 << 30); cudaMalloc(&so, 4096);
    cudaStream_t s, t, u; cudaStreamCreate(&s); cudaStreamCreate(&t); cudaStreamCreate(&u);
    auto mk = [&](int ex, int per) { std::vector<unsigned> a; for (int e = 0; e < ex; ++e) { const unsigned b = (g() % (unsigned) (big / 416 / 2048 - 1)) * 2048; std::vector<unsigned> p(2048); for (int i = 0; i < 2048; ++i) p[i] = b + i; std::shuffle(p.begin(), p.end(), g); std::sort(p.begin(), p.begin() + per); a.insert(a.end(), p.begin(), p.begin() + per); } cudaMemcpy(at, a.data(), a.size() * 4, cudaMemcpyHostToDevice); return (int) a.size(); };
    auto load = [&] { for (int i = 0; i < 300; ++i) stream<<<288, 128, 0, u>>>((const float4*) vr + (size_t) (i % 40) * nv, so, nv); };
    cudaDeviceSynchronize(); load(); cudaStreamSynchronize(u); double a = now(); load(); cudaStreamSynchronize(u); const double base = now() - a;
    printf("300 trunk matrices alone %.0f us\n", base * 1e6);
    for (int ex : {1, 3, 6}) for (int per : {330, 500}) {
        double r[6] = {1e9, 1e9, 1e9, 1e9, 1e9, 1e9}; int n = 0;
        for (int k = 0; k < 6; ++k) {
            auto run = [&](int w) { n = mk(ex, per); cudaDeviceSynchronize(); a = now();
                if (w == 0) cols<4><<<std::min(n / 4, 144), 104, 0, s>>>((unsigned char*) h, at, o, n); else if (w == 1) cols<4><<<std::min(n / 4, 576), 104, 0, s>>>((unsigned char*) h, at, o, n); else cols2<4><<<std::min(n / 8, 144), 104, 0, s>>>((unsigned char*) h, at, o, n);
                cudaStreamSynchronize(s); r[w] = std::min(r[w], now() - a); }; run(0); run(1); run(2);
            n = mk(ex, per); cudaDeviceSynchronize(); a = now(); load(); for (int i = 0; i < 10; ++i) cols2<4><<<std::min(n / 8, 144), 104, 0, s>>>((unsigned char*) h, at, o, n); cudaStreamSynchronize(s); const double p = now() - a; cudaStreamSynchronize(u); r[3] = std::min(r[3], p / 10); r[4] = std::min(r[4], (now() - a - base) / 10);
        }
        printf("%d experts x %d columns (%4.0f KB): 144 blocks %4.0f us, 576 blocks %4.0f, 144 with two under way %4.0f (%.1f GB/s); beside a full card %4.0f us, which loses %4.0f\n", ex, per, n * .416, r[0] * 1e6, r[1] * 1e6, r[2] * 1e6, n * 416 / std::min(r[0], std::min(r[1], r[2])) / 1e9, r[3] * 1e6, r[4] * 1e6);
    }
}
