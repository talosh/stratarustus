// NM89: attention of a chunk's run over recorded choices of keys, a warp a row, against 32 rows at a time in parts: attn_bench DIR [ROWS] (DIR: files sel.BLOCK of [row][2048] positions)
// build: nvcc -O3 -std=c++17 -arch=sm_75 with nemo.o, nemo_chunk.o, nemo_attn.o of crates/wm-cuda/kernels
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <functional>
extern "C" {
int nemo_attn_tc(const float* q, const uint16_t* keys, const uint16_t* vals, const int* sel, float* part, int parts, float* o, uint32_t* p, int nh, const int* pos, int bound, int t, int k, int ke, int ve, void* s);
int nemo_attn_run(const float* q, const uint16_t* keys, const uint16_t* vals, const int* sel, uint32_t* list, int* nu, uint32_t* o, int* oex, int pos, int t, int k, int ke, int ve, void* s);
}
constexpr int A = 256, Q = 2048, K = 2048;
static size_t xat(int t, int c, int k) { return (((size_t) (t / 8) * (k / 32) + c / 32) * 32 + t % 8 * 4 + c % 8 / 2) * 4 + c % 32 / 8; }
static uint16_t bf16(float x) { uint32_t b; memcpy(&b, &x, 4); return (b + 0x7fffu + ((b >> 16) & 1u)) >> 16; }
static float un(uint16_t h) { uint32_t b = (uint32_t) h << 16; float x; memcpy(&x, &b, 4); return x; }
int main(int argc, char** argv) {
    const int T = argc > 2 ? atoi(argv[2]) : 1024;
    uint32_t z = 7; auto rnd = [&] { z = z * 1664525u + 1013904223u; return z ^ z >> 13; };
    auto gauss = [&] { float s = 0; for (int i = 0; i < 4; ++i) s += (rnd() >> 8) / 16777216.f; return (s - 2) * 1.7f; };
    float *q, *part, *old; uint32_t* o; int *ex, *at, *sel; uint16_t *k[2], *v[2];
    cudaEvent_t a, b; cudaEventCreate(&a), cudaEventCreate(&b);
    auto us = [&](std::function<void()> f) { std::vector<float> m; for (int i = 0; i < 9; ++i) { cudaEventRecord(a), f(), cudaEventRecord(b), cudaEventSynchronize(b); float t; cudaEventElapsedTime(&t, a, b); m.push_back(t * 1000); } std::sort(m.begin(), m.end()); return m[4]; };
    cudaMalloc(&q, (size_t) T * Q * 4), cudaMalloc(&old, (size_t) T * Q * 4), cudaMalloc(&o, (size_t) (T + 8) * Q * 2), cudaMalloc(&ex, (T + 8) * 4), cudaMalloc(&at, T * 4), cudaMalloc(&sel, (size_t) T * K * 4), cudaMalloc(&part, (size_t) 32 * 16 * 16 * 258 * 4);
    uint32_t* list; int* nu; const int G = 4, L = 8192, NG = (T + 7) / 8 * 8 / G; cudaMalloc(&list, (size_t) NG * L * 4), cudaMalloc(&nu, NG * 4);
    bool made = false; int N = 0; double sum[5] = {}; int files = 0;
    for (int bl : {3, 7, 12, 17, 22, 27, 32, 36}) {
        std::string f = std::string(argv[1]) + "/sel." + std::to_string(bl); FILE* h = fopen(f.c_str(), "rb"); if (!h) continue;
        std::vector<int> s((size_t) T * K); if (fread(s.data(), 4, s.size(), h) != s.size()) { fclose(h); continue; } fclose(h);
        cudaMemcpy(sel, s.data(), s.size() * 4, cudaMemcpyHostToDevice);
        if (!made) {
            N = *std::max_element(s.begin(), s.end()) + 1 + T; const size_t n = (size_t) N * A; for (int i = 0; i < 2; ++i) cudaMalloc(&k[i], n * 2), cudaMalloc(&v[i], n * 2);
            // keys and queries that share a direction, so that the scores vary by several units; values and keys within a range of 2^12, as f16 times 2^10
            std::vector<uint16_t> x(n), y(n); for (int w = 0; w < 2; ++w) { for (size_t i = 0; i < n; ++i) { const float g = gauss() * exp2f(int(rnd() % 4) - 2); x[i] = bf16(g); __half hh = __float2half_rn(un(x[i]) * 1024.f); memcpy(&y[i], &hh, 2); }
                cudaMemcpy(w ? v[0] : k[0], x.data(), n * 2, cudaMemcpyHostToDevice), cudaMemcpy(w ? v[1] : k[1], y.data(), n * 2, cudaMemcpyHostToDevice); }
            std::vector<float> g((size_t) T * Q); for (auto& e : g) e = un(bf16(gauss() * 2.f)); cudaMemcpy(q, g.data(), g.size() * 4, cudaMemcpyHostToDevice);
            made = true;
        }
        const int first = N - 2 * T; std::vector<int> p(T); for (int i = 0; i < T; ++i) p[i] = first + i; cudaMemcpy(at, p.data(), T * 4, cudaMemcpyHostToDevice);
        const float t0 = us([&] { for (int i = 0; i < T; i += 32) nemo_attn_tc(q + (size_t) i * Q, k[0], v[0], sel + (size_t) i * K, part, 16, old + (size_t) i * Q, 0, 8, at + i, first + i + 32, std::min(32, T - i), K, 10, 10, 0); });
        std::vector<float> want((size_t) T * Q); cudaMemcpy(want.data(), old, want.size() * 4, cudaMemcpyDeviceToHost); sum[0] += t0;
        printf("block %2d, %d rows: before %5.0f us;", bl, T, t0);
        {
            const float t1 = us([&] { nemo_attn_run(q, k[0], v[0], sel, list, nu, o, ex, first, T, K, 10, 10, 0); }); sum[1] += t1;
            std::vector<uint32_t> w((size_t) (T + 7) / 8 * 8 * Q / 2); std::vector<int> e((T + 7) / 8 * 8); cudaMemcpy(w.data(), o, w.size() * 4, cudaMemcpyDeviceToHost), cudaMemcpy(e.data(), ex, e.size() * 4, cudaMemcpyDeviceToHost);
            size_t off = 0; double d = 0, m = 0; for (int i = 0; i < T; ++i) for (int j = 0; j < Q; ++j) { const uint16_t c = w[xat(i, j, Q)] >> (j & 1 ? 16 : 0); __half hh; memcpy(&hh, &c, 2); const float x = ldexpf(__half2float(hh), e[i]), y = want[(size_t) i * Q + j]; off += x != y; d += (double) (x - y) * (x - y), m += (double) y * y; }
            printf(" now %5.0f us (%.2f %% differ, %.1e);", t1, 100. * off / (T * (double) Q), sqrt(d / m));
        }
        printf(" %s\n", cudaGetErrorString(cudaGetLastError())); ++files;
    }
    printf("mean of %d: before %.0f us, now %.0f\n", files, sum[0] / files, sum[1] / files);
}
