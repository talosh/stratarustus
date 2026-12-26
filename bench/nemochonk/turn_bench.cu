// NM88: 16-bit products and the pass between two phases against the kernels they replace, bits and times: turn_bench ROWS
// build (from the repo): for f in nemo nemo_chunk; do nvcc -O3 -std=c++17 -arch=sm_75 -c crates/wm-cuda/kernels/$f.cu; done; nvcc -O3 -std=c++17 -arch=sm_75 bench/nemochonk/turn_bench.cu nemo.o nemo_chunk.o
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <functional>
extern "C" {
int nemo_mm(const uint32_t* w, const uint32_t* xh, const int* ex, float* y, int ldy, int rows, int k, int t, int wex, int round, void* s);
int nemo_rows(const float* x, int ld, uint32_t* xh, int* ex, int k, int t, void* s);
int nemo_relu2(float* x, uint32_t* p, int k, int t, void* s);
int nemo_write(float* h, const float* u, const float* v, const float* keep, const float* wr, int t, int round, void* s);
int nemo_read(const float* h, const float* w, const float* norm, float* y, uint32_t* p, int t, float eps, void* s);
int nemo_mul16(const uint32_t* w0, const uint32_t* x0, const int* ex0, int sx0, int wex0, const uint32_t* w1, const uint32_t* x1, const int* ex1, int sx1, int wex1, uint32_t* y, int sy, int rows, int k, int t, int square, void* s);
int nemo_turn(float* h, const uint32_t* a, const uint32_t* b, const float* keep, const float* wr, const float* w0, const float* n0, uint32_t* o0, int* e0, const float* w1, const float* n1, uint32_t* o1, int* e1, int t, float eps, void* s);
int nemo_both(const uint32_t* a, const int* ax, const uint32_t* b, const int* bx, uint32_t* o, int t, void* s);
}
static size_t xat(int t, int c, int k) { return (((size_t) (t / 8) * (k / 32) + c / 32) * 32 + t % 8 * 4 + c % 8 / 2) * 4 + c % 32 / 8; }
static float bf(float x) { uint32_t b; memcpy(&b, &x, 4); b = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u; memcpy(&x, &b, 4); return x; }
static float at16(const std::vector<uint32_t>& d, int r, int c, int k) { const uint32_t w = d[xat(r, c, k)], b = c & 1 ? w & 0xffff0000u : w << 16; float f; memcpy(&f, &b, 4); return f; }
constexpr int D = 3072;
int main(int argc, char** argv) {
    const int T = argc > 1 ? atoi(argv[1]) : 1024, P = (T + 7) / 8 * 8;
    const size_t pool = (size_t) 1 << 28; uint32_t *w, *x0, *x1, *y16, *z16, *xh, *xg, *own; int *e0, *e1, *ex, *eg; float *ya, *yb, *h, *g, *x, *nm, *co;
    cudaMalloc(&w, pool * 4); for (auto p : {&x0, &x1, &y16, &z16, &xh, &xg, &own}) cudaMalloc(p, (size_t) P * D * 4); for (auto p : {&e0, &e1, &ex, &eg}) cudaMalloc(p, P * 4);
    for (auto p : {&ya, &yb, &x}) cudaMalloc(p, (size_t) P * D * 4); cudaMalloc(&h, (size_t) P * D * 12), cudaMalloc(&g, (size_t) P * D * 12), cudaMalloc(&nm, D * 4), cudaMalloc(&co, 64);
    uint32_t z = 7; auto rnd = [&] { z = z * 1664525u + 1013904223u; return z ^ z >> 13; };
    std::vector<uint32_t> r(pool); for (auto& a : r) a = rnd() & 0xbfffbfffu; cudaMemcpy(w, r.data(), pool * 4, cudaMemcpyHostToDevice);
    auto gauss = [&] { float s = 0; for (int i = 0; i < 4; ++i) s += (rnd() >> 8) / 16777216.f; return (s - 2) * 1.7f; };
    std::vector<float> v((size_t) P * D * 3); for (auto& a : v) a = gauss(); cudaMemcpy(h, v.data(), v.size() * 4, cudaMemcpyHostToDevice), cudaMemcpy(g, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
    std::vector<float> n(D); for (auto& a : n) a = 1 + .1f * gauss(); cudaMemcpy(nm, n.data(), D * 4, cudaMemcpyHostToDevice);
    const float c[16] = {.9f, 1.1f, .7f, 0, .3f, -.6f, .8f, 0, .5f, .2f, -.4f, 0, -.3f, .6f, .9f, 0}; cudaMemcpy(co, c, 64, cudaMemcpyHostToDevice);
    cudaEvent_t a, b; cudaEventCreate(&a), cudaEventCreate(&b);
    auto us = [&](std::function<void()> f) { std::vector<float> m; for (int i = 0; i < 15; ++i) { cudaEventRecord(a), f(), cudaEventRecord(b), cudaEventSynchronize(b); float t; cudaEventElapsedTime(&t, a, b); m.push_back(t * 1000); } std::sort(m.begin(), m.end()); return m[7]; };
    auto down = [&](const uint32_t* p, size_t n) { std::vector<uint32_t> o(n); cudaMemcpy(o.data(), p, n * 4, cudaMemcpyDeviceToHost); return o; };
    auto downf = [&](const float* p, size_t n) { std::vector<float> o(n); cudaMemcpy(o.data(), p, n * 4, cudaMemcpyDeviceToHost); return o; };
    struct Sh { int rows, k; const char* n; };
    for (Sh s : {Sh{D, 768, "mixer's last"}, Sh{D, 2048, "feed-forward down"}, Sh{2048, D, "feed-forward up"}, Sh{D, 768, "up from the experts"}}) {
        const size_t W = (size_t) s.rows * s.k / 2; std::vector<float> in((size_t) P * s.k); for (auto& q : in) q = gauss() * exp2f(int(rnd() % 7) - 3);
        cudaMemcpy(x, in.data(), in.size() * 4, cudaMemcpyHostToDevice), nemo_rows(x, s.k, x0, e0, s.k, T, 0); for (auto& q : in) q = gauss(); cudaMemcpy(x, in.data(), in.size() * 4, cudaMemcpyHostToDevice), nemo_rows(x, s.k, x1, e1, s.k, T, 0);
        const bool up = s.rows == 2048, one = up || s.n[0] == 'u'; const int ew = up ? -7 : -20;   // outputs near 1 before the square
        const float t0 = us([&] { if (!up) nemo_mm(w, x0, e0, ya, s.rows, s.rows, s.k, T, ew, one, 0); if (!one) nemo_mm(w + W, x1, e1, yb, s.rows, s.rows, s.k, T, -21, 0, 0); if (up) nemo_mm(w, x0, e0, ya, s.rows, s.rows, s.k, T, ew, 1, 0), nemo_relu2(ya, 0, s.rows, T, 0), nemo_rows(ya, s.rows, xh, ex, s.rows, T, 0); });
        const float t1 = us([&] { nemo_mul16(w, x0, e0, s.k / 32, ew, one ? 0 : w + W, x1, e1, s.k / 32, -21, y16, s.rows / 32, s.rows, s.k, T, up, 0); });
        auto y = down(y16, (size_t) P * s.rows / 2); auto p = downf(ya, (size_t) T * s.rows), q = downf(yb, (size_t) T * s.rows); size_t off = 0; double e = 0, m = 0;
        std::vector<uint32_t> rw; if (up) rw = down(xh, (size_t) P * s.rows / 2);
        for (int i = 0; i < T; ++i) for (int j = 0; j < s.rows; ++j) {
            float want = p[(size_t) i * s.rows + j], got;
            if (up) { __half hh; uint16_t bits = y[xat(i, j, s.rows)] >> (j & 1 ? 16 : 0); memcpy(&hh, &bits, 2); got = __half2float(hh) / 64; } else { if (!one) want = bf(want + q[(size_t) i * s.rows + j]); got = at16(y, i, j, s.rows); }
            off += want != got, e += (double) (want - got) * (want - got), m += (double) want * want;
        }
        printf("%-20s %4d x %4d: %5.0f -> %5.0f us; %zu of %zu differ, relative %.1e\n", s.n, s.rows, s.k, t0, t1, off, (size_t) T * s.rows, sqrt(e / m));
    }
    // the streams: write, read, rows against one pass; y16 holds rows of BF16
    auto y = down(y16, (size_t) P * D / 2); std::vector<float> d((size_t) T * D); for (int i = 0; i < T; ++i) for (int j = 0; j < D; ++j) d[(size_t) i * D + j] = at16(y, i, j, D);
    cudaMemcpy(ya, d.data(), d.size() * 4, cudaMemcpyHostToDevice);
    for (int two = 0; two < 2; ++two) for (int looks = 0; looks < 3; ++looks) {
        auto old = [&] { nemo_write(g, ya, 0, co, co + 4, T, 1, 0); if (two) nemo_write(g, ya, 0, 0, co + 4, T, 0, 0); if (looks) nemo_read(g, co + 8, nm, x, 0, T, 1e-5f, 0), nemo_rows(x, D, xh, ex, D, T, 0); if (looks > 1) nemo_read(g, co + 12, nm, x, 0, T, 1e-5f, 0), nemo_rows(x, D, own, e0, D, T, 0); };
        auto now = [&] { nemo_turn(h, y16, two ? y16 : 0, co, co + 4, looks ? co + 8 : 0, nm, xg, eg, looks > 1 ? co + 12 : 0, nm, x1, e1, T, 1e-5f, 0); };
        const float t0 = us(old), t1 = us(now); size_t off = 0;
        auto cmp = [&](const void* p, const void* q, size_t n) { std::vector<uint32_t> u(n), v(n); cudaMemcpy(u.data(), p, n * 4, cudaMemcpyDeviceToHost), cudaMemcpy(v.data(), q, n * 4, cudaMemcpyDeviceToHost); for (size_t i = 0; i < n; ++i) off += u[i] != v[i]; };
        cmp(g, h, (size_t) T * D * 3); const size_t oh = off; if (looks) cmp(xh, xg, (size_t) P * D / 2), cmp(ex, eg, P); if (looks > 1) cmp(own, x1, (size_t) P * D / 2), cmp(e0, e1, P);
        printf("%d written, %d read: %5.0f -> %5.0f us; %zu words of the streams and %zu of the rows differ\n", two + 1, looks, t0, t1, oh, off - oh);
    }
    // both cards' addends
    nemo_rows(ya, D, x0, e0, D, T, 0); std::vector<float> u((size_t) T * D); for (auto& q : u) q = gauss() * 40; cudaMemcpy(yb, u.data(), u.size() * 4, cudaMemcpyHostToDevice), nemo_rows(yb, D, x1, e1, D, T, 0);
    const float t = us([&] { nemo_both(x0, e0, x1, e1, z16, T, 0); }); auto o = down(z16, (size_t) P * D / 2); double e = 0, m = 0; for (int i = 0; i < T; ++i) for (int j = 0; j < D; ++j) { const float w = d[(size_t) i * D + j] + u[(size_t) i * D + j], q = at16(o, i, j, D); e += (double) (w - q) * (w - q), m += (double) w * w; }
    printf("both cards' addends: %.0f us, relative %.1e (BF16 rounding is 2e-3); %s\n", t, sqrt(e / m), cudaGetErrorString(cudaGetLastError()));
}
