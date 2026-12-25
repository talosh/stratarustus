// A main matrix times 1..4 rows on Turing's tensor cores, sign + 7 bits of mantissa and EB = 4, 3, 2 bits of exponent (code 0: gradual underflow, as f16 itself does),
// one exponent per 32 activations; against the engine's mv_k. tv_bench3 [rounds]
#include "../../crates/wm-cuda/kernels/nemo.cu"
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#define F __device__ __forceinline__
F void tmma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}
F uint32_t f2(float a, float b) { return (uint32_t) __half_as_ushort(__float2half_rn(a)) | (uint32_t) __half_as_ushort(__float2half_rn(b)) << 16; }
F uint32_t mv_sh(uint32_t v, int d) { return d >= 0 ? v << d : v >> -d; }
constexpr int KM = 3072;
// w: [band of 16 rows][group of 32 columns][lane] 16 bytes: sign and mantissa of word j: rows g, g + 8 at column 8 j + 2 q, then at the next column (g = lane / 4, q = lane % 4).
// e: [band][4 groups][lane] 4 x EB words; code number i = 2 j + (row >= 8) of a group, its next column 16 bits higher:
//    2 low bits (EB 2, 3): word group % 4, bit 2 i; third bit: word 4 + group / 2 % 2, bit i + 8 (group % 2); EB 4: word 2 (group % 4) + i / 4, bit 4 (i % 4).
// s: [band][g][group] two bytes, rows g and g + 8: exponent of the scale.
template <int EB, int T, int B, int S> __global__ void tv_k(const uint4* __restrict__ w, const uint32_t* __restrict__ e, const uint16_t* __restrict__ s, const float* __restrict__ x, float* __restrict__ y, int rows, int k, int round) {
    constexpr int N = B * S * 32;
    __shared__ __align__(16) uint32_t xs[T * KM / 2];
    __shared__ float xe[KM / 32][T], red[S > 1 ? B * (S - 1) : 1][32][4];
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, G = k / 32, q = lane & 3;
#pragma unroll
    for (int t = 0; t < T; ++t)
        for (int g = wid * 8 + (lane >> 2); g < G; g += B * S * 8) {
            const float2* p = (const float2*) x + (size_t) t * (k / 2) + g * 16 + q;
            float2 u[4]; uint32_t m = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) { u[j] = p[4 * j]; m = max(m, max(__float_as_uint(u[j].x) & 0x7fffffffu, __float_as_uint(u[j].y) & 0x7fffffffu)); }
            m = max(m, __shfl_xor_sync(0xffffffffu, m, 1)); m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
            const uint32_t E = max(m >> 23, 20u);                                  // largest value to 2^14 .. 2^15
            const float d = __uint_as_float((min(254u - E + 14u, 254u)) << 23);
            *(uint4*) &xs[t * (k / 2) + g * 16 + q * 4] = make_uint4(f2(u[0].x * d, u[0].y * d), f2(u[1].x * d, u[1].y * d), f2(u[2].x * d, u[2].y * d), f2(u[3].x * d, u[3].y * d));
            if (q == 0) xe[g][t] = __uint_as_float((254u - min(254u - E + 14u, 254u)) << 23);
        }
    __syncthreads();
    const int band = blockIdx.x * B + wid / S, part = wid % S, g = lane >> 2;
    float o[4] = {};
    if (band * 16 < rows) {
        const int from = part * (G / S), to = from + G / S;
        const uint4* wp = w + (size_t) band * G * 32 + lane;
        const uint32_t* ep = e + (size_t) band * (G / 4) * 32 * 4 * EB / 2;       // (words of 16 codes x EB bits: EB / 2 a group and lane)
        const uint16_t* sp = s + (size_t) band * 8 * G + g * G;
        const uint32_t* xp = xs + (g < T ? g : 0) * (k / 2) + q * 4;
        const int t0 = min(2 * q, T - 1), t1 = min(2 * q + 1, T - 1);
        uint4 wn[4], e0, e1 = make_uint4(0, 0, 0, 0); uint2 sn;
        auto load = [&](int c) {
#pragma unroll
            for (int i = 0; i < 4; ++i) wn[i] = wp[(size_t) (c + i) * 32];
            const size_t at = c / 4;
            if (EB == 2) e0 = ((const uint4*) ep)[at * 32 + lane];
            if (EB == 3) { e0 = ((const uint4*) ep)[at * 48 + lane]; const uint2 h = ((const uint2*) (ep + at * 192 + 128))[lane]; e1.x = h.x, e1.y = h.y; }
            if (EB == 4) e0 = ((const uint4*) ep)[at * 64 + lane], e1 = ((const uint4*) ep)[at * 64 + 32 + lane];
            sn = *(const uint2*) (sp + c);
        };
        load(from);
        for (int c = from; c < to; c += 4) {
            const uint4 wc[4] = {wn[0], wn[1], wn[2], wn[3]}; const uint2 sc = sn;
            const uint32_t E[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
            if (c + 4 < to) load(c + 4);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint4 b = make_uint4(0, 0, 0, 0);
                if (g < T) b = *(const uint4*) (xp + (c + i) * 16);
                const uint32_t v[4] = {wc[i].x, wc[i].y, wc[i].z, wc[i].w}, bb[4] = {b.x, b.y, b.z, b.w};
                float a[4] = {};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t h[2];
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int n = 2 * j + r;
                        h[r] = r ? ((v[j] >> 5) & 0x03f803f8u) | (v[j] & 0x80008000u) : ((v[j] << 3) & 0x03f803f8u) | ((v[j] << 8) & 0x80008000u);
                        if (EB == 4) h[r] |= mv_sh(E[2 * i + n / 4], 10 - 4 * (n % 4)) & 0x3c003c00u;
                        else h[r] |= mv_sh(E[i], 10 - 2 * n) & 0x0c000c00u;
                        if (EB == 3) h[r] |= mv_sh(E[4 + i / 2], 12 - n - 8 * (i % 2)) & 0x10001000u;
                    }
                    tmma(a, h[0], h[1], bb[j]);
                }
                const uint32_t z = (i < 2 ? sc.x : sc.y) >> (16 * (i & 1));
                const float s0 = __uint_as_float((z & 255u) << 23), s1 = __uint_as_float((z >> 8 & 255u) << 23), f0 = xe[c + i][t0], f1 = xe[c + i][t1];
                o[0] = fmaf(a[0] * s0, f0, o[0]), o[1] = fmaf(a[1] * s0, f1, o[1]), o[2] = fmaf(a[2] * s1, f0, o[2]), o[3] = fmaf(a[3] * s1, f1, o[3]);
            }
        }
    }
    if (S > 1) {
        if (part)
#pragma unroll
            for (int i = 0; i < 4; ++i) red[wid / S * (S - 1) + part - 1][lane][i] = o[i];
        __syncthreads();
        if (part) return;
#pragma unroll
        for (int p = 0; p < S - 1; ++p)
#pragma unroll
            for (int i = 0; i < 4; ++i) o[i] += red[wid / S * (S - 1) + p][lane][i];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) { const int t = 2 * q + (i & 1), r = band * 16 + g + (i >> 1) * 8; if (t < T && r < rows) y[(size_t) t * rows + r] = round ? bf(o[i]) : o[i]; }
}
struct M { std::vector<uint4> w; std::vector<uint32_t> e; std::vector<uint16_t> s; std::vector<float> q; };
static float fl(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static uint32_t bi(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }
static M pack(const std::vector<float>& a, int rows, int k, int EB) {
    const int bands = (rows + 15) / 16, G = k / 32, FL = (1 << EB) - 1; M m; m.w.assign((size_t) bands * G * 32, uint4{0, 0, 0, 0}); m.e.assign((size_t) bands * G * 16 * EB, 0); m.s.assign((size_t) bands * 8 * G, 0); m.q.assign(a.size(), 0.f);
    for (int r = 0; r < rows; ++r) for (int g = 0; g < G; ++g) {
        const float* p = &a[(size_t) r * k + g * 32]; const int band = r / 16, gl = r % 8, hi = r % 16 / 8; int top = 0; for (int i = 0; i < 32; ++i) top = std::max(top, (int) (bi(p[i]) >> 23 & 255));
        const int sc = std::max(1, top - FL + 15); ((uint8_t*) &m.s[(size_t) band * 8 * G + gl * G + g])[hi] = (uint8_t) sc;
        for (int i = 0; i < 32; ++i) {
            const int j = i / 8, q = i % 8 / 2, odd = i % 2, lane = gl * 4 + q, n = 2 * j + hi; const float v = fabsf(p[i]); int e = (int) (bi(v) >> 23) - sc + 15; uint32_t mant;
            if (e >= 1) mant = bi(v) >> 16 & 127; else { const float step = ldexpf(1.f, sc - 127 + 1 - 15 - 7); mant = (uint32_t) lrintf(v / step); e = 0; if (mant == 128) mant = 0, e = 1; }
            const uint32_t sg = p[i] < 0; ((uint8_t*) &((uint32_t*) &m.w[((size_t) band * G + g) * 32 + lane])[j])[2 * odd + hi] = (uint8_t) (sg << 7 | mant);
            uint32_t* E = &m.e[((size_t) band * (G / 4) + g / 4) * 32 * 2 * EB]; const int up = 16 * odd;
            if (EB == 4) E[(g % 4 >= 2 ? 128 : 0) + lane * 4 + (2 * (g % 4) + n / 4) % 4] |= (uint32_t) e << (4 * (n % 4) + up);
            else { E[lane * 4 + g % 4] |= (uint32_t) (e & 3) << (2 * n + up); if (EB == 3) E[128 + lane * 2 + g % 4 / 2] |= (uint32_t) (e >> 2) << (n + 8 * (g % 2) + up); }
            const float val = (e ? 1.f + mant / 128.f : mant / 128.f) * ldexpf(1.f, (e ? e : 1) - 15) * fl((uint32_t) sc << 23); m.q[(size_t) r * k + g * 32 + i] = sg ? -val : val;
        }
    }
    return m;
}
typedef void (*Go)(const void*, const void*, const void*, const float*, float*, int, int, int);
template <int EB, int T, int B, int S> static void go(const void* w, const void* e, const void* s, const float* x, float* y, int rows, int k, int round) {
    tv_k<EB, T, B, S><<<(rows + 16 * B - 1) / (16 * B), B * S * 32>>>((const uint4*) w, (const uint32_t*) e, (const uint16_t*) s, x, y, rows, k, round);
}
#define V(EB, T) {go<EB, T, 4, 2>, go<EB, T, 2, 2>, go<EB, T, 1, 2>, go<EB, T, 2, 4>, go<EB, T, 1, 4>}
static Go tab[3][4][5] = {{V(4, 1), V(4, 2), V(4, 3), V(4, 4)}, {V(3, 1), V(3, 2), V(3, 3), V(3, 4)}, {V(2, 1), V(2, 2), V(2, 3), V(2, 4)}};
static const char* vn[5] = {"4 x 2", "2 x 2", "1 x 2", "2 x 4", "1 x 4"};
int main(int c, char** av) {
    const int rounds = c > 1 ? atoi(av[1]) : 3; cudaDeviceProp dp; cudaGetDeviceProperties(&dp, 0); printf("%s, %d SMs\n", dp.name, dp.multiProcessorCount);
    srand(3); auto gauss = [] { float a = 0; for (int i = 0; i < 6; ++i) a += rand() / (float) RAND_MAX - 0.5f; return a; };
    for (int k : {3072, 768, 2048}) for (int f = 0; f < 3; ++f) {
        const int rows = 88; std::vector<float> a((size_t) rows * k), x(4 * k); for (auto& v : a) v = fl(bi(gauss() * 0.05f * (rand() % 50 ? 1 : 4)) & 0xffff0000u); for (size_t i = 0; i < x.size(); ++i) x[i] = fl(bi(gauss() * ldexpf(1.f, i / 32 % 9 - 4)) & 0xffff0000u);
        M m = pack(a, rows, k, 4 - f); double qe = 0, qn = 0; for (size_t i = 0; i < a.size(); ++i) qe += pow(a[i] - m.q[i], 2), qn += pow(a[i], 2);
        void *w, *e, *s; float *dx, *dy; cudaMalloc(&w, m.w.size() * 16); cudaMalloc(&e, m.e.size() * 4); cudaMalloc(&s, m.s.size() * 2); cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dy, rows * 16);
        cudaMemcpy(w, m.w.data(), m.w.size() * 16, cudaMemcpyHostToDevice); cudaMemcpy(e, m.e.data(), m.e.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(s, m.s.data(), m.s.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        printf("k %4d, %2d bits: weights off by %.1e; products (unrounded) off by", k, 12 - f, sqrt(qe / qn));
        for (int v = 0; v < 5; ++v) for (int T : {1, 3, 4}) {
            if (k / 32 / (v > 2 ? 4 : 2) % 4) continue;
            tab[f][T - 1][v](w, e, s, dx, dy, rows, k, 0); std::vector<float> y(rows * T); cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost); double d = 0, n = 0;
            for (int t = 0; t < T; ++t) for (int r = 0; r < rows; ++r) { double z = 0; for (int i = 0; i < k; ++i) z += (double) m.q[(size_t) r * k + i] * x[t * k + i]; d += pow(y[t * rows + r] - z, 2), n += z * z; }
            printf(" %.0e", sqrt(d / n));
        }
        puts(""); for (void* p : {w, e, s, (void*) dx, (void*) dy}) cudaFree(p);
    }
    struct Sh { int rows, k, per; const char* n; } sh[] = {{9264, 3072, 32, "gdp in"}, {3072, 768, 61, "gdp out, lat up"}, {2048, 3072, 38, "up"}, {3072, 2048, 38, "down"}, {768, 3072, 30, "lat down"}, {512, 3072, 30, "router"}, {6144, 3072, 4, "dense up"}, {131072, 3072, 1, "head"}};
    void *w, *sc; float *x, *y; const size_t most = (size_t) 131072 * 3072; if (cudaMalloc(&w, most / 2 * 3 + 4096)) return puts("no memory"), 1; cudaMalloc(&sc, most / 16); cudaMalloc(&x, 3072 * 16); cudaMalloc(&y, 131072 * 16);
    cudaMemset(w, 0x5a, most / 2 * 3); cudaMemset(sc, 0x70, most / 16); { std::vector<float> h(3072 * 4); for (auto& v : h) v = gauss(); cudaMemcpy(x, h.data(), h.size() * 4, cudaMemcpyHostToDevice); }
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); printf("us a launch     "); for (auto& h : sh) printf("| %-15s", h.n); puts("| ms a window");
    for (int kd = -1; kd < 15; ++kd) for (int T : {1, 3}) {
        char nm[40]; snprintf(nm, 40, kd < 0 ? "engine, 12" : "%d bits %s", 12 - kd / 5, vn[(kd + 5) % 5]); double tot = 0; printf("%-14s %d", nm, T);
        for (auto& h : sh) { const int rep = std::max(3, (int) (300e6 / ((double) h.rows * h.k))), v = h.k == 768 && kd % 5 > 2 ? kd % 5 - 2 : kd % 5; std::vector<float> z; const char* W = (const char*) w; const size_t wb = (size_t) h.rows * h.k;
            for (int r = -1; r < rounds; ++r) { cudaEventRecord(a); for (int i = 0; i < rep; ++i) { if (kd < 0) nemo_matvec((const uint32_t*) w, (const uint8_t*) sc, x, y, h.rows, h.k, T, 1, 0); else tab[kd / 5][T - 1][v](W, W + wb, sc, x, y, h.rows, h.k, 1); }
                cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); if (r >= 0) z.push_back(ms * 1e3 / rep); }
            std::sort(z.begin(), z.end()); tot += z[z.size() / 2] * h.per / 1e3; printf("| %-15.1f", z[z.size() / 2]); }
        printf("| %.2f\n", tot);
    }
    printf("last error %d\n", (int) cudaGetLastError());
}
