// A trunk matrix times 1..8 rows on Turing's tensor cores: int8 with a scale per 32 (offset binary placed in an f16's mantissa) and the 12-bit format, against the engine's mv_k.
// tv_bench [rounds] [check]
#include "../../crates/wm-cuda/kernels/nemo.cu"
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <string>
#define F __device__ __forceinline__
F void tmma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}
F uint32_t f2(float a, float b) { return (uint32_t) __half_as_ushort(__float2half_rn(a)) | (uint32_t) __half_as_ushort(__float2half_rn(b)) << 16; }
constexpr int KM = 3072;
// w: [band of 16 rows][group of 32 columns][lane] 16 bytes; bytes of word j: rows g, g + 8 at column 8 j + 2 q, then at the next column (g = lane / 4, q = lane % 4).
// e (12 bits only): [band][group][lane] 8 bytes: exponents. s: [band][g][group] two bytes: the scales of rows g, g + 8.
template <int FMT, int T, int B, int S, int MAXP> __global__ void tv_k(const uint4* __restrict__ w, const uint2* __restrict__ e, const uint16_t* __restrict__ s, const float* __restrict__ x, float* __restrict__ y, int rows, int k, uint32_t base, int round) {
    constexpr int D = 4, N = B * S * 32;
    __shared__ __align__(16) uint32_t xs[T * KM / 2];
    __shared__ float xg[KM / 32][8];
    __shared__ float red2[FMT == 8 ? KM / 32 : 1][4][T];
    __shared__ uint32_t sh[B * S][T];
    __shared__ float red[S > 1 ? B * S : 1][32][4];
    const int id = threadIdx.x, lane = id & 31, wid = id >> 5, G = k / 32;
    int ex[T];
    if (MAXP) {
        uint32_t m[T] = {};
#pragma unroll
        for (int t = 0; t < T; ++t) {
            for (int i = id; i < k / 4; i += N) {
                const uint4 v = ((const uint4*) x)[t * (k / 4) + i];
                m[t] = max(max(m[t], max(v.x & 0x7fffffffu, v.y & 0x7fffffffu)), max(v.z & 0x7fffffffu, v.w & 0x7fffffffu));
            }
#pragma unroll
            for (int i = 16; i > 0; i >>= 1) m[t] = max(m[t], __shfl_xor_sync(0xffffffffu, m[t], i));
            if (lane == 0) sh[wid][t] = m[t];
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < T; ++t) {
#pragma unroll
            for (int i = 0; i < B * S; ++i) m[t] = max(m[t], sh[i][t]);
            ex[t] = m[t] ? (int) (m[t] >> 23) - 127 - 14 : 0;
        }
    } else
#pragma unroll
        for (int t = 0; t < T; ++t) ex[t] = 4;
    // four lanes a group, eight values each: eight groups a warp
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float d = __uint_as_float((uint32_t) (127 - ex[t]) << 23);
        const int q = lane & 3;
        for (int g = wid * 8 + (lane >> 2); g < G; g += B * S * 8) {
            // columns 8 j + 2 q, 8 j + 2 q + 1 go to word 4 q + j: lane q makes the four words of its q
            const float2* p = (const float2*) x + (size_t) t * (k / 2) + g * 16 + q;
            uint32_t h[4]; float v = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 u = p[4 * j];
                h[j] = f2(u.x * d, u.y * d);
                if (FMT == 8) v += __half2float(__ushort_as_half((unsigned short) h[j])) + __half2float(__ushort_as_half((unsigned short) (h[j] >> 16)));
            }
            *(uint4*) &xs[t * (k / 2) + g * 16 + q * 4] = make_uint4(h[0], h[1], h[2], h[3]);
            if (FMT == 8) red2[g][q][t] = v;
        }
    }
    if (FMT == 8) {
        __syncthreads();
        for (int i = id; i < G * T; i += N) { const int g = i / T, t = i % T; xg[g][t] = -1152.f * (red2[g][0][t] + red2[g][1][t] + red2[g][2][t] + red2[g][3][t]); }
        if (T < 8) for (int i = id; i < G * (8 - T); i += N) xg[i / (8 - T)][T + i % (8 - T)] = 0.f;
    }
    __syncthreads();
    const int band = blockIdx.x * B + wid / S, part = wid % S, g = lane >> 2, q = lane & 3;
    if (band * 16 >= rows) return;
    const int from = part * (G / S), to = from + G / S;
    const uint4* wp = w + ((size_t) band * G) * 32 + lane;
    const uint2* ep = e + ((size_t) band * G) * 32 + lane;
    const uint16_t* sp = s + (size_t) band * 8 * G + g * G;
    float o[4] = {};
    uint4 wn[D]; uint2 en[D], sn;
    const uint32_t* xp = xs + (g < T ? g : 0) * (k / 2) + q * 4;
#pragma unroll
    for (int i = 0; i < D; ++i) if (from + i < to) { wn[i] = wp[(size_t) (from + i) * 32]; if (FMT == 12) en[i] = ep[(size_t) (from + i) * 32]; }
    sn = make_uint2(*(const uint32_t*) (sp + from), *(const uint32_t*) (sp + from + 2));   // 4-byte steps: a part may start at any even group
    for (int c = from; c < to; c += D) {
        uint4 wc[D]; uint2 ec[D]; const uint2 sc = sn;
#pragma unroll
        for (int i = 0; i < D; ++i) { wc[i] = wn[i]; if (FMT == 12) ec[i] = en[i]; }
        if (c + D < to) {
#pragma unroll
            for (int i = 0; i < D; ++i) if (c + D + i < to) { wn[i] = wp[(size_t) (c + D + i) * 32]; if (FMT == 12) en[i] = ep[(size_t) (c + D + i) * 32]; }
            sn = make_uint2(*(const uint32_t*) (sp + c + D), *(const uint32_t*) (sp + c + D + 2));
        }
#pragma unroll
        for (int i = 0; i < D; ++i) {
            if (c + i >= to) break;
            uint4 b = make_uint4(0, 0, 0, 0);
            if (g < T) b = *(const uint4*) (xp + (c + i) * 16);
            const uint32_t v[4] = {wc[i].x, wc[i].y, wc[i].z, wc[i].w}, bb[4] = {b.x, b.y, b.z, b.w};
            float a[4] = {};
            if (FMT == 8) a[0] = a[2] = xg[c + i][2 * q], a[1] = a[3] = xg[c + i][2 * q + 1];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t a0, a1;
                if (FMT == 8) a0 = (v[j] & 0x00ff00ffu) | 0x64006400u, a1 = ((v[j] >> 8) & 0x00ff00ffu) | 0x64006400u;
                else {
                    const uint32_t n = j < 2 ? ec[i].x : ec[i].y;
                    a0 = (((v[j] << 3) & 0x03f803f8u) | ((v[j] << 8) & 0x80008000u)) | (j % 2 ? (n << 2) & 0x3c003c00u : (n << 10) & 0x3c003c00u);
                    a1 = (((v[j] >> 5) & 0x03f803f8u) | (v[j] & 0x80008000u)) | (j % 2 ? (n >> 2) & 0x3c003c00u : (n << 6) & 0x3c003c00u);
                    a0 += 0x04000400u, a1 += 0x04000400u;
                }
                tmma(a, a0, a1, bb[j]);
            }
            const uint32_t h = i < 2 ? sc.x >> (16 * i) : sc.y >> (16 * (i - 2));
            const float s0 = FMT == 8 ? __uint_as_float(((h & 255u) << 20) + base) : __uint_as_float((h & 255u) << 23), s1 = FMT == 8 ? __uint_as_float((((h >> 8) & 255u) << 20) + base) : __uint_as_float(((h >> 8) & 255u) << 23);
            o[0] = fmaf(a[0], s0, o[0]), o[1] = fmaf(a[1], s0, o[1]), o[2] = fmaf(a[2], s1, o[2]), o[3] = fmaf(a[3], s1, o[3]);
        }
    }
    if (S > 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) red[wid][lane][i] = o[i];
        __syncthreads();
        if (part) return;
#pragma unroll
        for (int p = 1; p < S; ++p)
#pragma unroll
            for (int i = 0; i < 4; ++i) o[i] += red[wid + p][lane][i];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = 2 * q + (i & 1), r = band * 16 + g + (i >> 1) * 8;
        if (t >= T || r >= rows) continue;
        const float v = o[i] * __uint_as_float((uint32_t) (127 + ex[t]) << 23);
        y[(size_t) t * rows + r] = round ? bf(v) : v;
    }
}
struct M { std::vector<uint4> w; std::vector<uint2> e; std::vector<uint16_t> s; uint32_t base; std::vector<float> q; };
static float fl(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static uint32_t bi(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }
static M pack(const std::vector<float>& a, int rows, int k, int fmt) {
    const int bands = (rows + 15) / 16, G = k / 32; M m; m.w.assign((size_t) bands * G * 32, uint4{0, 0, 0, 0}); m.e.assign(fmt == 12 ? (size_t) bands * G * 32 : 1, uint2{0, 0}); m.s.assign((size_t) bands * 8 * G + 4, 0); m.q.assign(a.size(), 0.f);
    if (fmt == 8) for (auto& v : m.w) v = uint4{0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
    float top = 0; for (float v : a) top = std::max(top, fabsf(v)); const int et = (int) (bi(top / 127.f) >> 23); m.base = (uint32_t) (et - 30) << 23;   // code 31.xxx: up to 2^(et + 1)
    for (int r = 0; r < rows; ++r) for (int g = 0; g < G; ++g) {
        const float* p = &a[(size_t) r * k + g * 32]; const int band = r / 16, rr = r % 16, gl = rr % 8, hi = rr / 8;
        float mx = 0; for (int i = 0; i < 32; ++i) mx = std::max(mx, fabsf(p[i]));
        uint32_t code = 0; float sc = 0;
        if (fmt == 8) { const uint32_t want = bi(mx / 127.f); int c = (int) (((long long) want - m.base + (1 << 20) - 1) >> 20); c = std::min(255, std::max(0, c)); code = c; sc = fl((code << 20) + m.base); }
        else { const int et2 = (int) (bi(mx) >> 23) - 15; code = std::max(0, et2 - 1 + 15); sc = fl(code << 23); }   // f16 exponent field e + 1 stands for 2^(e + 1 - 15): scale 2^(et2 - 127 + 14)
        ((uint8_t*) &m.s[(size_t) band * 8 * G + gl * G + g])[hi] = (uint8_t) code;
        for (int i = 0; i < 32; ++i) {
            const int j = i / 8, q = i % 8 / 2, odd = i % 2, lane = gl * 4 + q; uint32_t* o = (uint32_t*) &m.w[((size_t) band * G + g) * 32 + lane]; const int by = 2 * odd + hi;
            if (fmt == 8) { const int v = std::min(127, std::max(-127, (int) lrintf(p[i] / sc))); ((uint8_t*) &o[j])[by] = (uint8_t) (v + 128); m.q[(size_t) r * k + g * 32 + i] = v * sc; }
            else { const uint32_t b = bi(p[i]); const int e = (int) (b >> 23 & 255) - ((int) (bi(mx) >> 23) - 15); uint32_t* E = (uint32_t*) &m.e[((size_t) band * G + g) * 32 + lane];
                if (e >= 0) { ((uint8_t*) &o[j])[by] = (uint8_t) (b >> 24 & 128) | (b >> 16 & 127); E[j / 2] |= (uint32_t) e << (4 * (2 * (j % 2) + hi) + 16 * odd); m.q[(size_t) r * k + g * 32 + i] = p[i]; } }
        }
    }
    return m;
}
template <int FMT, int T, int B, int S, int MP> static void go2(const void* w, const void* e, const void* s, const float* x, float* y, int rows, int k, uint32_t base) {
    tv_k<FMT, T, B, S, MP><<<(rows + 16 * B - 1) / (16 * B), B * S * 32>>>((const uint4*) w, (const uint2*) e, (const uint16_t*) s, x, y, rows, k, base, 1);
}
template <int FMT, int T> static void go1(int v, const void* w, const void* e, const void* s, const float* x, float* y, int rows, int k, uint32_t base) {
    switch (v) { case 0: return go2<FMT, T, 1, 4, 1>(w, e, s, x, y, rows, k, base); case 1: return go2<FMT, T, 2, 2, 1>(w, e, s, x, y, rows, k, base); case 2: return go2<FMT, T, 4, 2, 1>(w, e, s, x, y, rows, k, base); case 3: return go2<FMT, T, 4, 1, 1>(w, e, s, x, y, rows, k, base); default: return go2<FMT, T, 1, 4, 0>(w, e, s, x, y, rows, k, base); }
}
template <int FMT> static void go(int T, int v, const void* w, const void* e, const void* s, const float* x, float* y, int rows, int k, uint32_t base) {
    switch (T) { case 1: return go1<FMT, 1>(v, w, e, s, x, y, rows, k, base); case 2: return go1<FMT, 2>(v, w, e, s, x, y, rows, k, base); case 3: return go1<FMT, 3>(v, w, e, s, x, y, rows, k, base); default: return go1<FMT, 4>(v, w, e, s, x, y, rows, k, base); }
}
int main(int c, char** av) {
    const int rounds = c > 1 ? atoi(av[1]) : 3;
    cudaDeviceProp dp; cudaGetDeviceProperties(&dp, 0); printf("%s, %d SMs\n", dp.name, dp.multiProcessorCount);
    srand(3); auto gauss = [] { float a = 0; for (int i = 0; i < 6; ++i) a += rand() / (float) RAND_MAX - 0.5f; return a; };
    // correctness on small shapes against f64 sums over the values each format holds
    for (int k : {3072, 768, 2048}) for (int fmt : {8, 12}) {
        const int rows = 176; std::vector<float> a((size_t) rows * k), x(4 * k); for (auto& v : a) v = fl(bi(gauss() * 0.05f * (rand() % 50 ? 1 : 4)) & 0xffff0000u); for (auto& v : x) v = fl(bi(gauss() * 3.f) & 0xffff0000u);
        M m = pack(a, rows, k, fmt); double qe = 0, qn = 0; for (size_t i = 0; i < a.size(); ++i) qe += pow(a[i] - m.q[i], 2), qn += pow(a[i], 2);
        uint4* w; uint2* e; uint16_t* s; float *dx, *dy; cudaMalloc(&w, m.w.size() * 16); cudaMalloc(&e, m.e.size() * 8); cudaMalloc(&s, m.s.size() * 2); cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dy, rows * 16);
        cudaMemcpy(w, m.w.data(), m.w.size() * 16, cudaMemcpyHostToDevice); cudaMemcpy(e, m.e.data(), m.e.size() * 8, cudaMemcpyHostToDevice); cudaMemcpy(s, m.s.data(), m.s.size() * 2, cudaMemcpyHostToDevice); cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        printf("k %4d, %2d bits: weights off by %.1e;", k, fmt, sqrt(qe / qn));
        for (int v = 0; v < 5; ++v) for (int T : {1, 3, 4}) {
            // unrounded would hide nothing: compare with bf of the exact sum in units of its last place
            if (fmt == 8) go<8>(T, v, w, e, s, dx, dy, rows, k, m.base); else go<12>(T, v, w, e, s, dx, dy, rows, k, 0);
            std::vector<float> y(rows * T); cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost); double d = 0, n = 0;
            for (int t = 0; t < T; ++t) for (int r = 0; r < rows; ++r) { double z = 0; for (int i = 0; i < k; ++i) z += (double) m.q[(size_t) r * k + i] * x[t * k + i]; d += pow(y[t * rows + r] - z, 2), n += z * z; }
            printf(" %.1e", sqrt(d / n));
        }
        puts(""); cudaFree(w); cudaFree(e); cudaFree(s); cudaFree(dx); cudaFree(dy);
    }
    struct Sh { int rows, k, per; const char* n; } sh[] = {{9264, 3072, 32, "gdp in"}, {3072, 768, 61, "gdp out, lat up"}, {2048, 3072, 38, "up"}, {3072, 2048, 38, "down"}, {768, 3072, 30, "lat down"}, {512, 3072, 30, "router"}, {6144, 3072, 4, "dense up"}, {131072, 3072, 1, "head"}};
    const int NS = 8; uint4* w; uint8_t* sc; float *x, *y; const size_t most = (size_t) 131072 * 3072; if (cudaMalloc(&w, most / 2 * 3 + 4096)) return puts("no memory"), 1; cudaMalloc(&sc, most / 16); cudaMalloc(&x, 3072 * 4 * 4); cudaMalloc(&y, 131072 * 16);
    cudaMemset(w, 0x5a, most / 2 * 3); cudaMemset(sc, 0x70, most / 16); { std::vector<float> h(3072 * 4); for (auto& v : h) v = gauss(); cudaMemcpy(x, h.data(), h.size() * 4, cudaMemcpyHostToDevice); }
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    printf("us a launch         "); for (auto& h : sh) printf("| %-15s", h.n); puts("| ms a window");
    const char* vn[] = {"1 band x 4", "2 x 2", "4 x 2", "4 x 1", "1 x 4, no max"};
    for (int kd = -1; kd < 10; ++kd) for (int T : {1, 3, 4}) {
        std::string nm = kd < 0 ? "engine, 12 bits" : std::string(kd < 5 ? "tc 8, " : "tc 12, ") + vn[kd % 5]; double tot = 0; printf("%-18s %d", nm.c_str(), T);
        for (int j = 0; j < NS; ++j) { auto& h = sh[j]; const int rep = std::max(3, (int) (300e6 / ((double) h.rows * h.k))); std::vector<float> z;
            for (int r = -1; r < rounds; ++r) { cudaEventRecord(a); for (int i = 0; i < rep; ++i) { if (kd < 0) nemo_matvec((const uint32_t*) w, sc, x, y, h.rows, h.k, T, 1, 0); else if (kd < 5) go<8>(T, kd, w, w, sc, x, y, h.rows, h.k, 100u << 23); else go<12>(T, kd - 5, w, (const uint2*) (w + (size_t) (h.rows + 15) / 16 * h.k), sc, x, y, h.rows, h.k, 0); }
                cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); if (r >= 0) z.push_back(ms * 1e3 / rep); }
            std::sort(z.begin(), z.end()); const double m = z[z.size() / 2]; tot += m * h.per / 1e3; printf("| %-15.1f", m); }
        printf("| %.2f\n", tot);
    }
    printf("last error %d\n", (int) cudaGetLastError());
}
