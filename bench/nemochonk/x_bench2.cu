// NM62: an exchange between two cards over page-locked RAM, many in a row in a graph as in a reply window; which order, which memory, which marks are fastest.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>
#include <vector>
#include <cmath>
#include <string>
#include <algorithm>
#include "xspin.cuh"
#define CK(x) do { cudaError_t e = (x); if (e) { printf("%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
constexpr int H = 3072, MAXT = 16;
// V0: as the engine does it: store, then wait and empty
__global__ void __launch_bounds__(256) x0(float* r, const float* part, float* tx, float* rx, int* late) {
    const int i = (blockIdx.x * 256 + threadIdx.x) * 4;
    const float4 a = *(const float4*) (part + i);
    xstore4(tx + i, a);
    const float4 b = xrecv4(rx + i, late);
    *(float4*) (r + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
// V1: ask first, store, then look
__global__ void __launch_bounds__(256) x1(float* r, const float* part, float* tx, float* rx, int* late) {
    const int i = (blockIdx.x * 256 + threadIdx.x) * 4;
    const float4 a = *(const float4*) (part + i);
    int4 v = xload4(rx + i);
    xstore4(tx + i, a);
    float4 b;
    if (xmissing(v)) b = xrecv4(rx + i, late);
    else {
        *(int4*) (rx + i) = make_int4(XEMPTY, XEMPTY, XEMPTY, XEMPTY);
        b = make_float4(__int_as_float(v.x), __int_as_float(v.y), __int_as_float(v.z), __int_as_float(v.w));
    }
    *(float4*) (r + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
// marks in the lowest bit of every value instead of emptying: a place's values carry 0, 1, 0, 1 in turn
__device__ __forceinline__ float mark(float v, int ph) { return __int_as_float((__float_as_int(v) & ~1) | ph); }
__device__ __forceinline__ float4 mark4(float4 v, int ph) { return make_float4(mark(v.x, ph), mark(v.y, ph), mark(v.z, ph), mark(v.w, ph)); }
__device__ __forceinline__ bool fits(int4 v, int ph) { return ((v.x ^ ph) & 1) == 0 && ((v.y ^ ph) & 1) == 0 && ((v.z ^ ph) & 1) == 0 && ((v.w ^ ph) & 1) == 0; }
__device__ __forceinline__ float4 asf(int4 v) { return make_float4(__int_as_float(v.x), __int_as_float(v.y), __int_as_float(v.z), __int_as_float(v.w)); }
__device__ __forceinline__ int4 await4(const float* p, int ph, int* late, int4 v) {
    for (int n = 1; !fits(v, ph); ++n) {
        if ((n & 4095) == 0 && (n >= XTRIES || *(volatile int*) late)) { *late = 1; break; }
        v = xload4(p);
    }
    return v;
}
// V2: marks, store then wait
__global__ void __launch_bounds__(256) x2(float* r, const float* part, float* tx, float* rx, int* late, int ph) {
    const int i = (blockIdx.x * 256 + threadIdx.x) * 4;
    const float4 a = mark4(*(const float4*) (part + i), ph);
    xstore4(tx + i, a);
    const float4 b = asf(await4(rx + i, ph, late, xload4(rx + i)));
    *(float4*) (r + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
// V3: marks, ask first
__global__ void __launch_bounds__(256) x3(float* r, const float* part, float* tx, float* rx, int* late, int ph) {
    const int i = (blockIdx.x * 256 + threadIdx.x) * 4;
    const float4 a = mark4(*(const float4*) (part + i), ph);
    int4 v = xload4(rx + i);
    xstore4(tx + i, a);
    const float4 b = asf(await4(rx + i, ph, late, v));
    *(float4*) (r + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
// V4: marks, store; one thread of a block waits for its last values, then all read
__global__ void __launch_bounds__(256) x4(float* r, const float* part, float* tx, float* rx, int* late, int ph) {
    const int i = (blockIdx.x * 256 + threadIdx.x) * 4;
    const float4 a = mark4(*(const float4*) (part + i), ph);
    xstore4(tx + i, a);
    if (threadIdx.x == 255) await4(rx + i, ph, late, xload4(rx + i));
    __syncthreads();
    const float4 b = asf(await4(rx + i, ph, late, xload4(rx + i)));
    *(float4*) (r + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
// V5: ask first; what is missing is waited for by one thread a warp
__global__ void __launch_bounds__(256) x5(float* r, const float* part, float* tx, float* rx, int* late, int ph) {
    const int i = (blockIdx.x * 256 + threadIdx.x) * 4;
    const float4 a = mark4(*(const float4*) (part + i), ph);
    int4 v = xload4(rx + i);
    xstore4(tx + i, a);
    if (__any_sync(0xffffffffu, !fits(v, ph))) {
        if ((threadIdx.x & 31) == 31) v = await4(rx + i, ph, late, v);
        __syncwarp();
        if (!fits(v, ph)) v = xload4(rx + i);
        v = await4(rx + i, ph, late, v);
    }
    const float4 b = asf(v);
    *(float4*) (r + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
// V6: 16 bits a value: eight values and their scale's exponent .. here only the traffic: half the bytes, a mark in every word
__global__ void __launch_bounds__(256) x6(float* r, const float* part, float* tx, float* rx, int* late, int ph) {
    const int i = (blockIdx.x * 256 + threadIdx.x) * 8;
    const float4 a = *(const float4*) (part + i), a2 = *(const float4*) (part + i + 4);
    const float k = 1024.f;
    auto pk = [&](float x, float y) { return ((int) rintf(x * k) << 16) | (((int) rintf(y * k) & 0x7fff) << 1) | ph; };
    const int4 w = make_int4(pk(a.x, a.y), pk(a.z, a.w), pk(a2.x, a2.y), pk(a2.z, a2.w));
    int4 v = xload4(rx + i / 2);
    xstore4(tx + i / 2, asf(w));
    v = await4(rx + i / 2, ph, late, v);
    auto hi = [&](int x) { return (float) (x >> 16) / k; };
    auto lo = [&](int x) { return (float) ((x << 16) >> 17) / k; };
    *(float4*) (r + i) = make_float4(hi(w.x) + hi(v.x), lo(w.x) + lo(v.x), hi(w.y) + hi(v.y), lo(w.y) + lo(v.y));
    *(float4*) (r + i + 4) = make_float4(hi(w.z) + hi(v.z), lo(w.z) + lo(v.z), hi(w.w) + hi(v.w), lo(w.w) + lo(v.w));
}

// V7: store all; one thread a warp waits for the warp's last values, then the warp reads
template <int PACE>   // clocks a row and warp of a block by which its store waits: the link's speed, so that the requests do not queue behind the own writes
__global__ void __launch_bounds__(256) x7(float* r, const float* part, float* tx, float* rx, int* late, int ph, int T) {
    const long long t0 = clock64();
    const int i = (blockIdx.x * 256 + threadIdx.x) * 4, w = threadIdx.x >> 5;
    const float4 a = mark4(*(const float4*) (part + i), ph);
    if (PACE) while (clock64() - t0 < (long long) PACE * w * T) {}
    xstore4(tx + i, a);
    if ((threadIdx.x & 31) == 31) await4(rx + i, ph, late, xload4(rx + i));
    __syncwarp();
    const float4 b = asf(await4(rx + i, ph, late, xload4(rx + i)));
    *(float4*) (r + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
// V9: six values of 20 bits (a float without its lowest 12) in 16 bytes, a mark in every word
__device__ __forceinline__ int4 pack20(const uint32_t* v, int ph) {
    // 31 bits a word: 20 + 11, 9 + 20 + 2, 18 + 13, 7 + 20
    unsigned long long lo = (unsigned long long) (v[0] >> 12) | (unsigned long long) (v[1] >> 12) << 20 | (unsigned long long) (v[2] >> 12) << 40;   // 60 bits
    unsigned long long hi = (unsigned long long) (v[3] >> 12) | (unsigned long long) (v[4] >> 12) << 20 | (unsigned long long) (v[5] >> 12) << 40;
    return make_int4((int) (lo & 0x3fffffff) << 2 | ph, (int) (lo >> 30) << 2 | ph, (int) (hi & 0x3fffffff) << 2 | ph, (int) (hi >> 30) << 2 | ph);
}
__device__ __forceinline__ void unpack20(int4 p, float* v) {
    const unsigned long long lo = (unsigned long long) ((uint32_t) p.x >> 2) | (unsigned long long) ((uint32_t) p.y >> 2) << 30, hi = (unsigned long long) ((uint32_t) p.z >> 2) | (unsigned long long) ((uint32_t) p.w >> 2) << 30;
    for (int i = 0; i < 3; ++i) v[i] = __uint_as_float((uint32_t) (lo >> (20 * i) & 0xfffff) << 12), v[3 + i] = __uint_as_float((uint32_t) (hi >> (20 * i) & 0xfffff) << 12);
}
template <int PACE>
__global__ void __launch_bounds__(256) x9(float* r, const float* part, float* tx, float* rx, int* late, int ph, int T) {
    const long long t0 = clock64();
    const int j = blockIdx.x * 256 + threadIdx.x, w = threadIdx.x >> 5;   // two blocks a row
    const float* p = part + j * 6;
    uint32_t v[6];
    for (int i = 0; i < 6; ++i) v[i] = min((__float_as_uint(p[i]) & 0x7fffffffu) + 0x800u, 0x7f7fffffu) & 0xfffff000u | (__float_as_uint(p[i]) & 0x80000000u);
    const int4 a = pack20(v, ph);
    if (PACE) while (clock64() - t0 < (long long) PACE * w * T) {}
    xstore4(tx + j * 4, asf(a));
    if ((threadIdx.x & 31) == 31) await4(rx + j * 4, ph, late, xload4(rx + j * 4));
    __syncwarp();
    float b[6];
    unpack20(await4(rx + j * 4, ph, late, xload4(rx + j * 4)), b);
    for (int i = 0; i < 6; ++i) r[j * 6 + i] = __uint_as_float(v[i]) + b[i];
}
// V14: eight values of 14 bits under one exponent, three blocks of four warps a row; one thread a warp waits
#include "xpack.cuh"
template <int WAY>   // 0: one thread a warp waits for the warp's last values; 1: all wait; 2: ask first, then store
__global__ void __launch_bounds__(128) x14(float* r, const float* part, float* tx, float* rx, int* late, int ph) {
    const int j = blockIdx.x * 128 + threadIdx.x;
    float v[8], b[8];
    *(float4*) v = ((const float4*) part)[2 * j], *(float4*) (v + 4) = ((const float4*) part)[2 * j + 1];
    const int4 a = xpack(v, ph);
    int4* to = (int4*) tx + j;
    const int4* from = (const int4*) rx + j;
    xsend(to, a);
    if (WAY == 0) {
        if ((threadIdx.x & 31) == 31) xawait(from, ph, late);
        __syncwarp();
    }
    xunpack(xawait(from, ph, late), b);
    xunpack(a, v);
    ((float4*) r)[2 * j] = make_float4(v[0] + b[0], v[1] + b[1], v[2] + b[2], v[3] + b[3]);
    ((float4*) r)[2 * j + 1] = make_float4(v[4] + b[4], v[5] + b[5], v[6] + b[6], v[7] + b[7]);
}
// V16: the same as two kernels: what the matrix's kernel could do at its end, and the rest
__global__ void __launch_bounds__(128) x16s(const float* part, float* tx, int ph) {
    const int j = blockIdx.x * 128 + threadIdx.x;
    float v[8];
    *(float4*) v = ((const float4*) part)[2 * j], *(float4*) (v + 4) = ((const float4*) part)[2 * j + 1];
    xsend((int4*) tx + j, xpack(v, ph));
}
__global__ void __launch_bounds__(128) x16r(float* r, const float* part, float* rx, int* late, int ph) {
    const int j = blockIdx.x * 128 + threadIdx.x;
    float v[8], b[8];
    *(float4*) v = ((const float4*) part)[2 * j], *(float4*) (v + 4) = ((const float4*) part)[2 * j + 1];
    const int4* from = (const int4*) rx + j;
    if ((threadIdx.x & 31) == 31) xawait(from, ph, late);
    __syncwarp();
    xunpack(xawait(from, ph, late), b);
    xunpack(xpack(v, ph), v);
    ((float4*) r)[2 * j] = make_float4(v[0] + b[0], v[1] + b[1], v[2] + b[2], v[3] + b[3]);
    ((float4*) r)[2 * j + 1] = make_float4(v[4] + b[4], v[5] + b[5], v[6] + b[6], v[7] + b[7]);
}
// something to do between two exchanges, so that the cards do not arrive in lockstep: spins `n` clocks
__global__ void work_k(float* r, int n) {
    const long long t0 = clock64();
    while (clock64() - t0 < n) {}
    if (n < 0) r[0] = 1.f;
}
int main(int argc, char** argv) {
    const int N = 64, dev[2] = {0, 1};
    const int skew = argc > 1 ? atoi(argv[1]) : 0;   // clocks more on one card, alternating
    float *part[2], *r[2];
    cudaStream_t st[2];
    for (int c = 0; c < 2; ++c) {
        CK(cudaSetDevice(dev[c]));
        CK(cudaMalloc(&part[c], MAXT * H * 4)); CK(cudaMalloc(&r[c], MAXT * H * 4));
        std::vector<float> p(MAXT * H); for (int i = 0; i < MAXT * H; ++i) p[i] = sinf(i * .37f + c) * 3.f;
        CK(cudaMemcpy(part[c], p.data(), p.size() * 4, cudaMemcpyHostToDevice)); CK(cudaStreamCreate(&st[c]));
    }
    int* late; CK(cudaHostAlloc((void**) &late, 64, cudaHostAllocPortable | cudaHostAllocMapped)); *late = 0;
    printf("skew %d clocks; us an exchange (median of 60 graphs of %d), by rows\n%-34s", skew, N, "");
    const int Ts[] = {1, 2, 3, 4, 6, 8, 16};
    for (int T : Ts) printf("%8d", T);
    printf("\n");
    const char* names[] = {"0 store, wait, empty (engine)", "1 ask, store, look, empty", "2 marks: store, wait", "3 marks: ask, store, look", "4 marks: one thread a block waits", "5 marks: ask, one a warp waits", "6 marks, 16 bits: ask, store, look", "7 marks: store, one a warp waits", "8 the same, writes paced 250", "9 the same, paced 400", "10 paced 550", "11 20 bits, not paced", "12 20 bits, paced 250", "13 20 bits, paced 350", "14 eight of 14 bits, one a warp", "15 eight of 14 bits, all wait", "16 the same in two kernels"};
    const int only[] = {0, 11, 14, 15, 16};
    for (int wc = 0; wc < 1; ++wc) {
        float* rx[2];
        for (int c = 0; c < 2; ++c) CK(cudaHostAlloc((void**) &rx[c], 2 * MAXT * H * 4, cudaHostAllocPortable | cudaHostAllocMapped | (wc ? cudaHostAllocWriteCombined : 0)));
        for (int v : only) {
            printf("%-34s", (std::string(names[v]) + (wc ? " WC" : "")).substr(0, 34).c_str());
            for (int T : Ts) {
                for (int c = 0; c < 2; ++c) memset(rx[c], 0xff, 2 * MAXT * H * 4);
                cudaGraph_t g[2]; cudaGraphExec_t x[2];
                for (int c = 0; c < 2; ++c) {
                    CK(cudaSetDevice(dev[c])); CK(cudaStreamBeginCapture(st[c], cudaStreamCaptureModeRelaxed));
                    for (int n = 0; n < N; ++n) {
                        const size_t at = (n & 1) * MAXT * H; const int ph = (n >> 1) & 1, g3 = T * 3;
                        if (skew) work_k<<<1, 1, 0, st[c]>>>(r[c], 2000 + (((n >> 1) & 1) == c ? skew : 0));
                        float *tx = rx[1 - c] + at, *in = rx[c] + at;
                        switch (v) {
                            case 0: x0<<<g3, 256, 0, st[c]>>>(r[c], part[c], tx, in, late); break;
                            case 1: x1<<<g3, 256, 0, st[c]>>>(r[c], part[c], tx, in, late); break;
                            case 2: x2<<<g3, 256, 0, st[c]>>>(r[c], part[c], tx, in, late, ph); break;
                            case 3: x3<<<g3, 256, 0, st[c]>>>(r[c], part[c], tx, in, late, ph); break;
                            case 4: x4<<<g3, 256, 0, st[c]>>>(r[c], part[c], tx, in, late, ph); break;
                            case 5: x5<<<g3, 256, 0, st[c]>>>(r[c], part[c], tx, in, late, ph); break;
                            case 6: x6<<<(g3 + 1) / 2, 256, 0, st[c]>>>(r[c], part[c], tx, in, late, ph); break;
                            case 7: x7<0><<<g3, 256, 0, st[c]>>>(r[c], part[c], tx, in, late, ph, T); break;
                            case 8: x7<250><<<g3, 256, 0, st[c]>>>(r[c], part[c], tx, in, late, ph, T); break;
                            case 9: x7<400><<<g3, 256, 0, st[c]>>>(r[c], part[c], tx, in, late, ph, T); break;
                            case 10: x7<550><<<g3, 256, 0, st[c]>>>(r[c], part[c], tx, in, late, ph, T); break;
                            case 11: x9<0><<<T * 2, 256, 0, st[c]>>>(r[c], part[c], tx, in, late, ph, T); break;
                            case 12: x9<250><<<T * 2, 256, 0, st[c]>>>(r[c], part[c], tx, in, late, ph, T); break;
                            case 14: x14<0><<<g3, 128, 0, st[c]>>>(r[c], part[c], tx, in, late, ph); break;
                            case 15: x14<1><<<g3, 128, 0, st[c]>>>(r[c], part[c], tx, in, late, ph); break;
                            case 16: x16s<<<g3, 128, 0, st[c]>>>(part[c], tx, ph); x16r<<<g3, 128, 0, st[c]>>>(r[c], part[c], in, late, ph); break;
                            case 13: x9<350><<<T * 2, 256, 0, st[c]>>>(r[c], part[c], tx, in, late, ph, T); break;
                        }
                    }
                    CK(cudaStreamEndCapture(st[c], &g[c])); CK(cudaGraphInstantiate(&x[c], g[c], 0));
                }
                std::vector<double> t;
                for (int k = 0; k < 60; ++k) {
                    auto t0 = std::chrono::steady_clock::now();
                    for (int c = 0; c < 2; ++c) { CK(cudaSetDevice(dev[c])); CK(cudaGraphLaunch(x[c], st[c])); }
                    for (int c = 0; c < 2; ++c) CK(cudaStreamSynchronize(st[c]));
                    t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e6 / N);
                }
                std::sort(t.begin(), t.end());
                // both cards must have the same sums, the right ones
                std::vector<float> a(T * H), b(T * H);
                CK(cudaSetDevice(0)); CK(cudaMemcpy(a.data(), r[0], T * H * 4, cudaMemcpyDeviceToHost)); CK(cudaSetDevice(1)); CK(cudaMemcpy(b.data(), r[1], T * H * 4, cudaMemcpyDeviceToHost));
                int bad = 0; for (int i = 0; i < T * H; ++i) bad += a[i] != b[i] || fabsf(a[i] - (sinf(i * .37f) * 3.f + sinf(i * .37f + 1) * 3.f)) > (v > 10 ? 4e-3f : 2e-3f);
                printf("%7.1f%s", t[30], bad || *late ? "!" : " "); fflush(stdout);
                *late = 0;
                for (int c = 0; c < 2; ++c) { cudaGraphExecDestroy(x[c]); cudaGraphDestroy(g[c]); }
            }
            printf("\n");
        }
        for (int c = 0; c < 2; ++c) CK(cudaFreeHost(rx[c]));
    }
}
