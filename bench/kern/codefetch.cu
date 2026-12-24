// What does it cost a launch to fetch its own code? N straight-line instructions run once per warp, timed inside the kernel (first to last instruction),
// (hot) launched again right away, (L2) after another kernel's code filled the instruction caches, (cold) after 32 MB also went through L2, as in decode.
// The arithmetic alone takes N x 2 clocks at most (8 independent chains). RTX 6000: 0.1 us up to 16 KB of code, 0.3 at 32 KB, 7 at 64 KB (cold): keep kernels below 32 KB.
//   nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -mno-avx -o target/codefetch bench/kern/codefetch.cu
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(x) do { auto e_ = (x); if (e_) { printf("%d %s\n", __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
template <int N8> __device__ __forceinline__ void body(float (&v)[8], float a, float b) {
    if constexpr (N8 == 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(v[i]) : "f"(a), "f"(b));
    } else { body<N8 / 2>(v, a, b); body<N8 - N8 / 2>(v, a, b); }
}
template <int N8, int ID> __global__ void code_k(long long* out, float a, float b) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = threadIdx.x + i + ID;
    const long long c0 = clock64(); body<N8>(v, a, b); const long long c1 = clock64(); float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += v[i];
    if ((threadIdx.x & 31) == 0) out[blockIdx.x * 2] = c1 - c0, out[blockIdx.x * 2 + 1] = (long long) s;
}
__global__ void flush_k(const float4* p, int n, float* o) { float s = 0; for (int i = blockIdx.x * 1024 + threadIdx.x; i < n; i += gridDim.x * 1024) s += __ldg(p + i).x; if (s == 1.25f) o[0] = s; }
int main() {
    int sms; cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0)); long long* o; CK(cudaMalloc(&o, 65536)); float4* big; CK(cudaMalloc(&big, 32 << 20)); CK(cudaMemset(big, 0, 32 << 20));
    std::vector<long long> v(sms * 2);
    auto med = [&](auto&& run, int warm) {   // warm: 0 hot, 1 other code ran, 2 and L2 flushed
        std::vector<double> d; for (int r = 0; r < 14; ++r) { if (warm >= 1) { code_k<1024, 7><<<sms, 32>>>(o + 1024, 1.f, 0.f); code_k<1024, 8><<<sms, 32>>>(o + 1024, 1.f, 0.f); } if (warm == 2) flush_k<<<sms, 1024>>>(big, 2 << 20, (float*) (o + 2048)); run(); CK(cudaMemcpy(v.data(), o, v.size() * 8, cudaMemcpyDeviceToHost)); if (r < 2) continue; std::vector<long long> c; for (int i = 0; i < sms; ++i) c.push_back(v[2 * i]); std::sort(c.begin(), c.end()); d.push_back((double) c[c.size() / 2]); }
        std::sort(d.begin(), d.end()); return d[d.size() / 2];
    };
    printf("%s, %d SMs; clocks from first to last instruction, median SM\n", pr.name, sms);
#define ROW(N8) { auto f = [&] { code_k<N8, 0><<<sms, 32>>>(o, 1.f, 0.f); }; const double h = med(f, 0), l = med(f, 1), c = med(f, 2); printf("%5d instructions (%3d KB): hot %6.0f, code in L2 %6.0f, cold %6.0f: %.1f clocks per instruction line of 128 bytes, %.1f us at 1.65 GHz\n", N8 * 8, N8 * 8 * 16 / 1024, h, l, c, (c - h) / (N8 * 8 / 8.0), (c - h) / 1650.0); }
    ROW(8) ROW(16) ROW(32) ROW(64) ROW(128) ROW(256) ROW(512)
}
