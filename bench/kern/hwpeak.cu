// Q6F: measured instruction throughput on this GPU (empirical performance model for the kernel campaign).
// build: nvcc -O3 -arch=sm_61 -o target/q6f/hwpeak bench/kern/hwpeak.cu ; run: target/q6f/hwpeak
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>

constexpr int IT = 4096, CH = 8;

__global__ void k_dp4a(int* o, int a) {
    int v[CH];
    for (int c = 0; c < CH; ++c) v[c] = threadIdx.x + c;
    for (int i = 0; i < IT; ++i)
#pragma unroll
        for (int c = 0; c < CH; ++c) v[c] = __dp4a(v[c], a, v[c]);
    int s = 0;
    for (int c = 0; c < CH; ++c) s += v[c];
    if (s == 0x12345) o[0] = s;
}
__global__ void k_ffma(float* o, float a) {
    float v[CH];
    for (int c = 0; c < CH; ++c) v[c] = threadIdx.x + c;
    for (int i = 0; i < IT; ++i)
#pragma unroll
        for (int c = 0; c < CH; ++c) v[c] = fmaf(v[c], a, v[c]);
    float s = 0;
    for (int c = 0; c < CH; ++c) s += v[c];
    if (s == 1.2345f) o[0] = s;
}
__global__ void k_i2f(float* o, int a) {
    float v[CH];
    for (int c = 0; c < CH; ++c) v[c] = 0;
    for (int i = 0; i < IT; ++i)
#pragma unroll
        for (int c = 0; c < CH; ++c) v[c] += (float) (i * a + c);
    float s = 0;
    for (int c = 0; c < CH; ++c) s += v[c];
    if (s == 1.2345f) o[0] = s;
}
__global__ void k_i2f_magic(float* o, int a) {
    float v[CH];
    for (int c = 0; c < CH; ++c) v[c] = 0;
    for (int i = 0; i < IT; ++i)
#pragma unroll
        for (int c = 0; c < CH; ++c) v[c] += __int_as_float(0x4B400000 + ((i * a + c) & 0xfffff)) - 12582912.f;
    float s = 0;
    for (int c = 0; c < CH; ++c) s += v[c];
    if (s == 1.2345f) o[0] = s;
}
// shared loads: MODE 0 = LDS.128, 4 distinct addresses per warp (lane & 3), broadcast (the expert kernel's pattern)
//               MODE 1 = LDS.128, 32 distinct consecutive addresses; MODE 2 = LDS.32 consecutive; MODE 3 = LDS.32 broadcast
template <int MODE>
__global__ void k_lds(int* o, int sh) {
    __shared__ int4 s[1024];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) s[i] = make_int4(i, i + 1, i + 2, i + 3);
    __syncthreads();
    int acc = 0;
    const int l = threadIdx.x & 31;
    for (int i = 0; i < IT; ++i) {
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            const int idx = ((i * CH + c) * 8 + (MODE == 0 ? (l & 3) : MODE == 3 ? 0 : l)) & 1023;
            if (MODE <= 1) {
                const int4 v = s[(idx ^ sh) & 1023];
                acc += v.x ^ v.y ^ v.z ^ v.w;
            } else {
                acc += ((const int*) s)[(idx ^ sh) & 4095];
            }
        }
    }
    if (acc == 0x12345) o[0] = acc;
}
__global__ void k_copy(const int4* __restrict__ a, int4* __restrict__ b, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) b[i] = __ldg(a + i);
}

template <typename F> float run(F f) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    f();
    cudaDeviceSynchronize();
    float best = 1e9;
    for (int r = 0; r < 5; ++r) {
        cudaEventRecord(a);
        f();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float m;
        cudaEventElapsedTime(&m, a, b);
        best = m < best ? m : best;
    }
    return best;
}

int main() {
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    int clk = 0;
    cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);
    const int sms = p.multiProcessorCount, blocks = sms * 8, thr = 256;
    const double ops = (double) blocks * thr * IT * CH;  // thread-ops
    void* o;
    cudaMalloc(&o, 64);
    auto rep = [&](const char* name, float ms) {
        const double per_s = ops / (ms * 1e-3);
        printf("%-28s %8.3f ms  %7.1f G thread-op/s  %6.1f per clk per SM (at %d MHz nominal)\n", name, ms, per_s / 1e9, per_s / sms / (clk * 1e3), clk / 1000);
    };
    printf("%s, %d SMs\n", p.name, sms);
    rep("IDP4A (dp4a)", run([&] { k_dp4a<<<blocks, thr>>>((int*) o, 3); }));
    rep("FFMA", run([&] { k_ffma<<<blocks, thr>>>((float*) o, 1.0001f); }));
    rep("I2F (+FADD)", run([&] { k_i2f<<<blocks, thr>>>((float*) o, 3); }));
    rep("magic i2f (IADD+FADD+FADD)", run([&] { k_i2f_magic<<<blocks, thr>>>((float*) o, 3); }));
    rep("LDS.128 4-addr broadcast", run([&] { k_lds<0><<<blocks, thr>>>((int*) o, 0); }));
    rep("LDS.128 32 distinct", run([&] { k_lds<1><<<blocks, thr>>>((int*) o, 0); }));
    rep("LDS.32 32 distinct", run([&] { k_lds<2><<<blocks, thr>>>((int*) o, 0); }));
    rep("LDS.32 broadcast", run([&] { k_lds<3><<<blocks, thr>>>((int*) o, 0); }));
    const size_t n = (size_t) 256 << 20;
    int4 *a, *b;
    cudaMalloc(&a, n);
    cudaMalloc(&b, n);
    const float ms = run([&] { k_copy<<<sms * 16, 256>>>(a, b, n / 16); });
    printf("%-28s %8.3f ms  %7.1f GB/s (read + write)\n", "DRAM copy 256 MiB", ms, 2.0 * n / (ms * 1e-3) / 1e9);
    return 0;
}
