// Tests only: takes SMs and memory bandwidth away for as long as it runs, so that a big card measures like a smaller one. An RTX 6000 (72 SMs, 672 GB/s) with 24 SMs and
// 224 GB/s taken is close to an RTX 5000 (48 SMs, 448 GB/s). WM_SMS=48 makes launches the shape they have there.
#include <cstdint>
// A block has as many threads as an SM holds, so no block of another kernel gets onto its SM.
__global__ void __launch_bounds__(1024) ballast_k(const volatile int* __restrict__ stop, const uint4* __restrict__ m, uint32_t words, int cycles, uint32_t* __restrict__ sink) {
    __shared__ int off;
    __shared__ uint32_t wide[33 * 256];   // how an SM's 96 KB are split into L1 and shared memory is the same for kernels that run at a time: with less, those beside it get half their blocks (NM87)
    if (words == 0) sink[threadIdx.x] = wide[threadIdx.x];
    uint32_t at = blockIdx.x * 1024 + threadIdx.x, x = 0;
    if (threadIdx.x == 0) off = 0;
    __syncthreads();
    long long next = clock64();
    while (!off) {
        for (int i = 0; i < 512; ++i, at += gridDim.x * 1024) {
            x ^= m[at % words].x;
            next += cycles;
            while (clock64() < next)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                __nanosleep(200)
#endif
                ;
        }
        if (threadIdx.x == 0 && *stop) off = 1;
        __syncthreads();
        if (clock64() > next + 1000000) next = clock64();
    }
    if (x == 0x12345678u) sink[blockIdx.x] = x;
}
extern "C" int wm_ballast(const int* stop, const void* m, uint32_t bytes, int sms, int cycles, void* sink, void* s) {
    ballast_k<<<sms, 1024, 0, (cudaStream_t) s>>>(stop, (const uint4*) m, bytes / 16, cycles, (uint32_t*) sink);
    return (int) cudaGetLastError();
}
