// Tests only: takes SMs and memory bandwidth away until `*stop` reaches `mine` or `most` cycles have passed, so that a big card measures like a smaller one. An RTX 6000 (72 SMs, 672 GB/s) with 24 SMs and
// 224 GB/s taken is close to an RTX 5000 (48 SMs, 448 GB/s). WM_SMS=48 makes launches the shape they have there.
#include <cstdint>
// A block has as many threads as an SM holds, so no block of another kernel gets onto its SM.
// `*here` = mine once every block runs (`count`: blocks started so far): work that starts before that may take the SMs this kernel needs whole. If that work then waits for something behind this
// kernel, nothing moves any more: no block of a later kernel starts before all of this one's have (NM114, `bench/nemochonk/hold3.cu`).
__global__ void __launch_bounds__(1024) ballast_k(const volatile int* __restrict__ stop, int mine, const uint4* __restrict__ m, uint32_t words, int cycles, long long most, uint32_t* __restrict__ sink, int* count,
                                                  volatile int* here) {
    __shared__ int off;
    __shared__ uint32_t wide[33 * 256];   // how an SM's 96 KB are split into L1 and shared memory is the same for kernels that run at a time: with less, those beside it get half their blocks (NM87)
    if (words == 0) sink[threadIdx.x] = wide[threadIdx.x];
    uint32_t at = blockIdx.x * 1024 + threadIdx.x, x = 0;
    if (threadIdx.x == 0) {
        off = 0;
        if ((atomicAdd(count, 1) + 1) % gridDim.x == 0) *here = mine;
    }
    __syncthreads();
    long long next = clock64();
    const long long end = next + most;
    while (!off) {
        for (int i = 0; i < 64; ++i, at += gridDim.x * 1024) {
            x ^= m[at % words].x;
            next += cycles;
            while (clock64() < next)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                __nanosleep(200)
#endif
                ;
        }
        if (threadIdx.x == 0 && (*stop >= mine || clock64() > end)) off = 1;
        __syncthreads();
        if (clock64() > next + 1000000) next = clock64();
    }
    if (x == 0x12345678u) sink[blockIdx.x] = x;
}
extern "C" int wm_ballast(const int* stop, int mine, const void* m, uint32_t bytes, int sms, int cycles, long long most, void* sink, int* count, int* here, void* s) {
    ballast_k<<<sms, 1024, 0, (cudaStream_t) s>>>(stop, mine, (const uint4*) m, bytes / 16, cycles, most, (uint32_t*) sink, count, here);
    return (int) cudaGetLastError();
}
