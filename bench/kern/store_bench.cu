// T128: what it costs to store a window's results in the other card's memory over NVLink, by the size of a store: the T rows of 2,048 floats of one exchange, from
// 72 blocks of 16 warps at the end of a kernel. A warp instruction leaves as one packet per 32 bytes it touches, so scattered values are a packet each.
//   build: nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -mno-avx -o target/store_bench bench/kern/store_bench.cu      run with both cards visible
#include <chrono>
#include <cstdio>
#include <cstdlib>
#define CK(x) do { auto r_ = (x); if (r_ != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(r_)); exit(1); } } while (0)
constexpr int D = 2048;
// W: consecutive floats a store covers (1, 2: as 64-bit values with a tag, 8)
template <int W, bool TAG>
__global__ void put_k(float* p, int t, float v) {
    const int per = blockDim.x / 32, lane = threadIdx.x & 31, w = blockIdx.x * per + (threadIdx.x >> 5), warps = gridDim.x * per;
    // the values are dealt out to the warps in turn; a warp instruction stores 32 / W pieces that lie apart
    const int pieces = t * D / W;
    for (int n = lane / W; w + n * warps < pieces || (lane / W && w < pieces); n += 32 / W) {
        const int q = w + n * warps;
        if (q >= pieces) break;
        if (TAG) ((volatile long long*) p)[q * W + lane % W] = (long long) q << 32 | (unsigned) __float_as_int(v);
        else p[q * W + lane % W] = v + q;
    }
}
// one launch of a chain of N in a graph, as a window runs them
template <int W, bool TAG> static double run(float* p, int t) {
    constexpr int N = 400; double best = 1e9;
    cudaStream_t st; cudaGraph_t g; cudaGraphExec_t x;
    CK(cudaStreamCreate(&st)); CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    for (int i = 0; i < N; ++i) put_k<W, TAG><<<72, 512, 0, st>>>(p, t, (float) i);
    CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&x, g, 0));
    for (int r = 0; r < 12; ++r) {
        CK(cudaStreamSynchronize(st)); const auto a = std::chrono::steady_clock::now();
        CK(cudaGraphLaunch(x, st));
        CK(cudaStreamSynchronize(st)); const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / N;
        if (us < best) best = us;
    }
    CK(cudaGraphExecDestroy(x)); CK(cudaGraphDestroy(g)); CK(cudaStreamDestroy(st));
    return best;
}
int main() {
    float *own, *other;
    CK(cudaSetDevice(1)); CK(cudaMalloc(&other, 8 * D * 8)); CK(cudaSetDevice(0)); CK(cudaMalloc(&own, 8 * D * 8)); CK(cudaDeviceEnablePeerAccess(1, 0));
    printf("rows | own memory, 4 B | over the link: 4 B  8 B  16 B  32 B | 8 B with a tag, single  in fours (32 B)   (us per launch)\n");
    for (int t : {1, 2, 3, 4, 8})
        printf("%4d | %6.2f | %6.2f %6.2f %6.2f %6.2f | %6.2f %6.2f\n", t, run<1, false>(own, t), run<1, false>(other, t), run<2, false>(other, t), run<4, false>(other, t), run<8, false>(other, t),
               run<1, true>(other, t), run<4, true>(other, t));
}
