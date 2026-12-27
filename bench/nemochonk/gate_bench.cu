// NM123: from the host's decision to the first kernel of a graph: launched then, or launched before with a kernel that waits for a word in host memory. Two cards as in the engine: one thread each
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <xmmintrin.h>
#define CK(x) do { cudaError_t e = x; if (e) { printf("%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
using C = std::chrono::steady_clock;
static double us(C::time_point a, C::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }
__global__ void work(float* x, int n) { for (int i = 0; i < n; ++i) x[threadIdx.x] = x[threadIdx.x] * 1.0001f + 1.f; }
__global__ void flag(volatile int* f, const int* v) { *f = *v; }
__global__ void gate(volatile int* go, const int* v) { while (*go != *v) for (volatile int i = 0; i < 20; i = i + 1); __threadfence_system(); }
__global__ void inc(int* v) { ++*v; }
int main() {
    CK(cudaSetDevice(0)); volatile int* h; CK(cudaHostAlloc((void**) &h, 4096, cudaHostAllocMapped)); for (int i = 0; i < 1024; ++i) h[i] = 0;
    volatile int *go = h, *first = h + 64, *last = h + 128; float* x; CK(cudaMalloc(&x, 1 << 20)); int* v; CK(cudaMalloc(&v, 64)); int zero = 0; CK(cudaMemcpy(v, &zero, 4, cudaMemcpyHostToDevice));
    cudaStream_t s, s2; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    for (int nodes : {8, 31, 120, 490}) for (int gated : {0, 1}) {
        cudaGraph_t g; cudaGraphExec_t ex; CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        inc<<<1, 1, 0, s>>>(v); if (gated) gate<<<1, 1, 0, s>>>(go, v); flag<<<1, 1, 0, s>>>(first, v);
        for (int i = 0; i < nodes; ++i) work<<<256, 128, 0, s>>>(x, 20);
        flag<<<1, 1, 0, s>>>(last, v); CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ex, g, 0)); CK(cudaGraphUpload(ex, s)); CK(cudaStreamSynchronize(s));
        static int n = 0; std::vector<double> call, a, b; int cur; CK(cudaMemcpy(&cur, v, 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 400; ++i) {
            ++cur; auto t = C::now(), t1 = t;
            if (gated) { CK(cudaGraphLaunch(ex, s)); t1 = C::now(); while (us(t1, C::now()) < 150) _mm_pause(); t = C::now(); *go = cur; }
            else { CK(cudaGraphLaunch(ex, s)); t1 = C::now(); }
            // from the decision to the first kernel's word, and to the last's
            while (*first != cur) _mm_pause(); auto t2 = C::now(); while (*last != cur) _mm_pause(); auto t3 = C::now();
            call.push_back(gated ? 0 : us(t, t1)); a.push_back(us(t, t2)); b.push_back(us(t, t3));
        }
        for (auto* q : {&call, &a, &b}) std::sort(q->begin(), q->end());
        printf("%3d kernels, %-9s call %5.1f, first kernel's word %5.1f (90%% %5.1f), last %6.1f us\n", nodes, gated ? "gated" : "launched", call[200], a[200], a[360], b[200]);
        CK(cudaStreamSynchronize(s)); CK(cudaGraphExecDestroy(ex)); CK(cudaGraphDestroy(g));
    }
}
