// NM123: one graph of 520 kernels, or 30 and then 490: when the first and the last kernel are through; on one stream and with a second stream beside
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
__global__ void inc(int* v) { ++*v; }
int main() {
    CK(cudaSetDevice(0)); volatile int* h; CK(cudaHostAlloc((void**) &h, 4096, cudaHostAllocMapped)); for (int i = 0; i < 1024; ++i) h[i] = 0;
    float* x; CK(cudaMalloc(&x, 1 << 20)); int* v; CK(cudaMalloc(&v, 64)); int cur = 0; CK(cudaMemcpy(v, &cur, 4, cudaMemcpyHostToDevice));
    cudaStream_t s, s2; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); CK(cudaStreamCreateWithPriority(&s2, cudaStreamNonBlocking, -1)); cudaEvent_t ev, ev2; CK(cudaEventCreate(&ev)); CK(cudaEventCreate(&ev2));
    for (int side : {0, 1}) for (int n : {20, 80}) for (int split : {0, 1, 0, 1}) {
        cudaGraphExec_t ex[2]; std::vector<int> parts = split ? std::vector<int>{30, 490} : std::vector<int>{520};
        for (size_t p = 0; p < parts.size(); ++p) {
            cudaGraph_t g; CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            if (p == 0) { inc<<<1, 1, 0, s>>>(v); flag<<<1, 1, 0, s>>>(h + 64, v); }
            for (int i = 0; i < parts[p]; ++i) {
                if (side && i % 12 == 0) { CK(cudaEventRecord(ev, s)); CK(cudaStreamWaitEvent(s2, ev, 0)); }
                if (side && i % 3 == 0) work<<<64, 128, 0, s2>>>(x + 40000, n); else work<<<256, 128, 0, s>>>(x, n);
                if (side && (i % 12 == 11 || i + 1 == parts[p])) { CK(cudaEventRecord(ev2, s2)); CK(cudaStreamWaitEvent(s, ev2, 0)); }
            }
            if (p + 1 == parts.size()) flag<<<1, 1, 0, s>>>(h + 128, v);
            CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ex[p], g, 0)); CK(cudaGraphUpload(ex[p], s)); CK(cudaStreamSynchronize(s));
        }
        std::vector<double> a, b, c;
        for (int i = 0; i < 300; ++i) {
            ++cur; auto t = C::now(); std::vector<double> z; for (size_t p = 0; p < parts.size(); ++p) CK(cudaGraphLaunch(ex[p], s)); auto t1 = C::now();
            // the first word may be there before the calls are over: another look would need a thread; so the last word counts
            while (h[128] != cur) _mm_pause(); auto t3 = C::now(); c.push_back(us(t, t1)); b.push_back(us(t, t3));
        }
        std::sort(b.begin(), b.end()); std::sort(c.begin(), c.end()); printf("%s, kernels of size %2d, %-12s calls %6.1f, all done after %7.1f us\n", side ? "two streams" : "one stream ", n, split ? "30 then 490" : "520 at once", c[150], b[150]);
    }
}
