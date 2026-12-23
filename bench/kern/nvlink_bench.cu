// NVLink check and bandwidth / latency of the two ways StrataRustus can move a partial between the cards:
//   host: card 0 writes mapped pinned host memory, card 1 reads it (today's Allreduce2 mapped mode, PCIe);
//   peer: card 0 writes card 1's memory directly (peer access), card 1 reads it locally (NVLink).
// Both ordered by CUDA events, as in the engine. Also: DMA copy bandwidth (peer vs host-staged), kernel peer read /
// write bandwidth, and an integrity check of peer writes (random words, verified on the receiving card).
//
//   nvcc -O3 -arch=sm_75 -o nvlink_bench bench/kern/nvlink_bench.cu && ./nvlink_bench
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

__global__ void copy_k(float* __restrict__ d, const float* __restrict__ s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = s[i];
}
__global__ void add_k(float* __restrict__ y, const float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}
__global__ void fill_k(unsigned* d, size_t n, unsigned seed) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < n; i += (size_t) gridDim.x * blockDim.x) {
        unsigned x = (unsigned) i * 2654435761u ^ seed;
        x ^= x >> 15; x *= 2246822519u; x ^= x >> 13;
        d[i] = x;
    }
}
__global__ void check_k(const unsigned* d, size_t n, unsigned seed, unsigned* bad) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    unsigned b = 0;
    for (; i < n; i += (size_t) gridDim.x * blockDim.x) {
        unsigned x = (unsigned) i * 2654435761u ^ seed;
        x ^= x >> 15; x *= 2246822519u; x ^= x >> 13;
        b += d[i] != x;
    }
    if (b) atomicAdd(bad, b);
}

static int grid(int n) { return (n + 255) / 256; }

static double ms_of(cudaEvent_t a, cudaEvent_t b) {
    float ms;
    CK(cudaEventSynchronize(b));
    CK(cudaEventElapsedTime(&ms, a, b));
    return ms;
}

int main() {
    int n_dev;
    CK(cudaGetDeviceCount(&n_dev));
    if (n_dev < 2) { fprintf(stderr, "two cards needed\n"); return 1; }
    for (int a = 0; a < 2; a++) {
        int ok, atom, rank, access;
        CK(cudaDeviceCanAccessPeer(&ok, a, 1 - a));
        CK(cudaDeviceGetP2PAttribute(&access, cudaDevP2PAttrAccessSupported, a, 1 - a));
        CK(cudaDeviceGetP2PAttribute(&atom, cudaDevP2PAttrNativeAtomicSupported, a, 1 - a));
        CK(cudaDeviceGetP2PAttribute(&rank, cudaDevP2PAttrPerformanceRank, a, 1 - a));
        printf("peer %d->%d: can_access %d access %d atomics %d perf_rank %d\n", a, 1 - a, ok, access, atom, rank);
    }
    CK(cudaSetDevice(0)); CK(cudaDeviceEnablePeerAccess(1, 0));
    CK(cudaSetDevice(1)); CK(cudaDeviceEnablePeerAccess(0, 0));

    const size_t big = 256u << 20;
    float *d[2], *d2[2];
    void* host;
    CK(cudaHostAlloc(&host, big, 0));
    for (int c = 0; c < 2; c++) { CK(cudaSetDevice(c)); CK(cudaMalloc(&d[c], big)); CK(cudaMalloc(&d2[c], big)); CK(cudaMemset(d[c], c + 1, big)); }

    // ---- integrity: random words written over the link, checked on the receiving card (kernel write and DMA copy)
    unsigned long long total_bad = 0, total_bytes = 0;
    for (int it = 0; it < 40; it++) {
        const int src = it & 1, dst = 1 - src;
        const size_t n = big / 4;
        unsigned* bad;
        CK(cudaSetDevice(dst)); CK(cudaMalloc(&bad, 4)); CK(cudaMemset(bad, 0, 4));
        CK(cudaSetDevice(src));
        if ((it >> 1) & 1) {                      // kernel on the source writes the peer
            fill_k<<<4096, 256>>>((unsigned*) d[dst], n, 1000u + it);
        } else {                                  // fill locally, DMA copy over
            fill_k<<<4096, 256>>>((unsigned*) d2[src], n, 1000u + it);
            CK(cudaMemcpyPeerAsync(d[dst], dst, d2[src], src, big, 0));
        }
        CK(cudaDeviceSynchronize());
        CK(cudaSetDevice(dst));
        check_k<<<4096, 256>>>((unsigned*) d[dst], n, 1000u + it, bad);
        unsigned v;
        CK(cudaMemcpy(&v, bad, 4, cudaMemcpyDeviceToHost));
        total_bad += v; total_bytes += big;
        CK(cudaFree(bad));
    }
    printf("integrity: %llu GiB over the link, %llu wrong words\n", total_bytes >> 30, total_bad);

    // ---- bandwidth
    cudaEvent_t e0, e1;
    CK(cudaSetDevice(0)); CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto run = [&](const char* name, auto f, size_t bytes) {
        f(); CK(cudaDeviceSynchronize());
        CK(cudaSetDevice(0));
        double best = 1e30;
        for (int r = 0; r < 5; r++) {
            CK(cudaSetDevice(0)); CK(cudaEventRecord(e0)); f(); CK(cudaSetDevice(0)); CK(cudaEventRecord(e1));
            double m = ms_of(e0, e1); if (m < best) best = m;
        }
        printf("%-34s %7.2f GB/s\n", name, bytes / best / 1e6);
    };
    run("DMA copy peer 0->1", [&] { CK(cudaSetDevice(0)); CK(cudaMemcpyPeerAsync(d2[1], 1, d[0], 0, big, 0)); }, big);
    run("DMA copy D2H (PCIe)", [&] { CK(cudaSetDevice(0)); CK(cudaMemcpyAsync(host, d[0], big, cudaMemcpyDeviceToHost, 0)); }, big);
    run("DMA copy H2D (PCIe)", [&] { CK(cudaSetDevice(0)); CK(cudaMemcpyAsync(d[0], host, big, cudaMemcpyHostToDevice, 0)); }, big);
    const int nk = (int) (big / 4);
    run("kernel write to peer", [&] { CK(cudaSetDevice(0)); copy_k<<<grid(nk), 256>>>(d2[1], d[0], nk); }, big);
    run("kernel read from peer", [&] { CK(cudaSetDevice(0)); copy_k<<<grid(nk), 256>>>(d2[0], d[1], nk); }, big);

    // ---- the engine's exchange: both cards put a partial of `n` floats and add the other's; chained `iters` times
    for (int n : {2048, 8192, 262144, 524288}) {
        const int iters = n > 100000 ? 50 : 500;
        float *hslot[2], *pslot[2], *x[2];
        for (int c = 0; c < 2; c++) {
            CK(cudaHostAlloc(&hslot[c], 2ul * n * 4, cudaHostAllocMapped | cudaHostAllocPortable));
            CK(cudaSetDevice(c)); CK(cudaMalloc(&x[c], n * 4)); CK(cudaMemset(x[c], 0, n * 4));
        }
        for (int c = 0; c < 2; c++) { CK(cudaSetDevice(1 - c)); CK(cudaMalloc(&pslot[c], 2ul * n * 4)); }   // card c writes, peer owns
        cudaEvent_t ready[2], a, b;
        for (int c = 0; c < 2; c++) { CK(cudaSetDevice(c)); CK(cudaEventCreate(&ready[c])); }
        CK(cudaSetDevice(0)); CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        for (int peer = 0; peer < 2; peer++) {
            float** slot = peer ? pslot : hslot;
            double best = 1e30;
            for (int rep = 0; rep < 5; rep++) {
                CK(cudaSetDevice(0)); CK(cudaEventRecord(a));
                for (int i = 0; i < iters; i++) {
                    const size_t off = (size_t) (i & 1) * n;
                    for (int c = 0; c < 2; c++) { CK(cudaSetDevice(c)); copy_k<<<grid(n), 256>>>(slot[c] + off, x[c], n); CK(cudaEventRecord(ready[c])); }
                    for (int c = 0; c < 2; c++) { CK(cudaSetDevice(c)); CK(cudaStreamWaitEvent(0, ready[1 - c])); add_k<<<grid(n), 256>>>(x[c], slot[1 - c] + off, n); }
                }
                CK(cudaSetDevice(0)); CK(cudaEventRecord(b));
                double m = ms_of(a, b); if (m < best) best = m;
                CK(cudaSetDevice(1)); CK(cudaDeviceSynchronize());
            }
            printf("exchange %7d floats, %s: %8.2f us each\n", n, peer ? "peer (NVLink)" : "mapped host   ", best * 1000 / iters);
            // the same chain captured into one two-device CUDA graph (as the engine runs it): launch cost out of the figure
            cudaStream_t s0, s1;
            cudaEvent_t join, back;
            cudaGraph_t g;
            cudaGraphExec_t ge;
            CK(cudaSetDevice(1)); CK(cudaStreamCreate(&s1)); CK(cudaEventCreateWithFlags(&back, cudaEventDisableTiming));
            CK(cudaSetDevice(0)); CK(cudaStreamCreate(&s0)); CK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
            CK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeGlobal));
            CK(cudaEventRecord(join, s0));
            CK(cudaStreamWaitEvent(s1, join, 0));
            for (int i = 0; i < iters; i++) {
                const size_t off = (size_t) (i & 1) * n;
                cudaStream_t st[2] = {s0, s1};
                for (int c = 0; c < 2; c++) { CK(cudaSetDevice(c)); copy_k<<<grid(n), 256, 0, st[c]>>>(slot[c] + off, x[c], n); CK(cudaEventRecord(ready[c], st[c])); }
                for (int c = 0; c < 2; c++) { CK(cudaSetDevice(c)); CK(cudaStreamWaitEvent(st[c], ready[1 - c], 0)); add_k<<<grid(n), 256, 0, st[c]>>>(x[c], slot[1 - c] + off, n); }
            }
            CK(cudaSetDevice(1)); CK(cudaEventRecord(back, s1));
            CK(cudaSetDevice(0)); CK(cudaStreamWaitEvent(s0, back, 0));
            CK(cudaStreamEndCapture(s0, &g));
            CK(cudaGraphInstantiate(&ge, g, 0));
            double gbest = 1e30;
            for (int rep = 0; rep < 8; rep++) {
                CK(cudaEventRecord(a, s0)); CK(cudaGraphLaunch(ge, s0)); CK(cudaEventRecord(b, s0));
                double m = ms_of(a, b); if (m < gbest) gbest = m;
            }
            printf("exchange %7d floats, %s: %8.2f us each in a CUDA graph\n", n, peer ? "peer (NVLink)" : "mapped host   ", gbest * 1000 / iters);
            CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); CK(cudaStreamDestroy(s0)); CK(cudaSetDevice(1)); CK(cudaStreamDestroy(s1));
        }
        for (int c = 0; c < 2; c++) { CK(cudaFreeHost(hslot[c])); CK(cudaSetDevice(1 - c)); CK(cudaFree(pslot[c])); CK(cudaSetDevice(c)); CK(cudaFree(x[c])); }
    }
    return 0;
}
