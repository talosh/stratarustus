// gpu_hw.cu - M0.2 GPU / PCIe characterisation for the 2x P5000 box. Prints one JSON object to stdout.
//
// build: nvcc -O3 -arch=sm_61 -std=c++17 -o gpu_hw gpu_hw.cu
// run:   ./gpu_hw [--quick]        (both GPUs must be idle)
//
// Sections:
//   topology   : device props, P2P capability
//   pcie       : H2D / D2H, pageable vs pinned, 4 KiB .. 256 MiB, per GPU; bidirectional; both GPUs at once
//   latency    : small-copy round trip (cudaMemcpyAsync + sync), 4 B .. 64 KiB
//   xgpu       : GPU0 -> GPU1 32 KiB exchange: (a) cudaMemcpyPeerAsync, (b) D2H + H2D through pinned host,
//                (c) zero-copy: kernel on GPU0 writes a mapped pinned buffer + flag, persistent kernel on GPU1 polls it
//   dram       : device read / copy bandwidth
//   compute    : FP32 FMA and DP4A throughput
//   launch     : kernel launch throughput, launch+sync latency, CUDA graph per-node cost
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(1); } } while (0)

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static bool g_quick = false;
static std::string J;  // json output
static bool first_in_obj = true;
static void jkey(const char* k) { if (!first_in_obj) J += ","; first_in_obj = false; J += "\""; J += k; J += "\":"; }
static void jnum(const char* k, double v) { char b[64]; snprintf(b, sizeof b, "%.6g", v); jkey(k); J += b; }
static void jstr(const char* k, const char* v) { jkey(k); J += "\""; J += v; J += "\""; }
static void jopen(const char* k) { jkey(k); J += "{"; first_in_obj = true; }
static void jclose() { J += "}"; first_in_obj = false; }
static void jarr_open(const char* k) { jkey(k); J += "["; first_in_obj = true; }
static void jarr_close() { J += "]"; first_in_obj = false; }
static void jobj_in_arr() { if (!first_in_obj) J += ","; first_in_obj = true; J += "{"; }

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

// ------------------------------------------------------------------ pcie bandwidth
static double copy_bw(int dev, size_t bytes, bool pinned, cudaMemcpyKind kind, int reps) {
    CK(cudaSetDevice(dev));
    void* d; CK(cudaMalloc(&d, bytes));
    void* h;
    if (pinned) CK(cudaHostAlloc(&h, bytes, cudaHostAllocPortable)); else { h = aligned_alloc(4096, bytes); memset(h, 1, bytes); }
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    auto one = [&]() {
        if (kind == cudaMemcpyHostToDevice) CK(cudaMemcpyAsync(d, h, bytes, kind, s)); else CK(cudaMemcpyAsync(h, d, bytes, kind, s));
    };
    one(); CK(cudaStreamSynchronize(s));
    std::vector<double> t;
    for (int r = 0; r < reps; r++) { double t0 = now(); one(); CK(cudaStreamSynchronize(s)); t.push_back(now() - t0); }
    CK(cudaStreamDestroy(s)); CK(cudaFree(d));
    if (pinned) CK(cudaFreeHost(h)); else free(h);
    return bytes / median(t) / 1e9;
}

// both directions at once on one GPU, or H2D on both GPUs at once
static double concurrent_bw(int devA, cudaMemcpyKind kA, int devB, cudaMemcpyKind kB, size_t bytes, int reps) {
    void *dA, *dB, *hA, *hB; cudaStream_t sA, sB;
    CK(cudaSetDevice(devA)); CK(cudaMalloc(&dA, bytes)); CK(cudaStreamCreateWithFlags(&sA, cudaStreamNonBlocking));
    CK(cudaSetDevice(devB)); CK(cudaMalloc(&dB, bytes)); CK(cudaStreamCreateWithFlags(&sB, cudaStreamNonBlocking));
    CK(cudaHostAlloc(&hA, bytes, cudaHostAllocPortable)); CK(cudaHostAlloc(&hB, bytes, cudaHostAllocPortable));
    auto go = [&]() {
        CK(cudaSetDevice(devA));
        if (kA == cudaMemcpyHostToDevice) CK(cudaMemcpyAsync(dA, hA, bytes, kA, sA)); else CK(cudaMemcpyAsync(hA, dA, bytes, kA, sA));
        CK(cudaSetDevice(devB));
        if (kB == cudaMemcpyHostToDevice) CK(cudaMemcpyAsync(dB, hB, bytes, kB, sB)); else CK(cudaMemcpyAsync(hB, dB, bytes, kB, sB));
        CK(cudaStreamSynchronize(sA)); CK(cudaStreamSynchronize(sB));
    };
    go();
    std::vector<double> t;
    for (int r = 0; r < reps; r++) { double t0 = now(); go(); t.push_back(now() - t0); }
    CK(cudaFreeHost(hA)); CK(cudaFreeHost(hB));
    CK(cudaSetDevice(devA)); CK(cudaFree(dA)); CK(cudaStreamDestroy(sA));
    CK(cudaSetDevice(devB)); CK(cudaFree(dB)); CK(cudaStreamDestroy(sB));
    return 2.0 * bytes / median(t) / 1e9;  // aggregate GB/s
}

// ------------------------------------------------------------------ small-copy latency
static double copy_latency_us(int dev, size_t bytes, cudaMemcpyKind kind) {
    CK(cudaSetDevice(dev));
    void *d, *h; CK(cudaMalloc(&d, 1 << 20)); CK(cudaHostAlloc(&h, 1 << 20, cudaHostAllocPortable));
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::vector<double> t;
    for (int r = 0; r < (g_quick ? 200 : 2000); r++) {
        double t0 = now();
        if (kind == cudaMemcpyHostToDevice) CK(cudaMemcpyAsync(d, h, bytes, kind, s)); else CK(cudaMemcpyAsync(h, d, bytes, kind, s));
        CK(cudaStreamSynchronize(s));
        t.push_back(now() - t0);
    }
    CK(cudaStreamDestroy(s)); CK(cudaFree(d)); CK(cudaFreeHost(h));
    return median(t) * 1e6;
}

// ------------------------------------------------------------------ cross-GPU exchange
__global__ void k_write_flag(float* __restrict__ dst, const float* __restrict__ src, int n, volatile int* flag, int seq) {
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && blockIdx.x == 0) { *flag = seq; __threadfence_system(); }
}
// persistent poller on the other GPU: waits for flag==seq, copies payload in, writes ack=seq
__global__ void k_poll(float* __restrict__ dst, const volatile float* src, int n, volatile int* flag, volatile int* ack, int iters) {
    for (int seq = 1; seq <= iters; seq++) {
        if (threadIdx.x == 0) { while (*flag != seq) {} }
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) { *ack = seq; __threadfence_system(); }
    }
}

static void xgpu(size_t bytes) {
    int n = (int)(bytes / 4), iters = g_quick ? 200 : 2000;
    int can01 = 0, can10 = 0;
    CK(cudaDeviceCanAccessPeer(&can01, 0, 1)); CK(cudaDeviceCanAccessPeer(&can10, 1, 0));
    float *d0, *d1; CK(cudaSetDevice(0)); CK(cudaMalloc(&d0, bytes)); CK(cudaSetDevice(1)); CK(cudaMalloc(&d1, bytes));
    cudaStream_t s0, s1;
    CK(cudaSetDevice(0)); CK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CK(cudaSetDevice(1)); CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    jopen("xgpu"); jnum("bytes", bytes); jnum("p2p_0_to_1", can01); jnum("p2p_1_to_0", can10);
    // (a) cudaMemcpyPeerAsync (driver stages through host when no P2P)
    {
        std::vector<double> t;
        for (int r = 0; r < iters; r++) { double t0 = now(); CK(cudaMemcpyPeerAsync(d1, 1, d0, 0, bytes, s0)); CK(cudaStreamSynchronize(s0)); t.push_back(now() - t0); }
        jnum("peer_copy_us", median(t) * 1e6);
    }
    // (b) explicit D2H on GPU0 + H2D on GPU1 through one pinned buffer, host-synchronised
    {
        void* h; CK(cudaHostAlloc(&h, bytes, cudaHostAllocPortable));
        std::vector<double> t;
        for (int r = 0; r < iters; r++) {
            double t0 = now();
            CK(cudaSetDevice(0)); CK(cudaMemcpyAsync(h, d0, bytes, cudaMemcpyDeviceToHost, s0)); CK(cudaStreamSynchronize(s0));
            CK(cudaSetDevice(1)); CK(cudaMemcpyAsync(d1, h, bytes, cudaMemcpyHostToDevice, s1)); CK(cudaStreamSynchronize(s1));
            t.push_back(now() - t0);
        }
        jnum("host_staged_us", median(t) * 1e6);
        CK(cudaFreeHost(h));
    }
    // (c) zero-copy: GPU0 kernel writes mapped host memory + flag; GPU1 persistent kernel polls; host waits for ack
    {
        float* hbuf; int* hflag;
        CK(cudaHostAlloc(&hbuf, bytes, cudaHostAllocPortable | cudaHostAllocMapped));
        CK(cudaHostAlloc(&hflag, 2 * sizeof(int), cudaHostAllocPortable | cudaHostAllocMapped));
        hflag[0] = 0; hflag[1] = 0;
        float *g0buf, *g1buf; int *g0flag, *g1flag;
        CK(cudaSetDevice(0)); CK(cudaHostGetDevicePointer(&g0buf, hbuf, 0)); CK(cudaHostGetDevicePointer(&g0flag, hflag, 0));
        CK(cudaSetDevice(1)); CK(cudaHostGetDevicePointer(&g1buf, hbuf, 0)); CK(cudaHostGetDevicePointer(&g1flag, hflag, 0));
        CK(cudaSetDevice(1));
        k_poll<<<1, 256, 0, s1>>>(d1, g1buf, n, g1flag, g1flag + 1, iters);
        CK(cudaGetLastError());
        volatile int* ack = hflag + 1;
        std::vector<double> t;
        CK(cudaSetDevice(0));
        for (int seq = 1; seq <= iters; seq++) {
            double t0 = now();
            k_write_flag<<<8, 256, 0, s0>>>(g0buf, d0, n, g0flag, seq);
            while (*ack != seq) {}
            t.push_back(now() - t0);
        }
        CK(cudaStreamSynchronize(s0)); CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(s1));
        jnum("zero_copy_flag_us", median(t) * 1e6);  // includes one kernel launch on GPU0
        CK(cudaFreeHost(hbuf)); CK(cudaFreeHost(hflag));
    }
    // (d) P2P enabled: copy engine peer copy, and a kernel on GPU0 writing straight into GPU1 memory + a flag in
    //     GPU1 memory that a persistent GPU1 kernel polls (no host in the loop except the launch on GPU0)
    if (can01 && can10) {
        CK(cudaSetDevice(0)); cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
        CK(cudaSetDevice(1)); cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
        jnum("peer_enable_ok", e0 == cudaSuccess && e1 == cudaSuccess);
        if (e0 == cudaSuccess && e1 == cudaSuccess) {
            std::vector<double> t;
            CK(cudaSetDevice(0));
            for (int r = 0; r < iters; r++) { double t0 = now(); CK(cudaMemcpyPeerAsync(d1, 1, d0, 0, bytes, s0)); CK(cudaStreamSynchronize(s0)); t.push_back(now() - t0); }
            jnum("p2p_copy_us", median(t) * 1e6);
            for (size_t big : {(size_t)1 << 20, (size_t)64 << 20}) {
                float *a, *b; CK(cudaSetDevice(0)); CK(cudaMalloc(&a, big)); CK(cudaSetDevice(1)); CK(cudaMalloc(&b, big)); CK(cudaSetDevice(0));
                CK(cudaMemcpyPeerAsync(b, 1, a, 0, big, s0)); CK(cudaStreamSynchronize(s0));
                double t0 = now(); for (int r = 0; r < 20; r++) CK(cudaMemcpyPeerAsync(b, 1, a, 0, big, s0)); CK(cudaStreamSynchronize(s0));
                char k[48]; snprintf(k, sizeof k, "p2p_bw_%zuk_gbs", big >> 10); jnum(k, 20.0 * big / (now() - t0) / 1e9);
                CK(cudaFree(a)); CK(cudaSetDevice(1)); CK(cudaFree(b)); CK(cudaSetDevice(0));
            }
            // kernel-to-kernel: GPU0 writes payload + flag into GPU1 memory; GPU1 polls its own memory; GPU1 acks into GPU0 memory
            int *f1, *ack0; float* land1;
            CK(cudaSetDevice(1)); CK(cudaMalloc(&f1, 64)); CK(cudaMemset(f1, 0, 64)); CK(cudaMalloc(&land1, bytes));
            CK(cudaSetDevice(0)); CK(cudaMalloc(&ack0, 64)); CK(cudaMemset(ack0, 0, 64));
            int* hack; CK(cudaHostAlloc(&hack, 64, cudaHostAllocPortable | cudaHostAllocMapped)); *hack = 0;
            int* dack; CK(cudaHostGetDevicePointer(&dack, hack, 0));
            CK(cudaSetDevice(1));
            k_poll<<<1, 256, 0, s1>>>(d1, land1, n, f1, dack, iters);   // ack goes to host-mapped memory
            CK(cudaGetLastError());
            t.clear();
            CK(cudaSetDevice(0));
            volatile int* hv = hack;
            for (int seq = 1; seq <= iters; seq++) {
                double t0 = now();
                k_write_flag<<<8, 256, 0, s0>>>(land1, d0, n, f1, seq);
                while (*hv != seq) {}
                t.push_back(now() - t0);
            }
            CK(cudaStreamSynchronize(s0)); CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(s1));
            jnum("p2p_kernel_flag_us", median(t) * 1e6);   // launch on GPU0 + P2P write + GPU1 poll + mapped ack
            CK(cudaFree(f1)); CK(cudaFree(land1)); CK(cudaSetDevice(0)); CK(cudaFree(ack0)); CK(cudaFreeHost(hack));
        }
    }
    jclose();
    CK(cudaSetDevice(0)); CK(cudaFree(d0)); CK(cudaStreamDestroy(s0));
    CK(cudaSetDevice(1)); CK(cudaFree(d1)); CK(cudaStreamDestroy(s1));
}

// ------------------------------------------------------------------ dram / compute
__global__ void k_read(const float4* __restrict__ p, size_t n, float* out) {
    float4 a = make_float4(0, 0, 0, 0);
    for (size_t i = threadIdx.x + (size_t)blockIdx.x * blockDim.x; i < n; i += (size_t)blockDim.x * gridDim.x) {
        float4 v = __ldg(p + i); a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
    }
    if (a.x + a.y + a.z + a.w == 12345.f) *out = a.x;
}
__global__ void k_copy(const float4* __restrict__ s, float4* __restrict__ d, size_t n) {
    for (size_t i = threadIdx.x + (size_t)blockIdx.x * blockDim.x; i < n; i += (size_t)blockDim.x * gridDim.x) d[i] = s[i];
}
__global__ void k_fma(float* out, int iters) {
    float a = threadIdx.x, b = 1.0001f, c = 0.9999f, d = a + 1, e = a + 2, f = a + 3, g = a + 4, h = a + 5;
    for (int i = 0; i < iters; i++) {
        a = fmaf(a, b, c); d = fmaf(d, b, c); e = fmaf(e, b, c); f = fmaf(f, b, c);
        g = fmaf(g, b, c); h = fmaf(h, b, c); b = fmaf(b, c, a * 1e-30f); c = fmaf(c, b, d * 1e-30f);
    }
    if (a + d + e + f + g + h == 1.f) *out = a;
}
__global__ void k_dp4a(int* out, int iters) {
    int a = threadIdx.x, b = 0x01020304, c0 = 0, c1 = 1, c2 = 2, c3 = 3, c4 = 4, c5 = 5, c6 = 6, c7 = 7;
    for (int i = 0; i < iters; i++) {
        c0 = __dp4a(a, b, c0); c1 = __dp4a(a, b, c1); c2 = __dp4a(a, b, c2); c3 = __dp4a(a, b, c3);
        c4 = __dp4a(a, b, c4); c5 = __dp4a(a, b, c5); c6 = __dp4a(a, b, c6); c7 = __dp4a(a, b, c7);
    }
    if (c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7 == 1) *out = c0;
}
__global__ void k_empty() {}

static void dram_compute(int dev) {
    CK(cudaSetDevice(dev));
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, dev));
    int blocks = p.multiProcessorCount * 8;
    size_t bytes = (size_t)2 << 30, n = bytes / 16;
    float4 *a, *b; float* o; CK(cudaMalloc(&a, bytes)); CK(cudaMalloc(&b, bytes)); CK(cudaMalloc(&o, 64));
    CK(cudaMemset(a, 0, bytes));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto timed = [&](auto f, int reps) { f(); CK(cudaDeviceSynchronize()); std::vector<double> t;
        for (int r = 0; r < reps; r++) { CK(cudaEventRecord(e0)); f(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); t.push_back(ms / 1e3); } return median(t); };
    double tr = timed([&] { k_read<<<blocks, 256>>>(a, n, o); }, 10);
    double tc = timed([&] { k_copy<<<blocks, 256>>>(a, b, n); }, 10);
    int it = 4096, th = 256, bl = p.multiProcessorCount * 32;
    double tf = timed([&] { k_fma<<<bl, th>>>(o, it); }, 5);
    double td = timed([&] { k_dp4a<<<bl, th>>>((int*)o, it); }, 5);
    jnum("dram_read_gbs", bytes / tr / 1e9);
    jnum("dram_copy_gbs", 2.0 * bytes / tc / 1e9);
    jnum("fp32_tflops", 2.0 * 8 * it * (double)bl * th / tf / 1e12);   // 8 FMA per iter (6 + 2 chained)
    jnum("dp4a_tops", 8.0 * 8 * it * (double)bl * th / td / 1e12);      // dp4a = 4 mul + 4 add
    // launch
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    int N = g_quick ? 2000 : 20000;
    double t0 = now(); for (int i = 0; i < N; i++) k_empty<<<1, 32, 0, s>>>(); CK(cudaStreamSynchronize(s));
    jnum("launch_async_us", (now() - t0) / N * 1e6);
    std::vector<double> t;
    for (int i = 0; i < (g_quick ? 200 : 2000); i++) { double a0 = now(); k_empty<<<1, 32, 0, s>>>(); CK(cudaStreamSynchronize(s)); t.push_back(now() - a0); }
    jnum("launch_sync_us", median(t) * 1e6);
    // graph with 100 empty kernels
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < 100; i++) k_empty<<<1, 32, 0, s>>>();
    CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s));
    int G = g_quick ? 50 : 500;
    t0 = now(); for (int i = 0; i < G; i++) CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s));
    jnum("graph_per_node_us", (now() - t0) / G / 100 * 1e6);
    t.clear();
    for (int i = 0; i < (g_quick ? 50 : 500); i++) { double a0 = now(); CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s)); t.push_back(now() - a0); }
    jnum("graph100_launch_sync_us", median(t) * 1e6);
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); CK(cudaStreamDestroy(s));
    CK(cudaFree(a)); CK(cudaFree(b)); CK(cudaFree(o));
}

// --sustain S: memory-bound load on every GPU for S seconds (the runner samples nvidia-smi meanwhile)
static int sustain(int secs) {
    int ndev; CK(cudaGetDeviceCount(&ndev));
    std::vector<float4*> buf(ndev); std::vector<float*> o(ndev); std::vector<cudaStream_t> st(ndev);
    size_t bytes = (size_t)2 << 30;
    for (int d = 0; d < ndev; d++) { CK(cudaSetDevice(d)); CK(cudaMalloc(&buf[d], bytes)); CK(cudaMalloc(&o[d], 64));
        CK(cudaMemset(buf[d], 0, bytes)); CK(cudaStreamCreateWithFlags(&st[d], cudaStreamNonBlocking)); }
    double t0 = now(); long n = 0;
    while (now() - t0 < secs) {
        for (int d = 0; d < ndev; d++) { CK(cudaSetDevice(d)); k_read<<<20 * 8, 256, 0, st[d]>>>(buf[d], bytes / 16, o[d]); }
        for (int d = 0; d < ndev; d++) CK(cudaStreamSynchronize(st[d]));
        n++;
    }
    printf("{\"tool\":\"gpu_hw_sustain\",\"secs\":%d,\"avg_read_gbs_per_gpu\":%.1f}\n", secs, n * (double)bytes / (now() - t0) / 1e9);
    return 0;
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; i++) if (!strcmp(argv[i], "--quick")) g_quick = true;
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], "--sustain")) return sustain(atoi(argv[i + 1]));
    int ndev; CK(cudaGetDeviceCount(&ndev));
    int rt, drv; CK(cudaRuntimeGetVersion(&rt)); CK(cudaDriverGetVersion(&drv));
    J += "{"; first_in_obj = true;
    jstr("tool", "gpu_hw"); jnum("cuda_runtime", rt); jnum("cuda_driver", drv); jnum("quick", g_quick);
    jarr_open("devices");
    for (int d = 0; d < ndev; d++) {
        cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, d));
        char bus[32]; snprintf(bus, sizeof bus, "%04x:%02x:%02x.0", p.pciDomainID, p.pciBusID, p.pciDeviceID);
        jobj_in_arr();
        jnum("index", d); jstr("name", p.name); jstr("pci", bus); jnum("sm_count", p.multiProcessorCount);
        jnum("cc", p.major * 10 + p.minor); jnum("mem_mib", p.totalGlobalMem >> 20); jnum("l2_kib", p.l2CacheSize >> 10);
        jnum("smem_per_block_optin", p.sharedMemPerBlockOptin); jnum("regs_per_sm", p.regsPerMultiprocessor);
        jnum("clock_khz", p.clockRate); jnum("mem_clock_khz", p.memoryClockRate); jnum("bus_width", p.memoryBusWidth);
        jnum("async_engines", p.asyncEngineCount);
        // pcie
        jarr_open("pcie");
        std::vector<size_t> sizes = {4 << 10, 64 << 10, 1 << 20, 16 << 20, 256 << 20};
        if (g_quick) sizes = {64 << 10, 16 << 20};
        for (size_t sz : sizes) {
            int reps = sz >= (16 << 20) ? 20 : 200;
            jobj_in_arr(); jnum("bytes", sz);
            jnum("h2d_pinned_gbs", copy_bw(d, sz, true, cudaMemcpyHostToDevice, reps));
            jnum("d2h_pinned_gbs", copy_bw(d, sz, true, cudaMemcpyDeviceToHost, reps));
            jnum("h2d_pageable_gbs", copy_bw(d, sz, false, cudaMemcpyHostToDevice, reps));
            jnum("d2h_pageable_gbs", copy_bw(d, sz, false, cudaMemcpyDeviceToHost, reps));
            jclose();
        }
        jarr_close();
        jarr_open("latency");
        for (size_t sz : {4ul, 4096ul, 32768ul, 65536ul}) {
            jobj_in_arr(); jnum("bytes", sz);
            jnum("h2d_us", copy_latency_us(d, sz, cudaMemcpyHostToDevice)); jnum("d2h_us", copy_latency_us(d, sz, cudaMemcpyDeviceToHost));
            jclose();
        }
        jarr_close();
        jnum("bidir_pinned_256m_gbs", concurrent_bw(d, cudaMemcpyHostToDevice, d, cudaMemcpyDeviceToHost, 256 << 20, 10));
        dram_compute(d);
        jclose();
    }
    jarr_close();
    if (ndev >= 2) {
        jnum("both_gpus_h2d_256m_gbs", concurrent_bw(0, cudaMemcpyHostToDevice, 1, cudaMemcpyHostToDevice, 256 << 20, 10));
        jnum("both_gpus_d2h_256m_gbs", concurrent_bw(0, cudaMemcpyDeviceToHost, 1, cudaMemcpyDeviceToHost, 256 << 20, 10));
        xgpu(32 << 10);
    }
    J += "}";
    puts(J.c_str());
    return 0;
}
