// index scores and selection on recorded data (WM_DUMP): current kernels against the tensor cores' and three rounds. sel_bench DIR
#include "/nvme/stratarustus-nemo/crates/wm-cuda/kernels/nemo.cu"
#undef TC
#define TC 1
__device__ __forceinline__ float pow2(int e) { return __uint_as_float((uint32_t) (e + 127) << 23); }
#include <cuda_fp16.h>
__device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}
// iscore_tc_k, qrows_k, select3_k: as in nemo_chunk.cu
#include "sel_kernels.cuh"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <glob.h>
static std::vector<char> rd(const std::string& f) { FILE* h = fopen(f.c_str(), "rb"); fseek(h, 0, 2); std::vector<char> v(ftell(h)); rewind(h); if (fread(v.data(), 1, v.size(), h) != v.size()) exit(1); fclose(h); return v; }
int main(int c, char** a) {
    glob_t g; glob((std::string(a[1]) + "/iq.*").c_str(), 0, 0, &g);
    cudaEvent_t e0, e1; cudaEventCreate(&e0), cudaEventCreate(&e1);
    auto time = [&](auto f) { std::vector<float> m; for (int i = 0; i < 15; ++i) { cudaEventRecord(e0); f(); cudaEventRecord(e1); cudaEventSynchronize(e1); float x; cudaEventElapsedTime(&x, e0, e1); m.push_back(x * 1000); } std::sort(m.begin(), m.end()); return m[7]; };
    double T[4] = {}; int files = 0, badsel = 0; double worst = 0; long differ = 0;
    for (size_t i = 0; i < g.gl_pathc; ++i) {
        std::string f = g.gl_pathv[i], tail = f.substr(f.rfind("/iq.") + 3), dir = f.substr(0, f.rfind('/')); int n = atoi(tail.substr(tail.rfind('.') + 1).c_str());
        auto q = rd(f), w = rd(dir + "/iw" + tail), k = rd(dir + "/ik" + tail);
        float *dq, *dw, *s0, *s1; uint16_t* dk; int *l0, *l1, *at, *ex; uint32_t* qh; const int st = (n + 255) / 256 * 256;
        cudaMalloc(&dq, q.size()), cudaMalloc(&dw, w.size()), cudaMalloc(&dk, k.size() + 65536), cudaMalloc(&s0, st * 32 * 4), cudaMalloc(&s1, st * 32 * 4), cudaMalloc(&l0, 32 * 2048 * 4), cudaMalloc(&l1, 32 * 2048 * 4), cudaMalloc(&at, 4), cudaMalloc(&ex, 512), cudaMalloc(&qh, 65536);
        cudaMemcpy(dq, q.data(), q.size(), cudaMemcpyHostToDevice), cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), cudaMemcpy(dk, k.data(), k.size(), cudaMemcpyHostToDevice);
        int pos = n - 32; cudaMemcpy(at, &pos, 4, cudaMemcpyHostToDevice);
        float t0 = time([&] { iscore_k<<<dim3((n + 31) / 32, 32), 256>>>(dq, dw, dk, s0, st, at); }), t1 = time([&] { select_k<<<32, 1024>>>(s0, st, l0, at, 2048); });
        float t2 = time([&] { qrows_k<<<128, 128>>>(dq, qh, ex); iscore_tc_k<16, 4><<<(n + 511) / 512, 256>>>(qh, ex, dw, dk, s1, st, at, 32); }), t3 = time([&] { select3_k<<<32, 1024>>>(s0, st, l1, at, 2048); });
        if (i % 12 == 0) {
            printf("%-12s 32 rows by panels a warp:", tail.c_str());
#define P(SP) printf("  %d: %.1f", SP, time([&] { iscore_tc_k<16, SP><<<(n + 128 * SP - 1) / (128 * SP), 256>>>(qh, ex, dw, dk, s1, st, at, 32); }));
            P(1) P(2) P(4) P(8) P(16)
            printf(" us (queries %.1f)\n", time([&] { qrows_k<<<128, 128>>>(dq, qh, ex); }));
#define W(R, M, SP) printf("  %d rows: %.0f -> %.1f", R, time([&] { iscore_k<<<dim3((n + 31) / 32, R), 256>>>(dq, dw, dk, s0, st, at); }), time([&] { qrows_k<<<M * 8, 128>>>(dq, qh, ex); iscore_tc_k<M, SP><<<(n + 128 * SP - 1) / (128 * SP), 256>>>(qh, ex, dw, dk, s1, st, at, R); })); printf(", select %.0f -> %.0f us;", time([&] { select_k<<<R, 1024>>>(s0, st, l0, at, 2048); }), time([&] { select3_k<<<R, 1024>>>(s0, st, l1, at, 2048); }));
            W(1, 1, 4) W(3, 2, 4) W(4, 2, 4) W(8, 4, 4) W(16, 8, 4) puts("");
            iscore_k<<<dim3((n + 31) / 32, 32), 256>>>(dq, dw, dk, s0, st, at); iscore_tc_k<16, 4><<<(n + 511) / 512, 256>>>((qrows_k<<<128, 128>>>(dq, qh, ex), qh), ex, dw, dk, s1, st, at, 32); select_k<<<32, 1024>>>(s0, st, l0, at, 2048); select3_k<<<32, 1024>>>(s0, st, l1, at, 2048);
        }
        std::vector<int> h0(32 * 2048), h1(32 * 2048); std::vector<float> a0(st * 32), a1(st * 32);
        cudaMemcpy(h0.data(), l0, h0.size() * 4, cudaMemcpyDeviceToHost), cudaMemcpy(h1.data(), l1, h1.size() * 4, cudaMemcpyDeviceToHost), badsel += h0 != h1;
        cudaMemcpy(a0.data(), s0, a0.size() * 4, cudaMemcpyDeviceToHost), cudaMemcpy(a1.data(), s1, a1.size() * 4, cudaMemcpyDeviceToHost);
        for (int t = 0; t < 32; ++t) { float mx = 0; for (int p = 0; p <= pos + t; ++p) mx = std::max(mx, a0[t * st + p]); for (int p = 0; p <= pos + t; ++p) worst = std::max(worst, (double) std::fabs(a0[t * st + p] - a1[t * st + p]) / mx); }
        select3_k<<<32, 1024>>>(s1, st, l1, at, 2048); cudaMemcpy(h1.data(), l1, h1.size() * 4, cudaMemcpyDeviceToHost);
        for (int t = 0; t < 32; ++t) { std::vector<int> x; std::set_difference(&h0[t * 2048], &h0[t * 2048 + 2048], &h1[t * 2048], &h1[t * 2048 + 2048], std::back_inserter(x)); differ += x.size(); }
        if (i % 6 == 0) printf("%-12s scores %6.0f -> %6.1f us, selection %6.0f -> %6.0f us\n", tail.c_str(), t0, t2, t1, t3);
        T[0] += t0, T[1] += t1, T[2] += t2, T[3] += t3, ++files;
        for (void* p : {(void*) dq, (void*) dw, (void*) dk, (void*) s0, (void*) s1, (void*) l0, (void*) l1, (void*) at, (void*) ex, (void*) qh}) cudaFree(p);
    }
    printf("%s\nmean of %d: scores %.0f -> %.1f us, selection %.0f -> %.0f us; same scores select differently in %d files; scores differ by %.1e of the largest at most; %ld of %d chosen differ\n", cudaGetErrorString(cudaGetLastError()), files, T[0] / files, T[2] / files, T[1] / files, T[3] / files, badsel, worst, differ, files * 65536);
}
