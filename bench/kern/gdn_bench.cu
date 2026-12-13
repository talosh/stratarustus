// T015: gdn_rec_seq_k vs gdn_rec_pipe_k on one card's shard (NV v heads, NK k heads), t rows: output and state bitwise.
// build: nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -mno-avx -o target/gdn_bench bench/kern/gdn_bench.cu
#include "../../crates/wm-cuda/kernels/gdn_step.cu"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
int main() {
    std::mt19937 g(3); std::normal_distribution<float> nd; cudaStream_t s; CK(cudaStreamCreate(&s));
    const int NK = 8, NV = 16, C = DK * 2 * NK + DV * NV, ld = 64;
    for (int t : {1, 2, 3, 33, 256, 1024}) {
        auto up = [&](size_t n, float sc, float off) { std::vector<float> h(n); for (auto& v : h) v = nd(g) * sc + off; float* p; CK(cudaMalloc(&p, n * 4)); CK(cudaMemcpy(p, h.data(), n * 4, cudaMemcpyHostToDevice)); return p; };
        float *c = up((size_t) t * C, 1, 0), *qk = up((size_t) t * NK * 2 * DK, 0.09f, 0), *b = up((size_t) t * ld, 1, 0), *a = up((size_t) t * ld, 4, 0), *A = up(NV, 0.3f, -1.5f), *dt = up(NV, 1, -2), *S0 = up((size_t) NV * DK * DV, 0.2f, 0);
        const size_t sb = (size_t) NV * DK * DV * 4, ob = (size_t) t * NV * DV * 4; float *S[2], *o[2]; std::vector<float> hs[2], ho[2]; double best[2] = {1e9, 1e9};
        for (int v = 0; v < 2; ++v) { CK(cudaMalloc(&S[v], sb)); CK(cudaMalloc(&o[v], ob)); hs[v].resize(sb / 4); ho[v].resize(ob / 4); }
        for (int r = 0; r < 8; ++r) for (int v = 0; v < 2; ++v) { CK(cudaMemcpyAsync(S[v], S0, sb, cudaMemcpyDeviceToDevice, s)); CK(cudaStreamSynchronize(s)); const auto t0 = std::chrono::steady_clock::now();
            if (v) gdn_rec_pipe_k<<<dim3(NV, DV / 32), 128, 0, s>>>(c, C, qk, b, a, ld, A, dt, S[v], o[v], NK, NV, t); else gdn_rec_seq_k<<<dim3(NV, DV / 32), 32, 0, s>>>(c, C, qk, b, a, ld, A, dt, S[v], o[v], NK, NV, t);
            CK(cudaGetLastError()); CK(cudaStreamSynchronize(s)); best[v] = std::min(best[v], std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()); }
        for (int v = 0; v < 2; ++v) { CK(cudaMemcpy(hs[v].data(), S[v], sb, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(ho[v].data(), o[v], ob, cudaMemcpyDeviceToHost)); }
        printf("t %4d  old %7.1f us  new %7.1f us  x%.2f  out %s  state %s\n", t, best[0], best[1], best[0] / best[1], memcmp(ho[0].data(), ho[1].data(), ob) ? "DIFF" : "bitwise", memcmp(hs[0].data(), hs[1].data(), sb) ? "DIFF" : "bitwise");
        // T017: conv rows vs the serial conv (bitwise, output and state)
        if (t >= 3) {
            float *raw = up((size_t) t * C, 1, 0), *w = up(4 * C, 0.5f, 0), *st0 = up(3 * C, 1, 0), *st[2], *co[2]; std::vector<float> h[4]; double bt[2] = {1e9, 1e9};
            for (int v = 0; v < 2; ++v) { CK(cudaMalloc(&st[v], 3 * C * 4)); CK(cudaMalloc(&co[v], (size_t) t * C * 4)); }
            for (int r = 0; r < 8; ++r) for (int v = 0; v < 2; ++v) { CK(cudaMemcpyAsync(st[v], st0, 3 * C * 4, cudaMemcpyDeviceToDevice, s)); CK(cudaStreamSynchronize(s)); const auto t0 = std::chrono::steady_clock::now();
                if (v) { gdn_conv_rows_k<8><<<dim3(C / 256, (t + 7) / 8), 256, 0, s>>>(raw, C, w, st[v], co[v], C, t); gdn_conv_state_k<<<C / 256, 256, 0, s>>>(raw, C, st[v], C, t); } else gdn_conv_seq_k<<<C / 256, 256, 0, s>>>(raw, C, w, st[v], co[v], C, t);
                CK(cudaGetLastError()); CK(cudaStreamSynchronize(s)); bt[v] = std::min(bt[v], std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()); }
            for (int v = 0; v < 2; ++v) { h[v].resize((size_t) t * C); h[2 + v].resize(3 * C); CK(cudaMemcpy(h[v].data(), co[v], (size_t) t * C * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h[2 + v].data(), st[v], 3 * C * 4, cudaMemcpyDeviceToHost)); }
            printf("   conv  old %7.1f us  new %7.1f us  out %s  state %s\n", bt[0], bt[1], memcmp(h[0].data(), h[1].data(), (size_t) t * C * 4) ? "DIFF" : "bitwise", memcmp(h[2].data(), h[3].data(), 3 * C * 4) ? "DIFF" : "bitwise");
            for (float* p : {raw, w, st0, st[0], st[1], co[0], co[1]}) cudaFree(p);
        }
        for (float* p : {c, qk, b, a, A, dt, S0, S[0], S[1], o[0], o[1]}) cudaFree(p);
    }
}
