// T014: attn_sel_score64_k (RF) vs attn_sel_score_mp_k variants on a QSA-like selection (512 groups of 4 positions out of
// 32K, consecutive rows sharing most groups), T rows, 8 q heads on 1 kv head (one card's shard). Bitwise + min time.
// build: nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -mno-avx -o target/sc_bench bench/kern/sc_bench.cu
#include "../../crates/wm-cuda/kernels/attn_decode.cu"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <set>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
int main() {
    std::mt19937 g(3); std::normal_distribution<float> nd; cudaStream_t s; CK(cudaStreamCreate(&s));
    const int CTX = 32768, NHc = 8, NK = 1;
    for (int T : {32, 128}) {
        std::vector<float> hq((size_t) T * NHc * HD); for (auto& v : hq) v = nd(g);
        std::vector<uint16_t> hk((size_t) CTX * NK * HD); for (auto& v : hk) v = (uint16_t) ((g() & 0x83ff) | ((12 + g() % 4) << 10));
        std::vector<int> hs((size_t) T * NSEL, -1), hp(T); std::set<int> grp; while ((int) grp.size() < 512) grp.insert(g() % (CTX / 4 - 64));
        for (int r = 0; r < T; ++r) { for (int c = 0; c < 8; ++c) { auto it = grp.begin(); std::advance(it, g() % 512); grp.erase(it); while ((int) grp.size() < 512) grp.insert(g() % (CTX / 4 - 64)); }
            hp[r] = CTX - T + r; int j = 0; for (int x : grp) for (int i = 0; i < 4; ++i) hs[(size_t) r * NSEL + j++] = 4 * x + i; for (int p = (hp[r] + 1) / 4 * 4; p <= hp[r]; ++p) hs[(size_t) r * NSEL + j++] = p; }
        float *q, *o[2]; __half* k; int *sl, *ps; const size_t ob = (size_t) T * NHc * SEL_STRIDE * 4;
        CK(cudaMalloc(&q, hq.size() * 4)); CK(cudaMalloc(&k, hk.size() * 2)); CK(cudaMalloc(&sl, hs.size() * 4)); CK(cudaMalloc(&ps, T * 4)); for (auto& p : o) { CK(cudaMalloc(&p, ob)); CK(cudaMemset(p, 0, ob)); }
        CK(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(k, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sl, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(ps, hp.data(), T * 4, cudaMemcpyHostToDevice));
        std::vector<float> h0(ob / 4), h1(ob / 4);
        auto run = [&](const char* n, int oi, auto f) { double b = 1e9; for (int i = 0; i < 12; ++i) { const auto t0 = std::chrono::steady_clock::now(); for (int j = 0; j < 10; ++j) f(o[oi]); CK(cudaGetLastError()); CK(cudaStreamSynchronize(s)); b = std::min(b, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10); }
            CK(cudaMemcpy((oi ? h1 : h0).data(), o[oi], ob, cudaMemcpyDeviceToHost)); printf("T %3d %-12s %7.1f us  %s\n", T, n, b, oi ? (memcmp(h0.data(), h1.data(), ob) ? "DIFF" : "bitwise") : ""); if (oi) CK(cudaMemset(o[1], 0, ob)); };
        run("score64", 0, [&](float* y) { attn_sel_score64_k<__half, true><<<dim3(T, (NSEL + 63) / 64, NK), 256, 0, s>>>(q, k, sl, y, ps, NHc, NK, 0); });
#define MP(THR, U) run("mp " #THR "x" #U, 1, [&](float* y) { attn_sel_score_mp_k<__half, THR, U><<<dim3(T, (NSEL + THR / 4 * U - 1) / (THR / 4 * U), NK), THR, 0, s>>>(q, k, sl, y, ps, NHc, NK, 0); });
        MP(256, 1) MP(256, 2) MP(256, 4) MP(128, 2) MP(128, 4) MP(128, 6) MP(128, 8) MP(64, 4) MP(64, 8) MP(256, 8)
        run("pv8h (V)", 0, [&](float* y) { attn_sel_pv8h_k<__half><<<dim3(T, NSPLIT, NK), 128, 0, s>>>(y, k, sl, o[1], ps, NHc, NK, 0); });
        for (void* p : {(void*) q, (void*) k, (void*) sl, (void*) ps, (void*) o[0], (void*) o[1]}) cudaFree(p);
    }
}
