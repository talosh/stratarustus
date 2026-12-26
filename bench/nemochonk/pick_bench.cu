// the new choice against the present one: the same keys, and what its kernels cost
#include "../../crates/wm-cuda/kernels/nemo_pick.cu"
#include <cstdio>
#include <vector>
#include <algorithm>
#include <random>
#include <cstring>
#include "cyc.cuh"
extern "C" int nemo_select_tc(const float* q, const float* w, const uint16_t* keys, float* score, int* sel, const int* pos, int bound, int t, int k, uint32_t* tmp, uint32_t* more, void* s);
extern "C" int nemo_amerge(const float*, float*, uint32_t*, int, int, int, void*) { return 0; }
int main(int argc, char** argv) {
    constexpr int T = 1024, DEEP = 132000; const int R = argc > 1 ? atoi(argv[1]) : 224, most = argc > 2 ? atoi(argv[2]) : 0;
    std::mt19937 rng(3); std::normal_distribution<float> nd;
    auto b16 = [&](float s) { const float v = nd(rng) * s; uint32_t u; memcpy(&u, &v, 4); return (uint16_t) (u >> 16); };
    std::vector<uint16_t> keys((size_t) (DEEP + T) * ID); for (auto& v : keys) v = b16(1.f);
    std::vector<float> q((size_t) T * IH * ID), w(T * IH); auto f16 = [&](float s) { const uint32_t u = (uint32_t) b16(s) << 16; float f; memcpy(&f, &u, 4); return f; };
    for (auto& v : q) v = f16(1.f); for (auto& v : w) v = fabsf(f16(1.f));
    std::vector<int> at(3 * T); int *dat, *s0, *s1; float *dq, *dw, *score; uint16_t* dk; uint32_t *tmp, *more, *way;
    cudaMalloc(&dk, keys.size() * 2), cudaMalloc(&dq, q.size() * 4), cudaMalloc(&dw, w.size() * 4), cudaMalloc(&dat, at.size() * 4), cudaMalloc(&s0, (size_t) T * K * 4), cudaMalloc(&s1, (size_t) T * K * 4);
    if (cudaMalloc(&score, (size_t) 32 * (DEEP + T + 3) * 4) || cudaMalloc(&tmp, (size_t) T * 264 * 4) || cudaMalloc(&more, (size_t) 32 * (2 * 6144 + 3) * 4) || cudaMalloc(&way, nemo_pick_words(DEEP + T, R) * 4)) return puts("memory"), 1;
    cudaMemcpy(dk, keys.data(), keys.size() * 2, cudaMemcpyHostToDevice), cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice), cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
    cudaStream_t ps; cudaStreamCreate(&ps); Cyc cyc;
    printf("kilocycles of an SM a row, %d rows a launch\n%8s %10s %10s %10s %10s %10s %10s %12s %10s %8s\n", R, "deep", "queries", "sample", "bound", "scores", "choice", "again", "peak scores", "all", "MB");
    for (int pos : {1500, 2048, 4096, 8192, 11000, 12288, 16384, 32768, 65000, 131000}) {
        if (getenv("ONLY") && atoi(getenv("ONLY")) != pos) continue;
        for (int i = 0; i < T; ++i) at[3 * i] = pos + i;
        cudaMemcpy(dat, at.data(), at.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(s0, 0, (size_t) T * K * 4), cudaMemset(s1, 0, (size_t) T * K * 4);
        double sum[7] = {}; size_t failed = 0, listed = 0;
        for (int part = getenv("PART") ? atoi(getenv("PART")) : 0; part < (getenv("PART") ? atoi(getenv("PART")) + 1 : 7); ++part) {
            std::vector<double> took;
            for (int rep = 0; rep < 5; ++rep) {
                double c = 0; failed = listed = 0;
                for (int i = 0; i < T; i += R) {
                    const int t = std::min(R, T - i), bound = pos + i + t; const int* p = dat + 3 * i; float *qi = dq + (size_t) i * IH * ID, *wi = dw + i * IH; int* sel = s1 + (size_t) i * K;
                    auto timed = [&](bool on, auto f) { if (!on) { f(); return; } cudaStreamSynchronize(ps), cyc.at(0, ps); cudaEvent_t a, b; cudaEventCreate(&a), cudaEventCreate(&b), cudaEventRecord(a, ps); f(); cudaEventRecord(b, ps), cyc.at(1, ps), cudaStreamSynchronize(ps); float ms; cudaEventElapsedTime(&ms, a, b); c += ms * cyc.ghz() * 1e3; cudaEventDestroy(a), cudaEventDestroy(b); };
                    if (bound <= K) continue;
                    if (part == 6) { timed(true, [&] { if (nemo_pick(qi, wi, dk, sel, p, bound, t, most, way, ps)) puts("error"); }); continue; }
                    int m, sets, *ex; const Way v = pick_way(way, bound, t, most, &m, &sets, &ex); const uint4* qh = (const uint4*) way; if (m != 4) continue;
                    const int turns = std::max(1, std::min(8, (int) ((size_t) sets * v.panels / (16 * 6 * cyc.sms)))), deep = blocks(v.panels, 16 * turns);
                    timed(part == 0, [&] { queries_k<<<t * IH, 128, 0, ps>>>(qi, way, ex); });
                    timed(part == 1, [&] { seen_k<4, true><<<dim3(blocks(v.sample, 256), sets), 512, 0, ps>>>(qh, ex, wi, dk, v, p, t, 1); });
                    timed(part == 2, [&] { bound_k<<<t, 512, 0, ps>>>(v, p); });
                    timed(part == 3, [&] { seen_k<4, false><<<dim3(deep, sets), 512, 0, ps>>>(qh, ex, wi, dk, v, p, t, turns); });
                    timed(part == 4, [&] { if (bound <= 32768) pick_k<1024><<<t, 256, 0, ps>>>(v, m, sel, p); else if (bound <= 65536) pick_k<2048><<<t, 256, 0, ps>>>(v, m, sel, p); else if (bound <= 131072) pick_k<4096><<<t, 256, 0, ps>>>(v, m, sel, p); else pick_k<8192><<<t, 256, 0, ps>>>(v, m, sel, p); });
                    if (part == 5 && rep == 0) { std::vector<int> ok(2 * t); cudaStreamSynchronize(ps), cudaMemcpy(ok.data(), v.cnt, 8 * t, cudaMemcpyDeviceToHost); for (int j = 0; j < t; ++j) failed += pos + i + j + 1 > K && !ok[t + j], listed += ok[j]; if (failed) printf("  %zu rows again\n", failed); }
                    timed(part == 5, [&] { redo_k<<<t, 512, 0, ps>>>(qh, ex, wi, dk, v, sel, p); });
                }
                took.push_back(c);
            }
            std::sort(took.begin(), took.end()); sum[part] = took[2] * cyc.sms / T;
        }
        for (int i = 0; i < T; i += 32) if (pos + i + 32 > K && nemo_select_tc(dq + (size_t) i * IH * ID, dw + i * IH, dk, score, s0 + (size_t) i * K, dat + 3 * i, pos + i + 32, 32, K, tmp, more, ps)) puts("error");
        cudaStreamSynchronize(ps); std::vector<int> x((size_t) T * K), y(x.size()); cudaMemcpy(x.data(), s0, x.size() * 4, cudaMemcpyDeviceToHost), cudaMemcpy(y.data(), s1, y.size() * 4, cudaMemcpyDeviceToHost);
        size_t bad = 0, other = 0; for (int i = 0; i < T; ++i) { const int n = std::min(pos + i + 1, K); if (pos + i / 32 * 32 + 32 <= K || pos + i / R * R + std::min(R, T - i / R * R) <= K) continue; std::vector<int> d; std::set_difference(&x[(size_t) i * K], &x[(size_t) i * K] + n, &y[(size_t) i * K], &y[(size_t) i * K] + n, std::back_inserter(d)); other += d.size(), bad += !d.empty(); }
        printf("%8d %10.1f %10.1f %10.1f %10.1f %10.1f %10.1f %12.1f %10.1f %8.1f  %s; %zu rows differ (%zu keys)\n", pos, sum[0], sum[1], sum[2], sum[3], sum[4], sum[5], (pos + T / 2) * 4 * 128 / 512e3, sum[6], nemo_pick_words(pos + T, R) * 4e-6, cudaGetErrorString(cudaGetLastError()), bad, other);
    }
}
