// NM81, NM92: the experts of one layer for a chunk of ROWS rows, on real experts (the load cache) and with real frequencies: ex_bench LAYER [ROWS [USES]]
// USES: every expert has that many, to see from where on items of 64 pay. Cycles, since the RTX 4000's clock moves with its power (cyc.cuh).
// build: nvcc -O3 -std=c++17 -arch=sm_75 -o ex_bench ex_bench.cu
#include "../../crates/wm-cuda/kernels/nemo_chunk.cu"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <random>
#include <cstring>
#include "bal.cuh"
#include "cyc.cuh"
extern "C" int nemo_amerge(const float*, float*, uint32_t*, int, int, int, void*) { return 0; }   // lives in nemo.cu, not needed here
constexpr int FF = 2048;
constexpr size_t CODES = (size_t) FF * 384, INFO = (size_t) FF * 8 + 768, W1 = 2 * (CODES + INFO), EXPERT = 2 * W1;
struct Call { int first, n, first64, n64, base; };
int main(int argc, char** argv) {
    const int L = argc > 1 ? atoi(argv[1]) : 9, T = argc > 2 ? atoi(argv[2]) : 4096, K = argc > 3 ? atoi(argv[3]) : 0, RES = 300;
    FILE* f = fopen("/dev/shm/nemo-q8kxl.experts", "rb"); FILE* fu = fopen("/nvme/strata-nemochonk/runs/uses-frozen.f32", "rb");
    std::vector<float> p(512); fseek(fu, (long) L * 512 * 4, SEEK_SET); if (fread(p.data(), 4, 512, fu) != 512) return puts("uses"), 1;
    std::vector<uint8_t> host(512 * 2 * (CODES + INFO)), one(EXPERT);
    for (int x = 0; x < 512; ++x) {
        fseeko(f, (off_t) (L * 512 + x) * EXPERT, SEEK_SET); if (fread(one.data(), 1, EXPERT, f) != EXPERT) return puts("experts"), 1;
        for (int h = 0; h < 2; ++h) memcpy(&host[(2 * x + h) * (CODES + INFO)], &one[h * W1], CODES), memcpy(&host[(2 * x + h) * (CODES + INFO) + CODES], &one[h * W1 + 2 * CODES], INFO);
    }
    std::mt19937 rng(5); std::discrete_distribution<int> pick(p.begin(), p.end());
    std::vector<std::vector<int>> who(512); int used = 0;
    if (K) { for (int u = 0; u < std::min(T * 10, 512 * K); ++u) who[u / K].push_back(u); std::shuffle(who.begin(), who.end(), rng); }
    else for (int r = 0; r < T; ++r) for (int j = 0; j < 10; ++j) who[pick(rng)].push_back(r * 10 + j);
    std::vector<int> order; for (int x = 0; x < 512; ++x) if (who[x].size()) order.push_back(x), ++used;
    // the calls as the engine makes them: experts in VRAM, then batches of 16 staged ones, at most T uses each
    std::vector<int> pop = order; std::sort(pop.begin(), pop.end(), [&](int a, int b) { return who[a].size() > who[b].size(); });
    std::vector<char> res(512); for (int i = 0; i < RES && i < (int) pop.size(); ++i) res[pop[i]] = 1;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return res[a] > res[b]; });
    std::vector<int> uses; std::vector<Item> i32, i64; std::vector<Call> calls; int held = 0, batch = 0; bool prev = true; size_t total = 0;
    for (int x : order) {
        const int n = who[x].size(); const bool fresh = calls.empty() || held + n > T || prev != (bool) res[x] || (!res[x] && batch == 16);
        if (fresh) calls.push_back({(int) i32.size(), 0, (int) i64.size(), 0, (int) uses.size()}), held = 0, batch = 0;
        prev = res[x], held += n, ++batch, total += n; const int at = uses.size(); uses.insert(uses.end(), who[x].begin(), who[x].end());
        for (int u = 0; u < n; u += 32) i32.push_back({2 * x, 2 * x + 1, at + u, std::min(32, n - u)}), ++calls.back().n;
        for (int u = 0; u < n; u += 64) i64.push_back({2 * x, 2 * x + 1, at + u, std::min(64, n - u)}), ++calls.back().n64;
    }
    printf("layer %d: %d experts, %zu items of 32 or %zu of 64 (%.0f %% full), %zu calls\n", L, used, i32.size(), i64.size(), 100. * total / (64. * i64.size()), calls.size());
    uint8_t* pool; Item *d32, *d64; int *du, *dex; uint32_t *lat, *inner; float *o0, *o1;
    if (cudaMalloc(&pool, host.size())) return puts("memory"), 1;
    auto up = [](auto& p, auto& v) { cudaMalloc((void**) &p, v.size() * sizeof(v[0]) + 16), cudaMemcpy(p, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice); };
    cudaMemcpy(pool, host.data(), host.size(), cudaMemcpyHostToDevice); up(d32, i32), up(d64, i64), up(du, uses);
    std::normal_distribution<float> nd(0.f, 9000.f); auto hf = [](float x) { __half h = __float2half_rn(x); uint16_t u; memcpy(&u, &h, 2); return (uint32_t) u; };
    std::vector<uint32_t> h((size_t) T * 384); for (auto& v : h) { const uint32_t a = hf(nd(rng)), b = hf(nd(rng)); v = a | b << 16; }
    std::vector<int> ex(T, -13); up(lat, h), up(dex, ex);
    cudaMalloc(&inner, (size_t) (T + 4096) * FF * 2), cudaMalloc(&o0, (size_t) T * 10 * 768 * 4), cudaMalloc(&o1, (size_t) T * 10 * 768 * 4);
    cudaEvent_t a, b; cudaEventCreate(&a), cudaEventCreate(&b);
    cudaStream_t ps; cudaStreamCreate(&ps); Bal bal;
    const char* name[] = {"inner values", "outputs by 32", "outputs by 64"};
    auto launch = [&](int V, size_t i, float* out) {
        const Call c = calls[i];
        if (V == 0) inner_k<<<dim3(FF / 256, c.n), 256, 0, ps>>>(pool, d32 + c.first, du, c.base, lat, dex, inner);
        if (V == 1) outer32_k<<<dim3(6, c.n), 128, 0, ps>>>(pool, d32 + c.first, du, c.base, inner, out, FF);
        if (V == 2) outer_k<<<dim3(3, c.n64), 256, 0, ps>>>(pool, d64 + c.first64, du, c.base, inner, out, FF);
    };
    // products of 16 x 8 x 8 that the tensor cores need for one half of the experts, and what they could do
    Cyc cyc; const double need = (double) total * FF * 768 / 1024, peak = cyc.sms * 0.5;
    printf("%-16s %8s %8s %6s %8s %12s\n", "", "ms", "Mcycles", "GHz", "of peak", "cycles/use");
    for (int V = 0; V < 3; ++V) {
        std::vector<std::pair<double, double>> mc;
        bal.start();
        for (int r = 0; r < 7; ++r) {
            cyc.at(0, ps), cudaEventRecord(a, ps);
            for (size_t i = 0; i < calls.size(); ++i) launch(V, i, o1);
            cudaEventRecord(b, ps), cyc.at(1, ps), cudaStreamSynchronize(ps); float t; cudaEventElapsedTime(&t, a, b); mc.push_back({t * cyc.ghz(), t});
        }
        bal.stop();
        std::sort(mc.begin(), mc.end());
        const double M = mc[3].first, ms = mc[3].second;
        printf("%-16s %8.2f %8.2f %6.2f %6.0f %% %12.0f  %s\n", name[V], ms, M, M / ms, 100 * need / (M * 1e6 * peak), M * 1e6 / total, cudaGetErrorString(cudaGetLastError()));
    }
    // both kernels for the outputs must agree to the bit
    std::vector<float> r0((size_t) T * 10 * 768), r1(r0.size());
    cudaMemset(o0, 0, r0.size() * 4), cudaMemset(o1, 0, r0.size() * 4);
    for (size_t i = 0; i < calls.size(); ++i) launch(0, i, o0), launch(1, i, o0), launch(2, i, o1);
    cudaStreamSynchronize(ps), cudaMemcpy(r0.data(), o0, r0.size() * 4, cudaMemcpyDeviceToHost), cudaMemcpy(r1.data(), o1, r1.size() * 4, cudaMemcpyDeviceToHost);
    size_t other = 0; double sum = 0; for (size_t i = 0; i < r0.size(); ++i) other += r0[i] != r1[i], sum += fabs(r0[i]);
    printf("outputs that differ: %zu of %zu (mean size %.2g)\n", other, r0.size(), sum / r0.size());
}
