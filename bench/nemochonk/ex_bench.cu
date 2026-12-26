// NM81: the experts of one layer for a chunk of 4,096 rows, on real experts (the load cache) and with real frequencies, by warps a block: ex_bench LAYER
// build: nvcc -O3 -std=c++17 -arch=sm_75 -o ex_bench ex_bench.cu
#include "../../crates/wm-cuda/kernels/nemo_chunk.cu"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <random>
#include <cstring>
#include "bal.cuh"
extern "C" int nemo_amerge(const float*, float*, uint32_t*, int, int, int, void*) { return 0; }   // lives in nemo.cu, not needed here
constexpr int FF = 2048, T = 4096;
constexpr size_t CODES = (size_t) FF * 384, INFO = (size_t) FF * 8 + 768, W1 = 2 * (CODES + INFO), EXPERT = 2 * W1;
struct Call { int first, n, first2, n2, base; };
int main(int argc, char** argv) {
    const int L = argc > 1 ? atoi(argv[1]) : 9, RES = 300;
    FILE* f = fopen("/dev/shm/nemo-q8kxl.experts", "rb"); FILE* fu = fopen("/nvme/strata-nemochonk/runs/uses-frozen.f32", "rb");
    std::vector<float> p(512); fseek(fu, (long) L * 512 * 4, SEEK_SET); if (fread(p.data(), 4, 512, fu) != 512) return puts("uses"), 1;
    std::vector<uint8_t> host(512 * 2 * (CODES + INFO)), one(EXPERT);
    for (int x = 0; x < 512; ++x) {
        fseeko(f, (off_t) (L * 512 + x) * EXPERT, SEEK_SET); if (fread(one.data(), 1, EXPERT, f) != EXPERT) return puts("experts"), 1;
        for (int h = 0; h < 2; ++h) memcpy(&host[(2 * x + h) * (CODES + INFO)], &one[h * W1], CODES), memcpy(&host[(2 * x + h) * (CODES + INFO) + CODES], &one[h * W1 + 2 * CODES], INFO);
    }
    std::mt19937 rng(5); std::discrete_distribution<int> pick(p.begin(), p.end());
    std::vector<std::vector<int>> who(512); int used = 0;
    for (int r = 0; r < T; ++r) for (int j = 0; j < 10; ++j) who[pick(rng)].push_back(r * 10 + j);
    std::vector<int> order; for (int x = 0; x < 512; ++x) if (who[x].size()) order.push_back(x), ++used;
    std::vector<int> pop = order; std::sort(pop.begin(), pop.end(), [&](int a, int b) { return who[a].size() > who[b].size(); });
    std::vector<char> res(512); for (int i = 0; i < RES && i < (int) pop.size(); ++i) res[pop[i]] = 1;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return res[a] > res[b]; });
    std::vector<int> uses; std::vector<Item> i32, i64, i32b; std::vector<Call> calls, calls2; int held = 0, batch = 0; bool prev = true;
    for (int x : order) {
        const int n = who[x].size(); const bool fresh = calls.empty() || held + n > T || prev != (bool) res[x] || (!res[x] && batch == 16);
        if (fresh) calls.push_back({(int) i32.size(), 0, 0, 0, (int) uses.size()}), calls2.push_back({(int) i32b.size(), 0, (int) i64.size(), 0, (int) uses.size()}), held = 0, batch = 0;
        prev = res[x], held += n, ++batch; const int at = uses.size(); uses.insert(uses.end(), who[x].begin(), who[x].end());
        for (int u = 0; u < n; u += 32) i32.push_back({2 * x, 2 * x + 1, at + u, std::min(32, n - u)}), ++calls.back().n;
        for (int u = 0; u < n; u += 64) if (n - u > 32) i64.push_back({2 * x, 2 * x + 1, at + u, std::min(64, n - u)}), ++calls2.back().n2; else i32b.push_back({2 * x, 2 * x + 1, at + u, n - u}), ++calls2.back().n;
    }
    printf("layer %d: %d experts, %zu items of 32, or %zu of 64 and %zu of 32, %zu calls\n", L, used, i32.size(), i64.size(), i32b.size(), calls.size());
    uint8_t* pool; Item *d32, *d64, *d32b; int *du, *dex; uint32_t *lat, *inner; float *o0, *o1;
    if (cudaMalloc(&pool, host.size())) return puts("memory"), 1;
    auto up = [](auto& p, auto& v) { cudaMalloc((void**) &p, v.size() * sizeof(v[0]) + 16), cudaMemcpy(p, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice); };
    cudaMemcpy(pool, host.data(), host.size(), cudaMemcpyHostToDevice); up(d32, i32), up(d64, i64), up(d32b, i32b), up(du, uses);
    std::vector<uint32_t> h(T * 384); std::normal_distribution<float> nd(0.f, 9000.f); auto hf = [](float x) { __half h = __float2half_rn(x); uint16_t u; memcpy(&u, &h, 2); return (uint32_t) u; }; for (auto& v : h) { const uint32_t a = hf(nd(rng)), b = hf(nd(rng)); v = a | b << 16; } std::vector<int> ex(T); for (auto& e : ex) e = -14 + (int) (rng() % 3); up(lat, h), up(dex, ex);
    cudaMalloc(&inner, (size_t) (T + 4096) * FF * 2), cudaMalloc(&o0, (size_t) T * 10 * 768 * 4), cudaMalloc(&o1, (size_t) T * 10 * 768 * 4);
    cudaEvent_t a, b, m; cudaEventCreate(&a), cudaEventCreate(&b), cudaEventCreate(&m);
    cudaStream_t ps; cudaStreamCreate(&ps); Bal bal;
    const char* name[] = {"as launched", "up 4", "up 8", "down 4", "down 8"};
#define DIR(U, W, C) expert_k<U, W><<<dim3((U ? FF : LAT) / (32 * W), C.n), W * 32, 0, ps>>>(pool, d32 + C.first, du, C.base, lat, dex, inner, o1, FF)
    for (int V = 0; V < 5; ++V) {
        std::vector<float> ms;
        cudaMemset(o1, 0, (size_t) T * 10 * 768 * 4);
        bal.start();
        for (int r = 0; r < 9; ++r) {
            cudaEventRecord(a, ps);
            for (size_t i = 0; i < calls.size(); ++i) {
                const Call c = calls[i];
                if (V == 0) nemo_chunk_experts(pool, d32 + c.first, du, c.base, lat, dex, inner, o0, FF, c.n, ps);
                if (V == 1) DIR(true, 4, c);
                if (V == 2) DIR(true, 8, c);
                if (V == 3) DIR(false, 4, c);
                if (V == 4) DIR(false, 8, c);
            }
            cudaEventRecord(b, ps), cudaEventSynchronize(b); float t; cudaEventElapsedTime(&t, a, b); ms.push_back(t);
        }
        bal.stop();
        std::sort(ms.begin(), ms.end());
        printf("%-18s %7.2f ms a layer, 28 layers %6.0f ms; %s\n", name[V], ms[4], ms[4] * 28, cudaGetErrorString(cudaGetLastError()));
    }
}
