// Do PCIe copies to two cards add bandwidth on top of the CPU's own RAM reads, or share it?   ram_pcie   (CUDA devices 0 and 1)
#include <cuda_runtime_api.h>
#include <emmintrin.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    const size_t N = 1ull << 30, C = 1671168; char* p[3]; void* d[2]; cudaStream_t s[2];
    for (auto& q : p) { if (cudaHostAlloc((void**)&q, N, cudaHostAllocPortable)) return 1; std::memset(q, 1, N); }
    for (int g = 0; g < 2; ++g) { cudaSetDevice(g); if (cudaMalloc(&d[g], C * 64)) return 1; cudaStreamCreate(&s[g]); }
    for (int rep = 0; rep < 2; ++rep) for (int cards : {0, 1, 2}) for (int nt : {0, 6, 10, 12}) {
        if (!cards && !nt) continue;
        std::atomic<bool> stop{false}; std::atomic<size_t> rd{0}, cp{0}; std::vector<std::thread> t; const double t0 = now();
        for (int g = 0; g < cards; ++g) t.emplace_back([&, g] { cudaSetDevice(g); size_t o = 0; while (!stop) { for (int i = 0; i < 8; ++i) { cudaMemcpyAsync((char*)d[g] + C * i, p[1 + g] + o, C, cudaMemcpyHostToDevice, s[g]); o = (o + C) % (N - C); } cudaStreamSynchronize(s[g]); cp += 8 * C; } });
        for (int i = 0; i < nt; ++i) t.emplace_back([&, i] { const size_t S = N / nt / 4096 * 4096; const char* q = p[0] + S * i; __m128i a = _mm_setzero_si128(); size_t o = 0;
            while (!stop) { for (size_t e = o + (1 << 20); o < e && o < S; o += 64) { _mm_prefetch(q + o + 768, _MM_HINT_NTA); for (int k = 0; k < 64; k += 16) a = _mm_xor_si128(a, _mm_load_si128((const __m128i*)(q + o + k))); } rd += 1 << 20; if (o >= S) o = 0; }
            volatile int z = _mm_cvtsi128_si32(a); (void)z; });
        std::this_thread::sleep_for(std::chrono::milliseconds(1500)); stop = true; for (auto& x : t) x.join(); const double e = now() - t0;
        std::printf("round %d: %2d reading threads + copies to %d cards: CPU %5.1f + PCIe %5.1f = %5.1f GB/s\n", rep + 1, nt, cards, rd / e / 1e9, cp / e / 1e9, (rd + cp) / e / 1e9);
    }
}
