// Read bandwidth when each socket reads only the cache lines it owns, against the usual contiguous slices (Mac Pro 5,1: the firmware interleaves the sockets).
//   home_bw [GiB]    2 MiB pages, 12 pinned threads. Owner of a line: index = address bits {8,7,6} xor {18,17,16} into a list that depends on the
// physical region (line_home.c): 01010101 (even pages) or 01110111 (socket 1 owns 3 of 4). Pages are classed by timing index 2 against index 0.
#include <x86intrin.h>
#include <sched.h>
#include <sys/mman.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); sched_setaffinity(0, sizeof s, &s); }
static unsigned lat(char* a) { unsigned x, b = ~0u; for (int r = 0; r < 5; ++r) { _mm_clflush(a); _mm_mfence(); _mm_lfence(); uint64_t t0 = __rdtsc(); _mm_lfence(); (void)*(volatile char*)a; uint64_t t1 = __rdtscp(&x); _mm_lfence(); b = std::min<unsigned>(b, t1 - t0); } return b; }
int main(int c, char** v) {
    const size_t N = (c > 1 ? atol(v[1]) : 4) << 30, H = 2 << 20, NP = N / H; int core[2][6], n[2] = {0, 0};
    for (int i = 0; i < 12; ++i) { char b[99]; sprintf(b, "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", i); FILE* f = fopen(b, "r"); int p = 0; if (!f || fscanf(f, "%d", &p) != 1) return 1; fclose(f); if (n[p] < 6) core[p][n[p]++] = i; }
    char* m = (char*)mmap(0, N + H, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); m = (char*)(((uintptr_t)m + H - 1) & ~(H - 1)); madvise(m, N, MADV_HUGEPAGE);
    { std::vector<std::thread> t; for (int i = 0; i < 12; ++i) t.emplace_back([=] { for (size_t p = i; p < NP; p += 12) memset(m + p * H, 1, H); }); for (auto& x : t) x.join(); }
    std::vector<char*> pages[3]; std::vector<uint32_t> own[2][2];      // class 0 even, 1 three of four, 2 all
    std::vector<uint8_t> cls(NP);
    { std::thread([&] { pin(core[0][0]); for (size_t p = 0; p < NP; ++p) { long d[2] = {0, 0}; for (int k = 0; k < 48; ++k) { const int hi = (k * 5) % 32, i = (k & 1) * 2; const uint32_t o = (uint32_t)hi << 16 | (uint32_t)((k * 37) % 128) << 9 | (uint32_t)((i ^ hi) & 7) << 6; d[k & 1] += lat(m + p * H + o); } cls[p] = d[1] > d[0] * 1.12; pages[cls[p]].push_back(m + p * H); pages[2].push_back(m + p * H); } }).join(); }
    printf("%zu even pages, %zu pages with 3 of 4 lines on socket 1\n", pages[0].size(), pages[1].size());
    for (uint32_t o = 0; o < H; o += 64) { const int i = ((o >> 6) ^ (o >> 16)) & 7; own[0][i & 1].push_back(o); own[1][(i & 3) != 0].push_back(o); }
    const char* kind[3] = {"even pages", "3-of-4 pages", "all pages"};
    double res[3][5][2] = {};
    enum { SL, OWN, OTHER, S0, S1 }; const char* nm[5] = {"slices", "own lines", "the other's lines", "socket 0 alone, own", "socket 1 alone, own"};
    for (int rep = 0; rep < 2; ++rep) for (int k = 0; k < 3; ++k) for (int w = 0; w < 5; ++w) {
        const auto& P = pages[k]; if (P.size() < 48 || (k != 2 && w > OTHER) || (k == 2 && w == OTHER)) continue;
        std::atomic<size_t> rd[2] = {}; std::atomic<bool> stop{false}; std::vector<std::thread> t; const auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < 2; ++s) for (int j = 0; j < 6; ++j) if (w < S0 || w - S0 == s) t.emplace_back([&, s, j] {
            pin(core[s][j]); __m128i a = _mm_setzero_si128(); size_t got = 0; const size_t T = w == SL ? 12 : 6, me = w == SL ? s * 6 + j : j;
            while (!stop) for (size_t p = me; p < P.size() && !stop; p += T) { const char* q = P[p];
                if (w == SL) { for (size_t o = 0; o < H; o += 64) { _mm_prefetch(q + o + 768, _MM_HINT_NTA); for (int z = 0; z < 64; z += 16) a = _mm_xor_si128(a, _mm_load_si128((const __m128i*)(q + o + z))); } got += H; }
                else { const auto& L = own[cls[(q - m) / H]][w == OTHER ? 1 - s : s]; const size_t nl = L.size(); for (size_t i = 0; i < nl; ++i) { _mm_prefetch(q + L[std::min(i + 10, nl - 1)], _MM_HINT_NTA); const char* l = q + L[i]; for (int z = 0; z < 64; z += 16) a = _mm_xor_si128(a, _mm_load_si128((const __m128i*)(l + z))); } got += nl * 64; } }
            rd[s] += got; volatile int z = _mm_cvtsi128_si32(a); (void)z; });
        std::this_thread::sleep_for(std::chrono::milliseconds(350)); stop = true; for (auto& x : t) x.join();
        const double e = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 2e9; for (int s = 0; s < 2; ++s) res[k][w][s] += rd[s] / e;
    }
    for (int k = 0; k < 3; ++k) for (int w = 0; w < 5; ++w) if (res[k][w][0] + res[k][w][1] > 0) printf("  %-13s %-20s socket 0 %5.1f + socket 1 %5.1f = %5.1f GB/s\n", kind[k], nm[w], res[k][w][0], res[k][w][1], res[k][w][0] + res[k][w][1]);
}
