// bandwidth of either socket's controller by physical address: bygb FILE FRESH_GB. The file is only read. Six threads a socket read lines of their own socket, one socket at a time, then both.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <thread>
#include <vector>
#include <random>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <emmintrin.h>
using namespace std; typedef uint8_t u8;
static double now() { return chrono::duration<double, micro>(chrono::steady_clock::now().time_since_epoch()).count(); }
static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); sched_setaffinity(0, sizeof s, &s); }
int main(int argc, char** argv) {
    int pm = open("/proc/self/pagemap", O_RDONLY); map<int, vector<pair<uint64_t, const u8*>>> gb;   // 4 KB pages by physical GB
    auto take = [&](const u8* p, size_t size, bool touch) { vector<uint64_t> e(512); for (size_t o = 0; o + (2 << 20) <= size; o += 2 << 20) { if (touch) for (int i = 0; i < 512; ++i) (void) *(volatile const u8*) (p + o + 4096 * i); pread(pm, e.data(), 4096, (uint64_t) (p + o) / 4096 * 8); for (int i = 0; i < 512; ++i) { uint64_t ph = (e[i] & ((1ull << 55) - 1)) * 4096; if (ph) gb[ph >> 31].push_back({ph, p + o + 4096 * i}); } } };
    { int f = open(argv[1], O_RDONLY); struct stat s; if (f >= 0) { fstat(f, &s); const u8* p = (const u8*) mmap(nullptr, s.st_size, PROT_READ, MAP_SHARED, f, 0); take(p, s.st_size, true); } }
    size_t size = (size_t) atoi(argv[2]) << 30; if (size) { char* raw = (char*) mmap(nullptr, size + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); char* p = (char*) (((uintptr_t) raw + (2 << 20) - 1) & ~((2ull << 20) - 1)); madvise(p, size, 14);
        vector<thread> t; for (int i = 0; i < 12; ++i) t.emplace_back([=] { memset(p + size / 12 * i, i + 1, size / 12); }); for (auto& x : t) x.join(); take((const u8*) p, size, false); }
    const int T = 12; atomic<int> go{0}, done{0}, mode{0}; atomic<bool> stop{false}; vector<long> sink(T * 16); vector<vector<const u8*>> li(T); vector<double> took(T);
    auto work = [&](int t) { if (mode == 2 || (t & 1) == mode) { double t0 = now(); __m128i a = _mm_setzero_si128(); auto& l = li[t]; const int n = l.size(); for (int i = 0; i < n; ++i) { if (i + 16 < n) _mm_prefetch((const char*) l[i + 16], _MM_HINT_NTA); for (int b = 0; b < 64; b += 16) a = _mm_add_epi8(a, _mm_load_si128((const __m128i*) (l[i] + b))); } sink[t * 16] += _mm_cvtsi128_si32(a); took[t] = now() - t0; } };
    vector<thread> th; for (int t = 1; t < T; ++t) th.emplace_back([&, t] { pin(t); int seen = 0; for (;;) { while (go.load(memory_order_acquire) == seen) _mm_pause(); ++seen; if (stop) return; work(t); done.fetch_add(1); } }); pin(0);
    mt19937 g(1); printf("phys GB     pages  share on socket 0   socket 0 alone  socket 1 alone   both (GB/s)\n");
    for (auto& [b, v] : gb) {
        if (v.size() < 16384) continue;   // 64 MB, beyond the caches
        shuffle(v.begin(), v.end(), g); if (v.size() > 32768) v.resize(32768);
        const uint64_t z = b * 2 >= 4 && b * 2 < 68 ? 0x11 : 0x55; double r[3]; double share = 0;
        for (int m = 0; m < 3; ++m) { mode = m; vector<double> rate; size_t at = 0;
            for (int rep = 0; rep < 12; ++rep) { for (auto& l : li) l.clear(); size_t bytes = 0, n[2] = {0, 0}; int turn[2] = {0, 0};
                for (int k = 0; k < 1300; ++k) { auto& x = v[at++ % v.size()]; for (int i = 0; i < 64; ++i) { uint64_t a = x.first + 64 * i; int s = !(z >> ((a >> 6 ^ a >> 16) & 7) & 1); if (m < 2 && s != m) continue; li[2 * (turn[s] / 64 % 6) + s].push_back(x.second + 64 * i); turn[s]++; n[s]++; bytes += 64; } }
                share = m == 2 ? double(n[0]) / (n[0] + n[1]) : 0; done = 0; go.fetch_add(1); work(0); while (done < T - 1) _mm_pause(); rate.push_back(bytes / 1e3 / *max_element(took.begin(), took.end())); if (m < 2) for (auto& t : took) t = 0; }
            sort(rate.begin(), rate.end()); r[m] = rate[6]; }
        printf("%3d-%3d  %8zu   %4.2f              %6.1f          %6.1f          %6.1f\n", b * 2, b * 2 + 2, v.size(), share, r[0], r[1], r[2]);
    }
    stop = true; go.fetch_add(1); for (auto& x : th) x.join();
}
