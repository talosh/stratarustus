// can the slow part of RAM be told by timing alone? takes GB of memory in 2 MB pages, has T threads read each piece together, compares with the physical address (root): pick GB [T] [FROM TO: the fast region, GB]
#include <emmintrin.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
using namespace std; using Clock = chrono::steady_clock;
static double secs(Clock::time_point a) { return chrono::duration<double>(Clock::now() - a).count(); }
int main(int c, char** v) {
    const size_t H = 2 << 20, n = (size_t) atoi(v[1]) * 512; const int T = c > 2 ? atoi(v[2]) : 12; const uint64_t from = c > 3 ? atoi(v[3]) : 4, to = c > 4 ? atoi(v[4]) : 68;
    char* m = (char*) mmap(0, (n + 1) * H, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); m = (char*) (((uintptr_t) m + H - 1) & ~(H - 1)); madvise(m, n * H, MADV_HUGEPAGE);
    auto t0 = Clock::now();
    { vector<thread> t; atomic<size_t> next{0}; for (int i = 0; i < T; ++i) t.emplace_back([&] { for (size_t k; (k = next++) < n;) for (size_t o = 0; o < H; o += 4096) m[k * H + o] = 1; }); for (auto& x : t) x.join(); }
    printf("%zu pieces touched in %.1f s\n", n, secs(t0)); t0 = Clock::now();
    // each piece: the threads take lines in turn, 4 KB each; a round starts when the last one has ended
    vector<float> us(n, 1e9f); atomic<size_t> go{0}; atomic<int> done{0}; atomic<int> sink{0}; vector<thread> t; const int R = 2;
    auto part = [&](size_t k, int i) { __m128i a = _mm_setzero_si128(); const char* p = m + k * H; for (size_t b = i * 4096; b < H; b += T * 4096) for (size_t o = b; o < b + 4096; o += 64) a = _mm_xor_si128(a, _mm_load_si128((const __m128i*) (p + o))); return _mm_cvtsi128_si32(a); };
    for (int i = 1; i < T; ++i) t.emplace_back([&, i] { cpu_set_t s; CPU_ZERO(&s); CPU_SET(i, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s); int x = 0; for (size_t r = 1; r <= n * R; ++r) { while (go.load(memory_order_acquire) < r) _mm_pause(); x ^= part((r - 1) % n, i); done.fetch_add(1); } sink += x; });
    { cpu_set_t s; CPU_ZERO(&s); CPU_SET(0, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s); }
    for (size_t r = 1; r <= n * R; ++r) { auto a = Clock::now(); go.store(r, memory_order_release); sink += part((r - 1) % n, 0); while (done.load() < (int) (r * (T - 1) % 2000000000)) _mm_pause(); us[(r - 1) % n] = min(us[(r - 1) % n], (float) (secs(a) * 1e6)); }
    for (auto& x : t) x.join();
    printf("timed in %.1f s\n", secs(t0));
    vector<float> s = us; sort(s.begin(), s.end()); for (int p : {1, 10, 25, 50, 75, 90, 99}) printf("  %2d %%: %.0f us\n", p, s[(n - 1) * p / 100]);
    const float cut = 1.3f * s[n / 10];
    int g = open("/proc/self/pagemap", O_RDONLY); size_t x[2][2] = {}, mixed = 0; double sum[2] = {};
    for (size_t k = 0; k < n; ++k) { uint64_t a[512]; if (pread(g, a, sizeof a, (uintptr_t) (m + k * H) / 4096 * 8) != sizeof a) return 1; int in = 0; for (auto y : a) { const uint64_t gb = (y & ((1ull << 55) - 1)) >> 18; in += gb >= from && gb < to; } if (in > 0 && in < 512) { ++mixed; continue; } const int f = in == 512; x[f][us[k] > cut]++; sum[f] += us[k]; }
    printf("cut %.0f us; in the fast region %zu told fast, %zu slow (mean %.0f us); outside %zu told fast, %zu slow (mean %.0f us); %zu mixed\n", cut, x[1][0], x[1][1], sum[1] / max<size_t>(1, x[1][0] + x[1][1]), x[0][0], x[0][1], sum[0] / max<size_t>(1, x[0][0] + x[0][1]), mixed);
}
