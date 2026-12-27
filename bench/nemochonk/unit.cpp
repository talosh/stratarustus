// how small a piece of memory can be and still be told slow from fast by timing it with all threads (root for the truth): unit GB T ROUNDS
#include <emmintrin.h>
#include <fcntl.h>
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
using namespace std; using Clock = chrono::steady_clock; static double secs(Clock::time_point a) { return chrono::duration<double>(Clock::now() - a).count(); }
int main(int c, char** v) {
    const size_t B = (size_t) atoi(v[1]) << 30; const int T = atoi(v[2]), R = atoi(v[3]);
    char* m = (char*) mmap(0, B, 3, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); madvise(m, B, MADV_NOHUGEPAGE); auto t0 = Clock::now();
    { vector<thread> t; atomic<size_t> next{0}; for (int i = 0; i < T; ++i) t.emplace_back([&] { for (size_t k; (k = next.fetch_add(1 << 21)) < B;) for (size_t o = 0; o < 1 << 21; o += 4096) m[k + o] = 1; }); for (auto& x : t) x.join(); }
    printf("%.0f GB touched in %.1f s\n", B / 1e9, secs(t0));
    vector<uint8_t> in(B / 4096); { int g = open("/proc/self/pagemap", O_RDONLY); vector<uint64_t> a(1 << 16); for (size_t i = 0; i < in.size(); i += a.size()) { if (pread(g, a.data(), a.size() * 8, ((uintptr_t) m / 4096 + i) * 8) != (ssize_t) (a.size() * 8)) return 1; for (size_t j = 0; j < a.size(); ++j) { const uint64_t gb = (a[j] & ((1ull << 55) - 1)) >> 18; in[i + j] = gb >= 4 && gb < 68; } } }
    for (size_t U : {2048u << 10, 512u << 10, 256u << 10, 128u << 10, 64u << 10}) {
        const size_t n = B / U; vector<float> us(n, 1e9f); atomic<size_t> go{0}, done{0}; atomic<int> sink{0}; vector<thread> t; t0 = Clock::now();
        auto part = [&](size_t k, int i) { __m128i a = _mm_setzero_si128(); const char* p = m + k * U; for (size_t b = i * 1024; b < U; b += T * 1024) for (size_t o = b; o < b + 1024; o += 64) a = _mm_xor_si128(a, _mm_load_si128((const __m128i*) (p + o))); return _mm_cvtsi128_si32(a); };
        for (int i = 1; i < T; ++i) t.emplace_back([&, i] { int x = 0; for (size_t r = 1; r <= n * R; ++r) { while (go.load(memory_order_acquire) < r) _mm_pause(); x ^= part((r - 1) % n, i); done.fetch_add(1); } sink += x; });
        for (size_t r = 1; r <= n * R; ++r) { auto a = Clock::now(); go.store(r, memory_order_release); sink += part((r - 1) % n, 0); while (done.load() < r * (T - 1)) _mm_pause(); us[(r - 1) % n] = min(us[(r - 1) % n], (float) (secs(a) * 1e6)); }
        for (auto& x : t) x.join(); const double s = secs(t0);
        vector<float> f, w; size_t mixed = 0; for (size_t k = 0; k < n; ++k) { size_t q = 0; for (size_t i = 0; i < U / 4096; ++i) q += in[k * U / 4096 + i]; if (q == U / 4096) f.push_back(us[k]); else if (!q) w.push_back(us[k]); else ++mixed; }
        sort(f.begin(), f.end()); sort(w.begin(), w.end()); auto q = [](vector<float>& v, double p) { return v.empty() ? 0.f : v[(size_t) ((v.size() - 1) * p)]; };
        // the best cut and what it gets wrong
        double best = 1; float at = 0; for (double p = .5; p < 1; p += .002) { const float x = q(f, p); const double e = (1 - p) * f.size() + (lower_bound(w.begin(), w.end(), x) - w.begin()); if (e / (f.size() + w.size()) < best) best = e / (f.size() + w.size()), at = x; }
        printf("%4zu KB: %.1f s; all fast %4.1f %% (%.1f %.1f %.1f us at 10/50/90 %%), all slow %4.1f %% (%.1f %.1f %.1f), mixed %4.1f %%; best cut %.1f us: %.1f %% wrong\n", U >> 10, s, 100. * f.size() / n, q(f, .1), q(f, .5), q(f, .9), 100. * w.size() / n, q(w, .1), q(w, .5), q(w, .9), 100. * mixed / n, at, 100 * best);
    }
}
