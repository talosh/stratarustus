// raw read speed by pattern on random experts of the packed file copied to huge pages: how T threads share the first halves (1.57 MB each)
#include <emmintrin.h>
#include <smmintrin.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <sched.h>
#include <pthread.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
using namespace std; using Clk = chrono::steady_clock;
constexpr size_t EX = 3214336 , W1 = 1572864;
static uint8_t* q; static size_t n = 4000;
static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s); }
template <int HINT, int AHEAD> static __m128i rd(const uint8_t* p, size_t b) {
    __m128i x = _mm_setzero_si128();
    for (size_t i = 0; i < b; i += 64) {
        if (AHEAD) _mm_prefetch((const char*) p + i + AHEAD, (_mm_hint) HINT);
        x = _mm_xor_si128(x, _mm_xor_si128(_mm_xor_si128(_mm_load_si128((const __m128i*) (p + i)), _mm_load_si128((const __m128i*) (p + i + 16))), _mm_xor_si128(_mm_load_si128((const __m128i*) (p + i + 32)), _mm_load_si128((const __m128i*) (p + i + 48)))));
    }
    return x;
}
template <class F> static double run(int T, bool pinned, F f) {
    vector<thread> v; atomic<int> ready{0}; atomic<bool> go{false}; atomic<size_t> bytes{0}; double t = 0;
    for (int i = 0; i < T; ++i) v.emplace_back([&, i] { if (pinned) pin(i); ready++; while (!go) _mm_pause(); bytes += f(i); });
    while (ready < T) ; auto a = Clk::now(); go = true; for (auto& x : v) x.join(); t = chrono::duration<double>(Clk::now() - a).count();
    return bytes / t / 1e9;
}
int main(int c, char** v) {
    int f = open("/dev/shm/nemo-q8kxl.experts", O_RDONLY); const uint8_t* p = (const uint8_t*) mmap(0, n * EX, PROT_READ, MAP_SHARED, f, 0);
    uint8_t* r = (uint8_t*) mmap(0, n * EX + (4 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); q = (uint8_t*) (((size_t) r + (2 << 20) - 1) & ~(size_t) ((2 << 20) - 1)); madvise(q, n * EX, MADV_HUGEPAGE);
    { vector<thread> w; for (int i = 0; i < 12; ++i) w.emplace_back([=] { for (size_t x = i; x < n; x += 12) memcpy(q + x * EX, p + x * EX, EX); }); for (auto& x : w) x.join(); }
    vector<size_t> ord(600); unsigned s = 5; for (auto& o : ord) o = rand_r(&s) % n;
    volatile int sink = 0;
    for (int round = 0; round < 2; ++round)
        for (int T : {6, 12, 24}) for (bool pinned : {true, false}) {
            printf("%2d threads%s:", T, pinned ? ", pinned" : "        ");
            auto own = [&](auto rdf) { atomic<size_t> at{0}; return run(T, pinned, [&](int) { size_t b = 0, i; __m128i x = _mm_setzero_si128(); while ((i = at++) < ord.size()) x = _mm_xor_si128(x, rdf(q + ord[i] * EX, W1)), b += W1; sink += _mm_cvtsi128_si32(x); return b; }); };
            printf(" own: nta %.1f, t0 %.1f, none %.1f;", own(rd<0, 768>), own(rd<3, 768>), own(rd<0, 0>));
            for (size_t u : {384ul, 3072ul, 12288ul, 49152ul, 196608ul}) {
                auto sh = [&](auto rdf) { atomic<size_t> at{0}; size_t k = W1 / u; return run(T, pinned, [&](int) { size_t b = 0, i; __m128i x = _mm_setzero_si128(); while ((i = at++) < ord.size() * k) x = _mm_xor_si128(x, rdf(q + ord[i / k] * EX + i % k * u, u)), b += u; sink += _mm_cvtsi128_si32(x); return b; }); };
                printf("  %zuK: %.1f/%.1f", u / 1024, sh(rd<0, 768>), sh(rd<0, 0>));
            }
            printf("\n");
        }
}
