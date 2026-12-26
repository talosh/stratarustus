// how to split one expert's W2 (scattered 384-byte columns, 1 in 5, and 98 KB of exponents) over 12 threads: only the reads, on the engine's own file (read-only) or fresh memory
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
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
    const size_t W1 = 4096 * 408, E = 2 * W1; const int COL = 384, T = 12; const bool pinned = argc > 2 && atoi(argv[2]);
    int f = open(argv[1], O_RDONLY); struct stat st; fstat(f, &st); const u8* p = (const u8*) mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED | MAP_POPULATE, f, 0); const size_t N = st.st_size / E;
    atomic<int> go{0}, done{0}, mode{0}, ahead{10}; atomic<const u8*> w{nullptr}; atomic<bool> stop{false}; vector<long> sink(T * 16); vector<double> took(T); static u8 act[4096];
    auto work = [&](int t) {
        double t0 = now(); const u8* c0 = w; const u8* ex = c0 + 4096 * COL; const int m = mode, ah = ahead; static thread_local const u8* li[40000]; int n = 0; auto L = [&](const u8* q) { li[n++] = q; };
        auto group = [&](int g, int l0, int l1) { for (int l = 2 * l0; l < 2 * l1; ++l) L(ex + g * 768 + 64 * l); for (int c = 32 * g; c < 32 * g + 32; ++c) if (act[c]) for (int l = l0; l < l1; ++l) L(c0 + (size_t) c * COL + 64 * l); };
        const int s = t & 1, k = t / 2;   // pinned: socket, core
        switch (m) {
            case 0: for (int g = 128 * t / T; g < 128 * (t + 1) / T; ++g) group(g, 0, 6); break;                        // ranges of groups (now)
            case 1: for (int g = t; g < 128; g += T) group(g, 0, 6); break;                                             // groups dealt round
            case 2: for (int g = 64 * s; g < 64 * (s + 1); ++g) group(g, k, k + 1); break;                              // a line each, halves by socket
            case 3: for (int g = s; g < 128; g += 2) group(g, k, k + 1); break;                                         // a line each, every other group
            case 4: { const int q = t % 4, r = t / 4; for (int g = 32 * q; g < 32 * (q + 1); ++g) group(g, 2 * r, 2 * r + 2); break; }   // two lines each, quarters
            case 5: { const int q = t % 4, r = t / 4; for (int g = q; g < 128; g += 4) group(g, 2 * r, 2 * r + 2); break; }              // two lines each, every fourth group
            case 6: { const int h = t < 6, r = t % 6; for (int g = h; g < 128; g += 2) group(g, r, r + 1); break; }     // a line each, every other group, columns read by both sockets
        }
        __m128i a = _mm_setzero_si128();
        for (int i = 0; i < n; ++i) { if (i + ah < n) _mm_prefetch((const char*) li[i + ah], _MM_HINT_NTA); for (int b = 0; b < 64; b += 16) a = _mm_add_epi8(a, _mm_load_si128((const __m128i*) (li[i] + b))); }
        sink[t * 16] += _mm_cvtsi128_si32(a) + n; took[t] = now() - t0;
    };
    vector<thread> th; for (int t = 1; t < T; ++t) th.emplace_back([&, t] { if (pinned) pin(t); int seen = 0; for (;;) { while (go.load(memory_order_acquire) == seen) _mm_pause(); ++seen; if (stop) return; work(t); done.fetch_add(1); } }); if (pinned) pin(0);
    const char* nm[] = {"ranges of groups (now)", "groups dealt round", "one line each, halves", "one line each, every other group", "two lines each, quarters", "two lines each, every 4th group", "one line, other pairing"};
    mt19937 g(5); size_t e = 0;
    for (int round = 0; round < 2; ++round) for (int m = 0; m < 7; ++m) for (int ah : {10, 20}) {
        vector<double> v, u; mode = m; ahead = ah * (m == 0 || m == 1 ? 3 : 1);
        for (int i = 0; i < 500; ++i) { for (auto& x : act) x = g() % 1000 < 206; e = (e + 4099) % N; w = p + e * E + W1; done = 0; double t0 = now(); go.fetch_add(1); work(0); while (done < T - 1) _mm_pause(); v.push_back(now() - t0); double s = 0; for (double x : took) s += x / T; u.push_back(s); }
        double a = 0, b = 0; for (double x : v) a += x / v.size(); for (double x : u) b += x / u.size(); sort(v.begin(), v.end());
        if (round) printf("%-34s ahead %2d lines: mean %5.1f median %5.1f p90 %5.1f us, threads' mean %5.1f  %5.1f GB/s\n", nm[m], (int) ahead, a, v[250], v[450], b, (0.206 * 4096 * COL + 98304) / 1e3 / a);
    }
    stop = true; go.fetch_add(1); for (auto& x : th) x.join();
}
