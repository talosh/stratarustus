// the address rule: which socket serves a line, as a function of physical address bits, by timing; then bandwidth when every thread reads only its own socket's lines
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
#include <random>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#include <emmintrin.h>
using namespace std; typedef uint8_t u8;
static double now() { return chrono::duration<double, micro>(chrono::steady_clock::now().time_since_epoch()).count(); }
static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); sched_setaffinity(0, sizeof s, &s); }
int main() {
    const size_t P = 2 << 20, size = 30ull << 30; char* raw = (char*) mmap(nullptr, size + P, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    char* p = (char*) (((uintptr_t) raw + P - 1) & ~(P - 1)); madvise(p, size, 14);
    { vector<thread> t; for (int i = 0; i < 12; ++i) t.emplace_back([=] { memset(p + size / 12 * i, i + 1, size / 12); }); for (auto& x : t) x.join(); }
    int pm = open("/proc/self/pagemap", O_RDONLY); vector<pair<uint64_t, char*>> reg[2];
    for (size_t o = 0; o < size; o += P) { uint64_t e = 0; pread(pm, &e, 8, (uint64_t) (p + o) / 4096 * 8); uint64_t ph = (e & ((1ull << 55) - 1)) * 4096; double gb = ph / 1073741824.; if (ph & (P - 1)) continue; if (gb > 6 && gb < 66) reg[0].push_back({ph, p + o}); else if (gb > 69) reg[1].push_back({ph, p + o}); }
    printf("2 MB pages: %zu of 1:3, %zu of 1:1\n", reg[0].size(), reg[1].size());
    // socket of random lines, by timing from both sockets
    mt19937_64 g(3); uint64_t zero[2] = {0, 0}; bool ok[2] = {true, true};
    for (int k = 0; k < 2; ++k) {
        if (reg[k].size() < 8) { ok[k] = false; continue; }
        struct S { uint64_t ph; char* a; int t[2]; }; vector<S> v; for (int i = 0; i < 4000; ++i) { auto& r = reg[k][g() % reg[k].size()]; uint64_t o = g() % (P / 64) * 64; v.push_back({r.first + o, r.second + o, {0, 0}}); }
        for (int s = 0; s < 2; ++s) { pin(2 + s); usleep(2000); for (int warm = 0; warm < 2; ++warm) for (auto& x : v) { int q[15]; for (int j = 0; j < 15; ++j) { _mm_clflush(x.a); _mm_mfence(); unsigned y; uint64_t t0 = __builtin_ia32_rdtscp(&y); (void) *(volatile char*) x.a; _mm_lfence(); q[j] = __builtin_ia32_rdtscp(&y) - t0; } nth_element(q, q + 7, q + 15); x.t[s] = q[7]; } }
        // index of the line's place in the list of targets: bits 8..6, perhaps mixed with 18..16
        for (int mix = 0; mix < 2; ++mix) { int c[8][2] = {}; for (auto& x : v) { int i = (x.ph >> 6 & 7) ^ (mix ? x.ph >> 16 & 7 : 0); c[i][x.t[1] < x.t[0]]++; } printf("%s  bits 8-6%s:", k ? "1:1" : "1:3", mix ? " ^ 18-16" : "         "); for (auto& x : c) printf("  %d/%d", x[0], x[1]); printf("\n"); if (mix) { for (int i = 0; i < 8; ++i) if (c[i][0] > c[i][1]) zero[k] |= 1 << i; } }
        printf("   places on socket 0: %02lx\n", zero[k]);
    }
    // bandwidth
    const int T = 12, COL = 384; atomic<int> go{0}, done{0}, mode{0}, kind{0}; atomic<const u8*> page{nullptr}; atomic<uint64_t> phys{0}; atomic<bool> stop{false}; vector<long> sink(T * 16);
    auto work = [&](int t) {
        const int m = mode, s = t & 1; const u8* w = page; const uint64_t ph = phys, z = zero[kind]; __m128i a = _mm_setzero_si128(); static thread_local const u8* li[40000]; int n = 0;
        auto sock = [&](size_t o) { const uint64_t x = ph + o; return (int) !(z >> ((x >> 6 ^ x >> 16) & 7) & 1); };
        const int k = t / 2;
        if (m == 0) { size_t A = P / T / 64 * 64; for (size_t i = A * t; i < A * (t + 1); i += 64) li[n++] = w + i; }                                       // all lines, whoever's
        else if (m == 1) { size_t A = P / 6 / 64 * 64; for (size_t i = A * k; i < A * (k + 1); i += 64) if (sock(i) == s) li[n++] = w + i; }                 // all lines, own only
        else if (m == 2) { size_t A = P / 6 / 64 * 64; for (size_t i = A * k; i < A * (k + 1); i += 64) if (sock(i) != s) li[n++] = w + i; }                 // the other socket's only
        else if (m == 3) { unsigned r = (uintptr_t) w / P * 977 + t; for (int c = 4096 * t / T; c < 4096 * (t + 1) / T; ++c) { r = r * 1103515245 + 12345; if ((r >> 16) % 5 == 0) for (int l = 0; l < 6; ++l) li[n++] = w + c * COL + 64 * l; } }
        else { unsigned r = (uintptr_t) w / P * 977 + k; for (int c = 4096 * k / 6; c < 4096 * (k + 1) / 6; ++c) { r = r * 1103515245 + 12345; if ((r >> 16) % 5 == 0) for (int l = 0; l < 6; ++l) if (sock(c * COL + 64 * l) == s) li[n++] = w + c * COL + 64 * l; } }
        const int ah = 24;
        for (int i = 0; i < n; ++i) { if (i + ah < n) _mm_prefetch((const char*) li[i + ah], _MM_HINT_NTA); for (int b = 0; b < 64; b += 16) a = _mm_add_epi8(a, _mm_load_si128((const __m128i*) (li[i] + b))); }
        sink[t * 16] += _mm_cvtsi128_si32(a) + n;
    };
    vector<thread> th; for (int t = 1; t < T; ++t) th.emplace_back([&, t] { pin(t); int seen = 0; for (;;) { while (go.load(memory_order_acquire) == seen) _mm_pause(); ++seen; if (stop) return; work(t); done.fetch_add(1); } }); pin(0);
    const char* nm[5] = {"all lines, any", "all lines, own", "all lines, other's", "1 in 5, any", "1 in 5, own"}; const double kb[5] = {P / 1e3, P / 1e3, P / 1e3, 4096 / 5. * COL / 1e3, 4096 / 5. * COL / 1e3};
    for (int k = 0; k < 2; ++k) { if (!ok[k]) continue; kind = k; for (int m = 0; m < 5; ++m) { vector<double> v; mode = m; for (int i = 0; i < 400; ++i) { auto& r = reg[k][(i * 37) % reg[k].size()]; page = (const u8*) r.second; phys = r.first; done = 0; double t0 = now(); go.fetch_add(1); work(0); while (done < T - 1) _mm_pause(); v.push_back(now() - t0); } sort(v.begin(), v.end()); printf("%s  %-20s %6.1f us  %5.1f GB/s\n", k ? "1:1" : "1:3", nm[m], v[200], kb[m] / v[200]); } }
    stop = true; go.fetch_add(1); for (auto& x : th) x.join();
}
