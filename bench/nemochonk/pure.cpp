// how pure are 2 MB pieces of a tmpfs file touched by T threads at a time, G pieces a turn each? (root, for the addresses): pure GB T G
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
using namespace std; static double now() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int c, char** v) {
    const size_t P = 2 << 20, n = (size_t) atoi(v[1]) * 512; const int T = atoi(v[2]), G = atoi(v[3]);
    int f = memfd_create("t", 0); if (ftruncate(f, n * P)) return 1; char* p = (char*) mmap(0, n * P, 3, MAP_SHARED, f, 0);
    double t0 = now(); { vector<thread> t; atomic<size_t> next{0}; for (int i = 0; i < T; ++i) t.emplace_back([&] { for (size_t k; (k = next.fetch_add(G)) < n;) for (size_t o = k * P; o < min(k + G, n) * P; o += 4096) p[o] = 1; }); for (auto& x : t) x.join(); }
    double dt = now() - t0; int g = open("/proc/self/pagemap", O_RDONLY); size_t fast = 0, slow = 0, mixed = 0, few = 0, runs = 0; vector<uint64_t> a(512); uint64_t last = 0;
    for (size_t k = 0; k < n; ++k) { if (pread(g, a.data(), 4096, (uintptr_t) (p + k * P) / 4096 * 8) != 4096) return 1; int in = 0; for (auto y : a) { const uint64_t q = y & ((1ull << 55) - 1), gb = q >> 18; in += gb >= 4 && gb < 68; runs += q != last + 1; last = q; } if (in == 512) ++fast; else if (!in) ++slow; else { ++mixed; few += in > 460; } }
    printf("%zu GB by %d threads, %d pieces a turn: %.1f s; pieces all fast %.1f %%, all slow %.1f, mixed %.1f (%.1f with less than a tenth slow); %.0f pages a run\n", n / 512, T, G, dt, 100. * fast / n, 100. * slow / n, 100. * mixed / n, 100. * few / n, n * 512. / runs);
}
